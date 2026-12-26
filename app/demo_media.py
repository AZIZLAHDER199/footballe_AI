"""Fetch bounded excerpts from the authors' CC BY 4.0 SoccerTrack v2 release.

Only byte ranges on the selected half are requested. Source annotations never
enter the application. Requires PyAV for demuxing from a seekable range reader.
"""
from __future__ import annotations

import argparse
import io
import json
import re
import time
from pathlib import Path

import av
import requests

ORIGIN = "https://atomscott.github.io/SoccerTrack-v2/"
ATTRIBUTION = ("SoccerTrack v2 · Atom Scott, Ikuma Uchida, Kento Kuroda, Yufi Kim, "
               "Keisuke Fujii (2025) · CC BY 4.0 · https://creativecommons.org/licenses/by/4.0/")
# Public Drive files linked by the authors. Each is a separate half.
HALVES = {
    "118576-2": "1LfGYXNZi6tgWgwd-MU65K5AJbv4qc3N2",
    "118577-1": "1JXm4ejrKWSrfTNgvkn-pCaWn2pXWxnlt",
    "128058-2": "1ysEDbhKDzEDuE6cGl0THS_2LUEl-pnHX",
    "117092-1": "1QMqmairWx_U8TCCPZ4ke56p_vkmLa1Ea",
}
STORE = Path("outputs/hackathon/media")


class ExcerptReader(io.RawIOBase):
    """Seekable HTTP input. Reject an unbounded response before reading its body."""
    def __init__(self, key, folder, block_size=4 * 1024**2):
        self.url = "https://drive.usercontent.google.com/download"
        self.params = dict(id=HALVES[key], export="download", confirm="t")
        self.http = requests.Session()
        self.block_size = block_size
        self.folder = Path(folder) / key
        self.folder.mkdir(parents=True, exist_ok=True)
        self.offset = 0
        self.total = None
        self.buffer = b""
        self.block = None
        self._get(0, 65535, "index")
        self.limit = int(self.total * .38)
        self.bytes_fetched = 0

    def _get(self, start, end, name):
        file = self.folder / name
        if file.is_file():
            if name == "index":
                self.total = int((self.folder / "length").read_text())
            if file.stat().st_size == end - start + 1:
                return file.read_bytes()
        for attempt in range(4):
            try:
                with self.http.get(self.url, params=self.params, stream=True, timeout=(15, 75),
                                   headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}) as r:
                    announced = r.headers.get("Content-Range", "")
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", announced)
                    if r.status_code != 206 or not match:
                        raise OSError(f"Plage refusée, HTTP {r.status_code}, {r.headers.get('Content-Type')}")
                    a, b, total = map(int, match.groups())
                    if (a, b) != (start, end) or self.total not in (None, total):
                        raise OSError("Plage de téléchargement incorrecte")
                    data = r.raw.read(b - a + 1)
                    if len(data) != b - a + 1:
                        raise OSError("Transfert incomplet")
                    if name == "index":
                        self.total = total
                        (self.folder / "length").write_text(str(total))
                    tmp = file.with_suffix(".tmp")
                    tmp.write_bytes(data)
                    tmp.replace(file)
                    print(self.folder.name, a, b, total, flush=True)
                    return data
            except (OSError, requests.RequestException) as exc:
                if attempt == 3:
                    raise
                print("Retry", type(exc).__name__, str(exc)[:85], flush=True)
                time.sleep(2 ** (attempt + 1))

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.offset

    def seek(self, offset, whence=io.SEEK_SET):
        new = (0, self.offset, self.total)[whence] + offset
        if new < 0:
            raise ValueError("Position négative")
        self.offset = new
        return new

    def read(self, size=-1):
        if size < 0:
            raise ValueError("Lecture sans limite interdite")
        if self.offset >= self.total or size == 0:
            return b""
        index, within = divmod(self.offset, self.block_size)
        if self.block != index:
            start = index * self.block_size
            end = min(start + self.block_size, self.total) - 1
            name = f"{start}-{end}.part"
            if self.bytes_fetched + (end-start+1) > self.limit:
                raise OSError("Limite de lecture d’un extrait atteinte")
            self.buffer = self._get(start, end, name)
            self.block = index
            self.bytes_fetched += len(self.buffer)
        buf = self.buffer[within:within + size]
        self.offset += len(buf)
        return buf

    def close(self):
        self.http.close()
        super().close()


def extract(key, start, duration, folder=STORE):
    """Remux packets without decoding or re-encoding. Retain previous keyframe for seeking."""
    if duration <= 0 or duration > 600 or start < 0:
        raise ValueError("Extrait de 1 à 600 s requis")
    target = folder / f"{key}_{start}_{duration}.mp4"
    meta = target.with_suffix(".json")
    if meta.exists() and target.exists():
        return target
    tmp = target.with_suffix(".tmp.mp4")
    block = (16 if duration >= 60 else 4) * 1024**2
    with ExcerptReader(key, folder, block) as remote, av.open(remote, format="mp4", buffer_size=262144) as src:
        stream = src.streams.video[0]
        scale = float(stream.time_base)
        fps = float(stream.average_rate)
        print(key, stream.codec_context.width, stream.codec_context.height, fps, "start", start, flush=True)
        src.seek(int(start / scale), stream=stream, backward=True)
        base = last = None
        frames = 0
        with av.open(str(tmp), "w") as dest:
            out = dest.add_stream_from_template(stream)
            for packet in src.demux(stream):
                if packet.dts is None or packet.pts is None:
                    continue
                if packet.dts * scale > start + duration + .1:
                    break
                if base is None:
                    if not packet.is_keyframe:
                        continue
                    base = packet.pts
                    if not -0.05 <= start - base * scale <= 15:
                        raise ValueError("Point de recherche hors limites")
                last = packet.pts * scale
                packet.pts -= base
                packet.dts -= base
                packet.stream = out
                dest.mux(packet)
                frames += 1
        if not frames or last + .15 < start + duration:
            raise ValueError(f"Extrait incomplet {frames} images, fin {last}")
        manifest = dict(key=key, half_file=HALVES[key], requested_start=start, duration=duration,
                        first_pts_s=base*scale, trim_s=start-base*scale, frames=frames,
                        fps=fps, width=stream.codec_context.width, height=stream.codec_context.height, url=ORIGIN,
                        credit=ATTRIBUTION, changes="Extrait sans audio, depuis l’image clé précédente")
    tmp.replace(target)
    meta.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf8")
    print(manifest, flush=True)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=sorted(HALVES))
    parser.add_argument("start", type=int)
    parser.add_argument("seconds", type=int)
    args = parser.parse_args()
    extract(args.key, args.start, args.seconds)
