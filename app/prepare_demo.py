"""Make a silent, 720p, normal-speed excerpt. No detectors or player data are used."""
import argparse
import json
import math
from pathlib import Path
import subprocess

import cv2
import numpy as np
import requests
from scipy.ndimage import gaussian_filter1d, median_filter

from app.checkpoint import digest
from app.demo_media import ATTRIBUTION, ORIGIN, extract
from app.virtual_camera import Lens, Rig, basis, read_marks


KEY = "128058-2"
START = 330
SECONDS = 600
OUTPUT = Path("sample/demo_10min.mp4")


class Pan:
    """Frame the action with aggregate image changes on the playing surface.

    The only result is one lens yaw per video frame. Neither moving-object boxes
    nor the event index are inputs to the edit. Mask the stands and both benches.
    """
    def __init__(self, lens):
        self.rig = lens.rig
        xx, yy = np.meshgrid(np.linspace(.3, 104.7, 420), np.linspace(.2, 67.8, 204))
        self.x = xx
        self.y = yy
        scene = np.column_stack([xx.ravel(), yy.ravel()])
        directions = self.rig.angular_coordinates(scene)
        self.map = (basis(*directions) @ lens.params).reshape(*xx.shape, 2).astype(np.float32)
        self.previous = None
        self.center = 0.
        self.out = []

    def observe(self, frame):
        patch = cv2.remap(frame, self.map, None, cv2.INTER_LINEAR)
        patch = cv2.GaussianBlur(patch, (3, 3), 0)
        if self.previous is not None:
            delta = cv2.absdiff(patch, self.previous)
            change = np.max(delta, axis=2)
            weight = np.clip((change.astype(np.float32) - 29) / 54, 0, 1)
            # Sublinear response avoids a group at the near touchline dominating.
            total = weight.sum()
            if total > 60:
                cx = np.sum(weight * self.x) / total
                cy = np.sum(weight * self.y) / total
                aim = (cx - self.rig.x) * 1.48
                self.center = float(np.clip(math.atan2(aim, self.rig.y - cy), -.79, .79))
        self.previous = patch
        self.out.append(self.center)

    def angles(self, frames, step, fps):
        if len(self.out) < 2:
            raise ValueError("Trop peu d’images pour le cadrage")
        self.out[0] = self.out[1]
        rough = np.interp(np.arange(frames), np.arange(len(self.out))*step, self.out)
        mid = median_filter(rough, size=round(fps*.75) | 1, mode="nearest")
        smoothed = gaussian_filter1d(mid, fps*.85, mode="nearest")
        return smoothed.round(6).tolist()


def capture(path, meta):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError("Impossible d’ouvrir l’extrait")
    first = round(meta["trim_s"] * meta["fps"])
    if first:
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    return cap


def orient(lens, path, meta, count):
    pan = Pan(lens)
    cap = capture(path, meta)
    step = 5
    try:
        for index in range(count):
            if not cap.grab():
                raise OSError(f"Vidéo incomplète, image {index}")
            if index % step == 0:
                pan.observe(cap.retrieve()[1])
            if index % 1500 == 0:
                print("Cadrage", index, "/", count, flush=True)
    finally:
        cap.release()
    return pan.angles(count, step, meta["fps"])


def encode(lens, path, meta, yaw, temp):
    rig = lens.rig
    fps = meta["fps"]
    command = ["ffmpeg", "-nostdin", "-y", "-v", "error", "-f", "rawvideo",
               "-pixel_format", "bgr24", "-video_size", f"{rig.width}x{rig.rows}",
               "-framerate", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
               "-crf", "18", "-threads", "3", "-g", str(round(fps*2)),
               "-pix_fmt", "yuv420p", "-preset", "veryfast", "-movflags", "+faststart",
               "-metadata", "title=Onze · Football universitaire · Extrait rectifié",
               "-metadata", "artist=Atom Scott et al.",
               "-metadata", f"comment={ATTRIBUTION} {ORIGIN} · Extrait, recadrage, sans audio",
               str(temp)]
    cap = capture(path, meta)
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        try:
            for index, angle in enumerate(yaw):
                ok, image = cap.read()
                if not ok:
                    raise IOError(f"Extrait incomplet à {index}")
                view = lens.render(image, angle)
                process.stdin.write(memoryview(view))
                if index % 750 == 0:
                    print("Encodage", index, "/", len(yaw), flush=True)
        finally:
            cap.release()
            process.stdin.close()
        if process.wait():
            raise OSError("Encodage H.264 interrompu")


def prepare(path, output):
    cv2.setNumThreads(2)
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
    count = round(meta["fps"] * meta["duration"])
    keypoints = path.parent / (meta["key"].split("-")[0] + "_keypoints.json")
    if not keypoints.exists() and meta["key"] == KEY:
        asset = "https://drive.usercontent.google.com/download"
        params = {"id": "1ovwRfkoiRWEfZDioEGeh08bHypEzX4zk", "export": "download", "confirm": "t"}
        response = requests.get(asset, params=params, timeout=45)
        response.raise_for_status()
        if len(response.json()) != 65:
            raise ValueError("Références de terrain incomplètes")
        keypoints.write_bytes(response.content)
    lens = Lens(Rig(), read_marks(keypoints))
    output.parent.mkdir(parents=True, exist_ok=True)
    track = output.with_suffix(".camera.json")
    if (output.exists() or track.exists()):
        raise FileExistsError(f"Utilisez un nouveau nom pour préserver {output}")
    fingerprint = digest(path) + digest(keypoints) + digest(Path(__file__)) + digest(Path(__file__).with_name("virtual_camera.py"))
    record = path.with_suffix(".framing.json")
    cached = json.loads(record.read_text(encoding="utf8")) if record.exists() else {}
    if cached.get("id") == fingerprint:
        yaw = cached["yaw"]
    else:
        yaw = orient(lens, path, meta, count)
        record.write_text(json.dumps(dict(id=fingerprint, yaw=yaw)))
    camera = lens.metadata(yaw)
    temp = output.with_suffix(".tmp.mp4")
    encode(lens, path, meta, yaw, temp)
    verify = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                      "-count_frames", "-show_entries",
                                      "stream=codec_name,width,height,duration,nb_read_frames,pix_fmt",
                                      "-of", "json", str(temp)])
    info = json.loads(verify)["streams"][0]
    if (int(info["nb_read_frames"]) != count or info["codec_name"] != "h264"
            or abs(float(info["duration"])-meta["duration"]) > .002):
        raise ValueError("Contrôle de durée ou d’intégrité incorrect")
    camera.update(source=meta, video=info, frames=count, fps=meta["fps"],
                  sha256=digest(temp), source_sha256=digest(path),
                  changes="Extrait rectifié, panoramique virtuel guidé par le mouvement global, sans audio")
    temp.replace(output)
    track.write_text(json.dumps(camera, ensure_ascii=False), encoding="utf8")
    print(output, info, lens.quality, camera["sha256"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    prepare(args.input or extract(KEY, START, SECONDS), args.output)
