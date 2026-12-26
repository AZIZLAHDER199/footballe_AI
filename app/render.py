"""Render independently recoverable one-minute H.264 segments and join losslessly."""
import bisect
import hashlib
import json
import shutil
import subprocess

import cv2

from app.checkpoint import digest


def overlay(pipeline, frame, index, previous, following, teams):
    if previous["label"] != "main":
        return pipeline._draw(frame, [], True)
    nxt = {}
    if following and following["label"] == "main":
        nxt = {item["track_id"]: item for item in following["objects"] if "track_id" in item}
        fraction = (index - previous["frame"]) / (following["frame"] - previous["frame"])
    items = []
    for obj in previous["objects"]:
        item = obj.copy()
        key = item.get("track_id")
        if key in nxt:
            item["bbox"] = pipeline._interpolate(item, nxt[key], fraction)
        if key in teams:
            item["team"] = teams[key]
        items.append(item)
    return pipeline._draw(frame, items, False)


def render(pipeline, source, output, fps, width, height, count, samples, teams, cache_key):
    # Include the rendered labels and adjacent samples. A changed majority vote can
    # otherwise leave stale team colours in the first minute of a longer video.
    folder = output / "parts"
    folder.mkdir(exist_ok=True)
    step = max(1, round(60 * fps))
    contact = {round(i * (count - 1) / 11) for i in range(12)}
    frames = [s["frame"] for s in samples]
    parts, thumbs = [], []
    reused = 0
    cap = cv2.VideoCapture(str(source))
    try:
        for start in range(0, count, step):
            end = min(start + step, count)
            left = bisect.bisect_right(frames, start) - 1
            right = bisect.bisect_left(frames, end) + 1
            signature = json.dumps([2, cache_key, start, end, samples[left:right], teams],
                                   sort_keys=True).encode()
            key = hashlib.sha256(signature).hexdigest()
            part = folder / f"{start:010}.mp4"
            meta = part.with_suffix(".json")
            saved = json.loads(meta.read_text()) if meta.exists() else {}
            valid = (saved.get("key") == key and part.exists()
                     and saved["sha256"] == digest(part))
            parts.append(part)
            if valid:
                reused += 1
            else:
                tmp = part.with_suffix(".tmp.mp4")
                writer = pipeline._start_h264_writer(tmp, fps, width, height)
            try:
                for idx in range(start, end):
                    if not cap.grab():
                        raise RuntimeError(f"Lecture impossible à l'image {idx}")
                    if valid and idx not in contact:
                        continue
                    ok, frame = cap.retrieve()
                    if not ok:
                        raise RuntimeError(f"Image illisible {idx}")
                    pos = bisect.bisect_right(frames, idx) - 1
                    following = samples[pos + 1] if pos + 1 < len(samples) else None
                    annotated = overlay(pipeline, frame, idx, samples[pos], following, teams)
                    if idx in contact:
                        thumbs.append(annotated.copy())
                    if not valid:
                        writer.stdin.write(annotated.tobytes())
                if not valid:
                    pipeline._finish_h264_writer(writer)
                    tmp.replace(part)
                    marker = meta.with_suffix(".tmp")
                    marker.write_text(json.dumps(dict(key=key, sha256=digest(part))))
                    marker.replace(meta)
            finally:
                if not valid and writer.poll() is None:
                    writer.terminate()
                    writer.wait()
            if getattr(pipeline,"render_progress",None):pipeline.render_progress(end/count)
            print(f"Vidéo {end/count:.0%}", flush=True)
    finally:
        cap.release()
    target = output / "annotated.tmp.mp4"
    if len(parts) == 1:
        shutil.copyfile(parts[0], target)
    else:
        manifest = folder / "parts.txt"
        manifest.write_text("".join(f"file '{p.name}'\n" for p in parts))
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "1",
                        "-i", str(manifest), "-c", "copy", "-movflags", "+faststart",
                        str(target)], check=True)
    check = cv2.VideoCapture(str(target))
    actual = int(check.get(cv2.CAP_PROP_FRAME_COUNT))
    check.release()
    if actual != count:
        raise RuntimeError(f"Export incomplet ({actual}/{count})")
    target.replace(output / "annotated.mp4")
    return thumbs, reused
