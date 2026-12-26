"""Evaluate short candidate edits separately from labelled detector validation."""
from collections import Counter
from pathlib import Path
import json
import statistics
import time

import cv2
import numpy as np

from app.accelerated import create_detector
from app.analysis import save
from app.checkpoint import digest
from app.demo_media import STORE
from app.deployment import settings
from app.gate import FrameGate
from app.identity import IdentityTracker
from app.team_classifier import TeamClassifier
from app.virtual_camera import Lens, Rig, read_marks

# Camera direction for each short crop selected by viewing the raw panorama.
# No locations or times from these trials are inputs to inference.
CANDIDATES = {"118576-2_2192_10": .73, "118577-1_1921_10": -.73,
              "128058-2_574_10": .73, "117092-1_2362_10": -.73}


def compare(name, angle, detector, output):
    source = STORE / (name + ".mp4")
    meta = json.loads(source.with_suffix(".json").read_text(encoding="utf8"))
    lens = Lens(Rig(), read_marks(STORE / (name[:6] + "_keypoints.json")))
    cap = cv2.VideoCapture(str(source))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.set(cv2.CAP_PROP_POS_FRAMES, round(meta["trim_s"] * fps))
    tracker, teams, gate = IdentityTracker(), TeamClassifier(), FrameGate(False)
    balls = 0
    filtered = 0
    ids = Counter()
    counts, ms, grass = [], [], []
    started = time.perf_counter()
    for index in range(int(fps*meta["duration"])):
        if not cap.grab():
            raise IOError(f"Source interrompue {name}")
        if index % 5:
            continue
        image = lens.render(cap.retrieve()[1], angle)
        if index == 100:
            cv2.imwrite(str(output / (name + ".jpg")), image)
        t0 = time.perf_counter()
        objects = tracker.unique_people(detector(image))
        ms.append(1000*(time.perf_counter()-t0))
        people = [obj for obj in objects if obj["class"] != "ball"]
        check = gate.classify(image, index/fps, [obj["bbox"] for obj in people])
        grass.append(check["pitch_fraction"])
        if check["label"] != "main":
            continue
        counts.append(sum(obj["class"] != "referee" for obj in people))
        teams.assign(image, people)
        tracker.update(image, people)
        ids.update([obj["track_id"] for obj in people])
        ball = [obj for obj in objects if obj["class"] == "ball"]
        balls += int(bool(ball))
        # Exclude spare balls beyond either touchline before comparing visibility.
        camera = np.linalg.inv(lens.rig.projection(angle))
        for obj in ball:
            a, b, c, d = obj["bbox"]
            xy = camera @ [(a+c)/2, (b+d)/2, 1]
            x, y = xy[:2]/xy[2]
            if 0 <= x <= 105 and 0 <= y <= 68:
                filtered += 1
                break
    seconds = time.perf_counter() - started
    cap.release()
    confirmed = [n for key, n in ids.items() if key in tracker.confirmed]
    return dict(source=name, sha256=digest(source), evaluated_frames=len(ms), accepted_frames=len(counts),
                mean_players=round(statistics.mean(counts), 2) if counts else None,
                ball_frames=balls, field_ball_frames=filtered, median_ms=round(statistics.median(ms), 2),
                median_grass=round(statistics.median(grass), 3), confirmed=len(confirmed),
                median_length=statistics.median(confirmed) if confirmed else 0,
                processing_s_per_min=round(60*seconds/meta["duration"], 2), geometry=lens.quality)


def main():
    cv2.setNumThreads(1)
    output = STORE / "comparison"
    output.mkdir(exist_ok=True)
    spec = settings()
    detector = create_detector(spec)
    result = dict(detector=spec, scope="Unlabelled short clips. Detection coverage only, not recall.", clips=[])
    for name, yaw in CANDIDATES.items():
        row = compare(name, yaw, detector, output)
        print(row, flush=True)
        result["clips"].append(row)
        save(output / "results.json", result)


if __name__ == "__main__":
    main()
