"""Audit the exported proof without loading the detector or changing tracking."""
import argparse
import collections
import csv
import json
import statistics
import subprocess
from pathlib import Path

import cv2

from app.checkpoint import digest


def verify(folder, clean=False):
    folder = Path(folder)
    stats = json.loads((folder / "stats.json").read_text(encoding="utf8"))
    tracker = json.loads((folder / "tracker.json").read_text())
    counts = collections.Counter()
    labels = {}
    main = {r["frame"]: r["tracked"] for r in stats["detections_per_frame"]
            if r["shot"] == "main"}
    sampled = [r["frame"] for r in stats["detections_per_frame"]]
    seen = set()
    ball = set()
    switches = 0
    per_frame = collections.Counter()
    with (folder / "tracks.csv").open(encoding="utf8") as stream:
        for row in csv.DictReader(stream):
            frame, key = int(row["frame"]), row["track_id"]
            if frame not in main:
                raise ValueError("Replay included in CSV")
            if row["class"] == "ball":
                ball.add(frame)
                continue
            if not key or (frame, key) in seen:
                raise ValueError("Missing or duplicate ID")
            seen.add((frame, key))
            counts[key] += 1
            per_frame[frame] += 1
            if row["team"]:
                switches += int(labels.get(key, row["team"]) != row["team"])
                labels[key] = row["team"]
    probe = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=codec_name,nb_read_frames", "-of", "json",
        str(folder / "annotated.mp4")], text=True)
    video = json.loads(probe)["streams"][0]
    median = statistics.median(counts.values()) if counts else 0
    checks = {
        "h264": video["codec_name"] == "h264",
        "frame_count": int(video["nb_read_frames"]) == stats["frames"],
        "contact_sheet": cv2.imread(str(folder / "contact_sheet.jpg")) is not None,
        "tracker_config": tracker == stats["tracker"],
        "continuous_sampling": sampled == list(range(0, stats["frames"], stats["step_frames"])),
        "row_counts": all(per_frame[k] == n for k,n in main.items()),
        "ids": len(counts) == stats["number_of_tracks"],
        "median": median == stats["median_track_length"],
        "teams": switches == stats["team_switches_after_majority_vote"],
        "ball": round(100*len(ball)/max(1,len(main)), 3) == stats["ball_percent_sampled_frames"],
    }
    if clean:
        checks.update(clean_source=digest(stats["input"]) ==
                      "077985a55b61fe2ca413221c082711655b7ba736a3bbd8ff97b4dfc0e5b03c57",
                      clean_duration=stats["duration_s"] == 30,
                      clean_all_main=len(main) == len(sampled) and min(per_frame.values(), default=0)>0
                      and len(per_frame) == len(main),
                      clean_sampling=stats["detection_fps"] >= 5,
                      clean_ids=0 < len(counts) < 40, clean_length=median > 20,
                      clean_teams=switches == 0 and len(set(labels.values())) == 2)
    proof = dict(checks=checks, passed=all(checks.values()), tracks=len(counts),
                 median=median, exported_team_switches=switches, ball_samples=len(ball),
                 main_samples=len(main), video=video)
    (folder / "verification.json").write_text(json.dumps(proof, indent=2))
    return proof


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    proof = verify(args.folder, args.clean)
    print(json.dumps(proof, indent=2))
    if not proof["passed"]:
        raise SystemExit(1)
