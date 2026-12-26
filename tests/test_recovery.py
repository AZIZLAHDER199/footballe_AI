import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.checkpoint import DetectionCache
from app.identity import IdentityTracker
from app.pipeline import Pipeline
from new_functions.shot_filter import classify_frame


def test_mint_banner_on_grass():
    frame = np.full((720, 1280, 3), (0, 120, 55), dtype=np.uint8)
    cv2.rectangle(frame, (50, 600), (500, 638), (160, 244, 20), -1)
    result = classify_frame(frame)
    assert result["reason"] == "var_banner"
    assert result["label"] == "replay_or_closeup"
    assert result["pitch_fraction"] > 0.8


def test_cache_invalidated_by_weights_source_and_stride(tmp_path):
    video = tmp_path / "a.mp4"
    model = tmp_path / "model.pt"
    video.write_bytes(b"a")
    model.write_bytes(b"weights")
    calls = []

    def read(step):
        cache = DetectionCache(tmp_path, video, {"file": str(model)}, step)
        try:
            return cache.get(5, None, lambda _: calls.append(1) or [{"class":"player"}])
        finally:
            cache.close()

    assert read(5) == read(5)
    assert len(calls) == 1
    read(4)
    model.write_bytes(b"new")
    read(5)
    video.write_bytes(b"b")
    read(5)
    assert len(calls) == 4


def test_identity_survives_class_flip_and_occlusion():
    tracker = IdentityTracker()
    frame = np.zeros((100, 160, 3), np.uint8)
    ids = []
    for i in range(5):
        objects = [{"bbox": [10+i, 10, 25+i, 55], "confidence": 0.9,
                    "shirt": [100, 90, 70], "class": "referee" if i == 3 else "player",
                    "byte_id": i}]
        if i == 2:
            tracker.update(frame, [])
        else:
            tracker.update(frame, objects)
            ids.append(objects[0]["track_id"])
    assert len(set(ids)) == 1 and tracker.confirmed == set(ids)


def test_no_id_reuse_for_simultaneous_people():
    tracker = IdentityTracker()
    frame = np.zeros((120, 160, 3), np.uint8)
    for _ in range(4):
        a = dict(bbox=[10,10,40,80], confidence=0.8, shirt=[1,2,3])
        b = dict(a, bbox=[25,10,55,80])
        people = tracker.unique_people([dict(a, **{"class":"player"}),
                                        dict(a, **{"class":"referee"}),
                                        dict(b, **{"class":"player"})])
        tracker.update(frame, people)
        assert len(people) == 2 and people[0]["track_id"] != people[1]["track_id"]


@pytest.mark.parametrize("blanks,brightness,expected_id", [(1, 110, 1), (2, 110, 2), (1, 160, 2)])
def test_only_one_blackout_with_same_scene_bridges_identity(blanks, brightness, expected_id):
    tracker = IdentityTracker()
    frame = np.full((80, 100, 3), 110, np.uint8)
    body = dict(bbox=[10, 10, 25, 40], shirt=[90, 45, 65], confidence=.94)
    tracker.update(frame, [body])
    for _ in range(blanks):
        tracker.pause(np.zeros_like(frame))
    tracker.update(np.full_like(frame, brightness), [body])
    assert body["track_id"] == expected_id


def test_interrupt_resume_and_two_part_video(tmp_path):
    video = tmp_path / "source.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 1, (128,96))
    assert writer.isOpened()
    for i in range(65):
        image = np.full((96,128,3), (12,120,20) if i != 10 else (0,0,0), np.uint8)
        writer.write(image)
    writer.release()
    p = Pipeline.__new__(Pipeline)
    p.device = "cpu"
    p.model_config = dict(name="fake", file=__file__, input_size=96, threshold=0.3)
    calls = []

    def detect(_):
        if len(calls) == 12:
            calls.append("interrupt")
            raise InterruptedError()
        calls.append(1)
        return [{"class":"player", "confidence":0.95, "bbox":[10,12,25,40]}]

    p._detect = detect
    out = tmp_path / "result"
    with pytest.raises(InterruptedError):
        p.run(video, out)
    stats = p.run(video, out)
    assert stats["cache_hits"] == 12 and len(calls) == 66
    assert stats["detection_summary"]["replay_sampled_frames"] == 1
    assert stats["number_of_tracks"] == 1
    assert stats["frames"] == 65
    with (out / "tracks.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 64 and all(row["frame"] != "10" for row in rows)
    assert p.run(video, out)["reused_video_parts"] == 2
    next((out / "parts").glob("*.mp4")).write_bytes(b"broken")
    assert p.run(video, out)["reused_video_parts"] == 1
    assert json.loads((out / "stats.json").read_text())["cache_hits"] == 65
