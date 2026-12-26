import unittest
from types import SimpleNamespace

import cv2
import numpy as np

from app.pipeline import Pipeline, _team_majority
from new_functions.shot_filter import classify_frame


class ShotFilterTests(unittest.TestCase):
    def test_goal_banner_marks_frame_as_replay(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        cv2.rectangle(frame, (100, 90), (320, 138), (0, 255, 0), -1)

        result = classify_frame(frame, [], min_pitch_fraction=0.25)

        self.assertTrue(result["var_banner_detected"])
        self.assertEqual(result["label"], "replay_or_closeup")

    def test_small_score_clock_is_not_a_var_banner(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        cv2.rectangle(frame, (100, 90), (300, 112), (0, 255, 0), -1)

        result = classify_frame(frame, [], min_pitch_fraction=0.25)

        self.assertFalse(result["var_banner_detected"])


class TeamVoteTests(unittest.TestCase):
    def test_majority_vote_is_fixed_and_ties_are_deterministic(self):
        votes = {
            1: {1: 2, 2: 1},
            2: {1: 1, 2: 3},
            3: {1: 1, 2: 1},
        }

        self.assertEqual(_team_majority(votes), {1: 1, 2: 2, 3: 1})

    def test_tracker_results_without_source_data_map_to_unique_boxes(self):
        class TrackerWithoutDetectionData:
            def update_with_detections(self, detections):
                return SimpleNamespace(
                    xyxy=detections.xyxy[::-1],
                    tracker_id=np.array([22, 11]),
                    data={},
                )

        pipeline = Pipeline.__new__(Pipeline)
        pipeline.tracker = TrackerWithoutDetectionData()
        pipeline.track_ids = set()
        detections = [
            {"bbox": [10, 10, 40, 100], "confidence": 0.9,
             "class": "player", "team": 1},
            {"bbox": [100, 10, 130, 100], "confidence": 0.8,
             "class": "player", "team": 2},
        ]

        tracked = pipeline._track(detections)

        self.assertEqual([item["team"] for item in tracked], [2, 1])
        self.assertEqual([item["track_id"] for item in tracked], [22, 11])


if __name__ == "__main__":
    unittest.main()
