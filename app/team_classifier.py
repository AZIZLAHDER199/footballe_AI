from collections import Counter

import cv2
import numpy as np
from sklearn.cluster import KMeans


class TeamClassifier:
    """Assigns two jersey-colour clusters using persistent kit colours."""

    def __init__(self) -> None:
        self.centers = None
        self.last_cluster_sizes: dict[str, int] = {}

    @staticmethod
    def _torso_color(frame: np.ndarray, bbox: list[float]) -> np.ndarray:
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = [int(value) for value in bbox]
        x1, x2 = max(0, x1), min(width, x2)
        y1, y2 = max(0, y1), min(height, y2)
        if x2 <= x1 or y2 <= y1:
            return np.array([128.0, 128.0, 128.0])
        margin = (x2 - x1) // 4
        crop = frame[y1 + (y2 - y1) // 5:y1 + (y2 - y1) // 2, x1 + margin:x2 - margin]
        if crop.size == 0:
            crop = frame[y1:y2, x1:x2]
        pixels = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3)
        return np.median(pixels, axis=0) * [0.28, 1., 1.]

    def assign(self, frame: np.ndarray, detections: list[dict]) -> None:
        players = []
        for item in detections:
            if item["class"] != "ball":
                item["shirt"] = self._torso_color(frame, item["bbox"]).tolist()
            if item["class"] == "player":
                players.append(item)
        self.last_cluster_sizes = {}
        if not players:
            return
        colors = np.array([p["shirt"] for p in players])
        if self.centers is None:
            if len(colors) < 6:
                return
            model = KMeans(n_clusters=2, n_init=10, random_state=7).fit(colors)
            if np.linalg.norm(model.cluster_centers_[0] - model.cluster_centers_[1]) < 20:
                return
            self.centers = model.cluster_centers_
        labels = np.linalg.norm(colors[:, None] - self.centers, axis=2).argmin(axis=1)
        self.last_cluster_sizes = dict(Counter(str(int(label)+1) for label in labels))
        for item, label in zip(players, labels):
            item["team"] = int(label) + 1
