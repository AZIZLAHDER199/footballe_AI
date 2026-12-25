import csv
import os
import json
import shutil
import subprocess
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
import torch
from ultralytics import YOLO

from app.model_registry import enabled_model, load_registry
from app.checkpoint import DetectionCache
from app.device import DeviceFailure, explain, gpu_failure
from app.identity import IdentityTracker
from app.render import render
from app.team_classifier import TeamClassifier
from app.gate import FrameGate


CLASS_COLORS = {
    "player": (0, 0, 255),
    "goalkeeper": (255, 0, 255),
    "referee": (0, 255, 255),
    "ball": (0, 255, 0),
}
TRACKED_CLASSES = {"player", "goalkeeper", "referee"}
TEAM_CLASSES = {"player", "goalkeeper"}
TRACKER_ACTIVATION_THRESHOLD = 0.15
TRACKER_BUFFER = 120
TRACKER_MATCH_THRESHOLD = 0.9


def _median(values: list[float]) -> float | None:
    return None if not values else float(np.median(values))


def sampling_step(source_fps: float, sample_fps: float = 5.0) -> int:
    return max(1, round(source_fps / sample_fps))


def _team_majority(votes: dict[int, Counter]) -> dict[int, int]:
    return {
        track_id: min(counts, key=lambda team: (-counts[team], team))
        for track_id, counts in votes.items()
        if counts
    }


class Pipeline:
    def __init__(self, registry_path: str | Path, device: str | None = None) -> None:
        """Use "cuda" or "cpu" when given. Otherwise keep the automatic choice."""
        if device not in (None, "cuda", "cpu"):
            raise ValueError("Unknown device")
        cuda = torch.cuda.is_available() if device is None else device == "cuda"
        if cuda and not torch.cuda.is_available():
            raise DeviceFailure("GPU indisponible.")
        self.registry = load_registry(registry_path)
        self.model_config = enabled_model(self.registry, "player")
        self.custom = None
        if self.model_config["file"].endswith(".onnx") or "yolo11n.pt" in self.model_config["file"]:
            from app.accelerated import create_detector
            self.custom = create_detector(self.model_config, cuda=device != "cpu")
        else:
            self.model = YOLO(self.model_config["file"])
        self.device = 0 if cuda else "cpu"
        if self.device=="cpu":torch.set_num_threads(max(1,min(4,int(os.getenv("ONZE_CPU_THREADS","3")))))
        self._reset()

    def _reset(self):
        self.identity = IdentityTracker()
        self.tracker = sv.ByteTrack(
            track_activation_threshold=TRACKER_ACTIVATION_THRESHOLD,
            lost_track_buffer=TRACKER_BUFFER,
            minimum_matching_threshold=TRACKER_MATCH_THRESHOLD,
            frame_rate=30,
        )
        self.team_classifier = TeamClassifier()
        self.track_ids: set[int] = set()

    def _detect(self, frame: np.ndarray) -> list[dict]:
        try:
            return self._infer(frame)
        except Exception as exc:
            if self.device != "cpu" and gpu_failure(exc):
                raise DeviceFailure(explain(exc)) from exc
            raise

    def _infer(self, frame: np.ndarray) -> list[dict]:
        if self.custom is not None:
            return self.custom(frame)
        result = self.model.predict(
            frame,
            imgsz=int(self.model_config["input_size"]),
            conf=float(self.model_config["threshold"]),
            device=self.device,
            verbose=False,
        )[0]
        names = result.names
        output = []
        if result.boxes is None:
            return output
        for box, confidence, class_id in zip(
            result.boxes.xyxy.cpu().numpy(),
            result.boxes.conf.cpu().numpy(),
            result.boxes.cls.cpu().numpy().astype(int),
        ):
            output.append({
                "bbox": box.astype(float).tolist(),
                "confidence": float(confidence),
                "class": str(names[class_id]),
            })
        return output

    def _track(self, detections: list[dict]) -> list[dict]:
        tracked = [item for item in detections if item["class"] in TRACKED_CLASSES]
        if not tracked:
            self.tracker.update_with_detections(sv.Detections.empty())
            return []
        class_ids = np.array([
            {"player": 0, "goalkeeper": 1, "referee": 2}[item["class"]]
            for item in tracked
        ], dtype=np.int32)
        det = sv.Detections(
            xyxy=np.asarray([item["bbox"] for item in tracked], dtype=np.float32),
            confidence=np.asarray([item["confidence"] for item in tracked], dtype=np.float32),
            class_id=class_ids,
            data={"source_index": np.arange(len(tracked), dtype=np.int32)},
        )
        updated = self.tracker.update_with_detections(det)
        source_indices = updated.data.get("source_index")
        if source_indices is None:
            used_indices = set()
            source_indices = []
            for updated_box in updated.xyxy:
                distances = np.sum((det.xyxy - updated_box) ** 2, axis=1)
                if used_indices:
                    distances[list(used_indices)] = np.inf
                source_index = int(np.argmin(distances))
                if not np.isfinite(distances[source_index]):
                    raise RuntimeError("Could not map tracked boxes to detections")
                source_indices.append(source_index)
                used_indices.add(source_index)
        output = []
        for source_index, track_id in zip(
            source_indices, updated.tracker_id
        ):
            tracked[int(source_index)]["byte_id"] = int(track_id)
            item = dict(tracked[int(source_index)])
            item["track_id"] = int(track_id)

            output.append(item)
        return output

    @staticmethod
    def _interpolate(previous: dict, following: dict, fraction: float) -> list[float]:
        return [
            float(a + (b - a) * fraction)
            for a, b in zip(previous["bbox"], following["bbox"])
        ]

    @staticmethod
    def _draw(frame: np.ndarray, objects: list[dict], paused: bool) -> np.ndarray:
        result = frame.copy()
        for item in objects:
            bbox = [int(value) for value in item["bbox"]]
            label = item["class"]
            color = CLASS_COLORS.get(label, (255, 255, 255))
            if label == "player" and item.get("team"):
                color = (0, 0, 255) if item.get("team") == 1 else (255, 0, 0)
            cv2.rectangle(result, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)
            text = f'{label} {item.get("track_id", "")} {item["confidence"]:.2f}'
            cv2.putText(result, text, (bbox[0], max(18, bbox[1] - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        if paused:
            cv2.rectangle(result, (20, 20), (470, 62), (0, 0, 0), -1)
            cv2.putText(result, "Replay - analyse en pause", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        return result

    @staticmethod
    def _start_h264_writer(path: Path, fps: float, width: int, height: int):
        executable = shutil.which("ffmpeg")
        if executable is None:
            raise RuntimeError("ffmpeg is required to export H.264 video")
        command = [
            executable, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pixel_format", "bgr24",
            "-video_size", f"{width}x{height}", "-framerate", str(fps),
            "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "veryfast",
            "-threads", "2", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(path),
        ]
        return subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    @staticmethod
    def _finish_h264_writer(process: subprocess.Popen) -> None:
        if process.stdin is not None:
            process.stdin.close()
        error_output = process.stderr.read() if process.stderr is not None else b""
        return_code = process.wait()
        if return_code:
            message = error_output.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"ffmpeg H.264 export failed: {message}")

    def run(self, input_path: str | Path, output_dir: str | Path,
            sample_fps: float = 5.0, swap_teams: bool = False) -> dict:
        if sample_fps <= 0:
            raise ValueError("sample_fps must be greater than zero")
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise RuntimeError(f"Impossible d'ouvrir la video: {input_path}")
        source_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        detect_step = sampling_step(source_fps, sample_fps)

        self._reset()
        cache = DetectionCache(output_dir, input_path, self.model_config, detect_step)
        frame_index = 0
        sampled_frames = []
        detection_counts = []
        main_counts = []
        ball_frames = 0
        replay_samples = []
        segments = []
        current_segment = None
        cluster_sizes = []
        team_votes: dict[int, Counter] = {}
        track_lengths: Counter = Counter()
        started = time.perf_counter()
        gate = FrameGate(getattr(self,"tv",True))
        removed_off_field = 0

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame_index % detect_step == 0:
                    time_s = frame_index / source_fps
                    detections = cache.get(frame_index, frame, self._detect)
                    if frame_index % (detect_step * 5) == 0 and getattr(self,"progress",None):
                        self.progress(frame_index/max(total_frames,1))
                    if frame_index % (detect_step * 20) == 0:
                        done = (frame_index + 1) / max(total_frames, 1)
                        eta = (time.perf_counter()-started) * (1-done) / done
                        print(f"Détection {100*done:.1f}% | estimation {eta:.0f} s", flush=True)
                    detections = self.identity.unique_people(detections)
                    players = [
                        item["bbox"] for item in detections
                        if item["class"] in TEAM_CLASSES
                    ]
                    shot = gate.classify(frame,time_s,players)
                    shot["time_s"] = round(time_s, 3)
                    shot["frame"] = frame_index
                    if shot["label"] != "main":
                        replay_samples.append(shot)

                    label = shot["label"]
                    if current_segment and current_segment["label"] == label:
                        current_segment["end_s"] = shot["time_s"]
                    else:
                        if current_segment:
                            segments.append(current_segment)
                        current_segment = {
                            "start_s": shot["time_s"],
                            "end_s": shot["time_s"],
                            "label": label,
                        }

                    if label == "main":
                        if getattr(self, "tv", False):
                            before = len(detections)
                            detections = self.identity.on_field(frame, detections)
                            removed_off_field += before - len(detections)
                            players = [o["bbox"] for o in detections if o["class"] in TEAM_CLASSES]
                        self.team_classifier.assign(frame, detections)
                        self._track(detections)
                        tracked = [item for item in detections if item["class"] in TRACKED_CLASSES]
                        self.identity.update(frame, tracked)
                        player_count = len(players)
                        main_counts.append(player_count)
                        ball_frames += int(any(
                            item["class"] == "ball" for item in detections
                        ))
                        cluster_sizes.append(self.team_classifier.last_cluster_sizes)
                    else:
                        self.identity.pause(frame)
                        tracked = []

                    detection_counts.append({
                        "frame": frame_index,
                        "time_s": round(time_s, 3),
                        "shot": label,
                        "detections": len(detections),
                        "players": len(players),
                        "tracked": len(tracked),
                    })
                    sampled_frames.append({
                        "frame": frame_index,
                        "label": label,
                        "objects": tracked + [
                            dict(item) for item in detections
                            if item["class"] == "ball"
                        ] if label == "main" else [],
                    })
                frame_index += 1
        finally:
            cap.release()
            cache.close()
        if not frame_index or (total_frames > 0 and frame_index < total_frames - 1):
            raise RuntimeError("Lecture incomplète du fichier vidéo")
        if current_segment:
            segments.append(current_segment)

        self.track_ids = self.identity.confirmed
        rejected = 0
        last_team = {}
        raw_changes = 0
        for sample, counts in zip(sampled_frames, detection_counts):
            confirmed = []
            for item in sample["objects"]:
                if item["class"] == "ball":
                    confirmed.append(item)
                    continue
                key = item["track_id"]
                if key not in self.track_ids:
                    rejected += 1
                    continue
                confirmed.append(item)
                track_lengths[key] += 1
                if "team" in item:
                    team = 3-item["team"] if swap_teams else item["team"]
                    raw_changes += int(key in last_team and last_team[key] != team)
                    last_team[key] = team
                    team_votes.setdefault(key, Counter())[team] += 1
            sample["objects"] = confirmed
            counts["tracked"] = sum("track_id" in obj for obj in confirmed)
        team_by_track = _team_majority(team_votes)
        team_switches = 0
        exported_labels = {}
        csv_path = output_dir / "tracks.csv"
        csv_fields = [
            "frame", "time_s", "track_id", "team", "class", "confidence",
            "x1", "y1", "x2", "y2",
        ]
        with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
            csv_writer = csv.DictWriter(csv_file, fieldnames=csv_fields)
            csv_writer.writeheader()
            csv_rows = 0
            for sample in sampled_frames:
                for item in sample["objects"]:
                    box = item["bbox"]
                    track_id = item.get("track_id", "")
                    team = (
                        team_by_track.get(track_id, "")
                        if item["class"] in TEAM_CLASSES else ""
                    )
                    if team != "":
                        team_switches += int(exported_labels.get(track_id, team) != team)
                        exported_labels[track_id] = team
                    csv_writer.writerow({
                        "frame": sample["frame"],
                        "time_s": round(sample["frame"] / source_fps, 3),
                        "track_id": track_id,
                        "team": team,
                        "class": item["class"],
                        "confidence": round(item["confidence"], 4),
                        "x1": round(box[0], 2), "y1": round(box[1], 2),
                        "x2": round(box[2], 2), "y2": round(box[3], 2),
                    })
                    csv_rows += 1

        contact_frames, reused_parts = render(
            self, input_path, output_dir, source_fps, width, height,
            frame_index, sampled_frames, team_by_track, cache.key)
        elapsed = time.perf_counter() - started
        for index, image in enumerate(contact_frames):
            cv2.imwrite(str(output_dir / f"contact_{index:02d}.jpg"), image)
        cv2.imwrite(
            str(output_dir / "contact_sheet.jpg"),
            self._contact_sheet(contact_frames),
        )
        duration_s = frame_index / source_fps if source_fps else 0
        track_lengths_list = list(track_lengths.values())
        stats = {
            "input": str(input_path),
            "frames": frame_index,
            "duration_s": round(duration_s, 3),
            "players_per_main_frame": {
                "average": round(float(np.mean(main_counts)), 3) if main_counts else None,
                "median": _median(main_counts),
                "max": max(main_counts) if main_counts else None,
            },
            "detection_fps": round(source_fps / detect_step, 4),
            "step_frames": detect_step,
            "cache_hits": cache.hits,
            "reused_video_parts": reused_parts,
            "reused_inference_seconds": round(cache.saved_seconds, 3),
            "raw_team_label_changes": raw_changes,
            "unconfirmed_observations": rejected,
            "duplicates_suppressed": self.identity.duplicates,
            "field_filter_removed": removed_off_field,
            "candidate_ids": self.identity.next_id - 1,
            "raw_byte_ids": len(self.identity.byte_ids),
            "var_banner_samples": sum(s["var_banner_detected"] for s in replay_samples),
            "sampled_frame_count": len(detection_counts),
            "detections_per_frame": detection_counts,
            "detection_summary": {
                "average_all_detections_per_sampled_frame": round(
                    float(np.mean([item["detections"] for item in detection_counts])), 3
                ) if detection_counts else None,
                "average_player_detections_per_main_frame": round(
                    float(np.mean(main_counts)), 3
                ) if main_counts else None,
                "main_shot_sampled_frames": len(main_counts),
                "replay_sampled_frames": len(replay_samples),
            },
            "number_of_tracks": len(self.track_ids),
            "tracks_csv_rows": csv_rows,
            "maximum_track_id": max(self.track_ids) if self.track_ids else 0,
            "median_track_length": _median(track_lengths_list),
            "track_length_samples": {
                "median": _median(track_lengths_list),
                "max": max(track_lengths_list) if track_lengths_list else 0,
                "unit": "sampled main-shot detections",
            },
            "ball_percent_sampled_frames": round(
                100 * ball_frames / max(1, len(main_counts)), 3
            ),
            "team_assignment": "majority vote per track",
            "team_switches_after_majority_vote": team_switches,
            "replay_segments": segments,
            "replay_samples": replay_samples,
            "processing_time_s": round(elapsed, 3),
            "processing_time_per_video_minute": round(
                elapsed / max(duration_s / 60, 1e-9), 3
            ),
            "model": self.model_config["name"],
            "model_file": self.model_config["file"],
            "imgsz": self.model_config["input_size"],
            "conf": self.model_config["threshold"],
            "device": str(getattr(getattr(self, "custom", None), "provider", self.device)),
            "tracker": {
                "name": "ByteTrack + motion and kit association",
                "association": self.identity.config,
                "track_activation_threshold": TRACKER_ACTIVATION_THRESHOLD,
                "lost_track_buffer": TRACKER_BUFFER,
                "minimum_matching_threshold": TRACKER_MATCH_THRESHOLD,
            },
            "video_codec": "H.264 (libx264)",
            "team_cluster_sizes_sampled": cluster_sizes,
        }
        stats["inference_and_pipeline_seconds_per_minute"] = round(
            (elapsed + cache.saved_seconds) * 60 / duration_s, 3)
        with (output_dir / "tracker.json").open("w", encoding="utf8") as config_file:
            json.dump(stats["tracker"], config_file, indent=2)
        with (output_dir / "stats.json").open("w", encoding="utf-8") as handle:
            json.dump(stats, handle, indent=2, ensure_ascii=False)
        return stats

    @staticmethod
    def _contact_sheet(images: list[np.ndarray]) -> np.ndarray:
        if not images:
            return np.zeros((100, 100, 3), dtype=np.uint8)
        thumb_w = 480
        thumbs = []
        for image in images:
            ratio = thumb_w / image.shape[1]
            thumbs.append(cv2.resize(image, (thumb_w, int(image.shape[0] * ratio))))
        row_h = max(image.shape[0] for image in thumbs)
        rows = []
        for start in range(0, len(thumbs), 3):
            row = thumbs[start:start + 3]
            row.extend([np.zeros((row_h, thumb_w, 3), dtype=np.uint8)] * (3 - len(row)))
            rows.append(np.hstack(row))
        return np.vstack(rows)
