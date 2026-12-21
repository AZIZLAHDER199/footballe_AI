import argparse
import statistics
import time
from pathlib import Path

import cv2
from ultralytics import YOLO


def sample_frames(path: str, count: int = 15):
    cap = cv2.VideoCapture(path)
    total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    indexes = [round(index * (total - 1) / max(1, count - 1)) for index in range(count)]
    frames = []
    for index in indexes:
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()
        if ok:
            frames.append(frame)
    cap.release()
    return frames


def benchmark(model_path: str, video: str, imgsz: int, frames: list) -> dict:
    model = YOLO(model_path)
    durations, player_counts, referee_counts, ball_frames = [], [], [], 0
    for frame in frames:
        started = time.perf_counter()
        result = model.predict(frame, imgsz=imgsz, conf=0.25, device="cpu", verbose=False)[0]
        durations.append((time.perf_counter() - started) * 1000)
        names = result.names
        classes = [names[int(value)] for value in result.boxes.cls.cpu().numpy()] if result.boxes else []
        player_counts.append(sum(name in {"player", "goalkeeper"} for name in classes))
        referee_counts.append(sum(name == "referee" for name in classes))
        ball_frames += int("ball" in classes)
    return {
        "imgsz": imgsz,
        "ms_per_frame_median": round(statistics.median(durations), 2),
        "players_plus_goalkeeper_average": round(sum(player_counts) / len(player_counts), 3),
        "referees_average": round(sum(referee_counts) / len(referee_counts), 3),
        "ball_percent_frames": round(100 * ball_frames / len(frames), 3),
        "frames": len(frames),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/best.pt")
    parser.add_argument("--video", default="sample/sample_30s.mp4")
    parser.add_argument("--existing-onnx", help="Benchmark a saved export without overwriting weights")
    args = parser.parse_args()
    if args.existing_onnx:
        onnx_path = args.existing_onnx
    else:
        model = YOLO(args.model)
        try:
            exported = model.export(format="onnx", imgsz=1280, dynamic=True, simplify=False,
                                    opset=17, device="cpu")
            onnx_path = str(exported)
            print(f"ONNX export: success ({onnx_path})")
        except Exception as error:
            print(f"ONNX export: failed ({type(error).__name__}: {error})")
            onnx_path = args.model
    frames = sample_frames(args.video)
    for size in (1280, 960, 640):
        print(benchmark(onnx_path, args.video, size, frames))


if __name__ == "__main__":
    main()
