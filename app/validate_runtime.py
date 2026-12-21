"""Select a static OpenVINO operating point on validation, then apply the original gates.

Does not change old comparison, deployment or test prediction files. The demo never
enters this evaluation. The same grouped holdout was used in the earlier comparison.
"""
import argparse
import json
from pathlib import Path
import statistics
import time
from zipfile import ZipFile

import cv2
import numpy as np

from app.accelerated import OpenVinoDetector
from app.analysis import save
from app.checkpoint import digest
from app.compare import BUNDLE, DATASET, MODEL, RESULT, compact
from app.deployment import decision, select_size
from app.evaluate import read_labels, score

ROOT = Path("outputs/training/football11n")
DEST = Path("outputs/runtime")
SIZES = (640, 768, 960, 1152)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def verify_weights():
    archive = ROOT / "football11n.zip"
    if digest(archive) != BUNDLE:
        raise ValueError("Le fichier ZIP ne correspond pas au projet.")
    with ZipFile(archive) as bundle:
        hashes = json.loads(bundle.read("sha256.json"))
        complete = json.loads(bundle.read("complete.json"))
        run = json.loads(bundle.read("experiment.json"))
        if (complete["epoch"], complete["total"], run["dataset"]) != (65, 65, DATASET):
            raise ValueError("Entraînement incomplet ou jeu de données différent.")
    for path in (MODEL, MODEL.with_suffix(".pt")):
        if digest(path) != hashes[path.name]:
            raise ValueError(f"Poids différents {path.name}")
    return hashes[MODEL.name]


def evaluate(device, size, split, dest, sha, threads):
    import openvino as ov
    folder = dest / f"{split}-{size}"
    folder.mkdir(exist_ok=True, parents=True)
    files = [Path(name) for name in Path(f"datasets/grouped/{split}.txt").read_text(encoding="utf8").splitlines()]
    detector = OpenVinoDetector(MODEL, size, .05, .05, threads, device)
    # Warm up on validation only, including before the test run.
    first = Path("datasets/grouped/val.txt").read_text(encoding="utf8").splitlines()[0]
    warm = cv2.imread(first)
    for _ in range(3):
        detector(warm)
    raw = []
    for index, path in enumerate(files):
        frame = cv2.imread(str(path))
        if frame is None:
            raise ValueError(f"Image absente {path.name}")
        labels = read_labels(path, frame.shape)
        if split == "test":
            for reference in ["best_pt_1280_4_test", "yolo11n_onnx_640_2_test"]:
                item = read(RESULT / reference / f"{index:03}.json")
                if item["labels"] != labels or item["source"] != path.name:
                    raise ValueError("Les entrées du test ne correspondent pas aux références.")
        start = time.perf_counter()
        boxes = detector(frame)
        ms = 1000 * (time.perf_counter() - start)
        result = dict(source=path.name, labels=labels, boxes=boxes, latency_ms=round(ms, 3))
        save(folder / f"{index:03}.json", result)
        raw.append(result)
    times = [r["latency_ms"] for r in raw]
    report = dict(hardware=detector.hardware, provider=detector.provider,
                  openvino=ov.__version__, sha256=sha, threads=threads, shape=detector.shape,
                  images=len(raw), split=split, size=size, conf=.23, ball_conf=.16,
                  median_ms=round(statistics.median(times), 2),
                  p95_ms=round(float(np.percentile(times, 95)), 2),
                  metrics=score(raw, .23, .16))
    save(folder / "summary.json", report)
    print(split, size, compact(report), flush=True)
    return report


def compare(device, threads, deploy=False):
    import openvino as ov
    cv2.setNumThreads(1)
    sha = verify_weights()
    dest = DEST / device.lower()
    dest.mkdir(exist_ok=True, parents=True)
    summary = dict(backend="openvino", device=device, openvino=ov.__version__,
                   threads=threads, epoch=65, bundle=BUNDLE, sha256=sha, val={})
    for size in SIZES:
        row = evaluate(device, size, "val", dest, sha, threads)
        summary["val"][str(size)] = compact(row)
        save(dest / "comparison.json", summary)
    selected = select_size(summary["val"])
    summary["size"] = selected
    save(dest / "selection.json", summary)
    print("Selected on validation", selected, flush=True)
    holdout = evaluate(device, selected, "test", dest, sha, threads)
    summary["hardware"] = holdout["hardware"]
    summary["test"] = compact(holdout)
    for name, prefix, model in [("baseline", "best_pt_1280_4", "best.pt"),
                                ("generic", "yolo11n_onnx_640_2", "yolo11n.onnx")]:
        ref = read(RESULT / (prefix + "_test") / "summary.json")
        if ref["sha256"] != digest(Path("models") / model) or ref["images"] != holdout["images"]:
            raise ValueError("Les références ont changé.")
        summary[name] = compact(ref)
    summary.update(decision(summary["test"], summary["generic"], summary["baseline"]))
    save(dest / "comparison.json", summary)
    if deploy and summary["live_accepted"]:
        save(dest / "deployment.json", summary)
    print("Accepted", summary["live_accepted"], summary["checks"], summary["targets"], flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["CPU", "GPU"], default="GPU")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--deploy", action="store_true")
    options = parser.parse_args()
    compare(options.device, options.threads, options.deploy)
