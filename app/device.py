"""Test the graphics processor for real, keep the user's preference and estimate local time.

A test result lives in memory only. It is repeated at every start, because a driver
update, an eGPU or another program can change the answer between two sessions.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
from threading import Lock, Thread
import time

ROOT = Path(__file__).resolve().parents[1]
MODES = {"auto": "Automatique", "cuda": "GPU local", "cpu": "CPU", "colab": "Google Colab"}
MARK = "ONZE-RESULT "
FAILURES = ("cuda", "cublas", "cudnn", "nvml", "out of memory", "gpu", "device-side assert")


class DeviceFailure(RuntimeError):
    """The accelerator stopped working. Results already saved remain valid."""


def gpu_failure(exc):
    """Recognise driver, kernel and memory errors raised by PyTorch or ONNX Runtime."""
    if isinstance(exc, DeviceFailure):
        return True
    if type(exc).__name__ in ("OutOfMemoryError", "AcceleratorError"):
        return True
    # ONNX Runtime has its own exception types, which do not derive from RuntimeError.
    runtime = isinstance(exc, RuntimeError) or type(exc).__module__.startswith("onnxruntime")
    return runtime and any(word in str(exc).lower() for word in FAILURES)


def explain(exc):
    if "out of memory" in str(exc).lower() or type(exc).__name__ == "OutOfMemoryError":
        return "Mémoire du GPU insuffisante."
    return "Le GPU a cessé de répondre."


def probe():
    """Run a small YOLO pass, non-maximum suppression included, on the first CUDA device."""
    import numpy as np
    import torch
    if not torch.cuda.is_available():
        if shutil.which("nvidia-smi"):
            reason = ("Carte NVIDIA présente, mais cette installation de PyTorch ne peut pas l’utiliser."
                      if torch.version.cuda is None else "Carte NVIDIA présente, mais CUDA ne répond pas.")
        else:
            reason = "Aucun GPU NVIDIA détecté."
        return dict(ok=False, name=None, reason=reason)
    name = torch.cuda.get_device_name(0)
    try:
        from ultralytics import YOLO
        image = np.random.default_rng(3).integers(0, 255, (320, 320, 3), np.uint8)
        # Random weights need no download. A near-zero threshold keeps boxes for the NMS.
        net = YOLO("yolo11n.yaml", task="detect")
        net.predict(image, imgsz=320, conf=1e-4, device=0, verbose=False)
        if next(net.model.parameters()).device.type != "cuda":
            raise RuntimeError("CUDA was not used")
        memory = torch.cuda.get_device_properties(0).total_memory
        return dict(ok=True, name=name, reason="", memory_gb=round(memory / 1024**3, 1))
    except Exception as exc:
        return dict(ok=False, name=name, reason=explain(exc), detail=type(exc).__name__)


def child(*args, timeout=150):
    """Isolate native crashes and the memory of PyTorch from the studio process."""
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    env = dict(os.environ, PYTHONUTF8="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    result = subprocess.run([sys.executable, "-m", "app.device", *map(str, args)], cwd=ROOT, env=env,
                            capture_output=True, text=True, encoding="utf8", errors="replace",
                            timeout=timeout, creationflags=flags)
    lines = [line for line in result.stdout.splitlines() if line.startswith(MARK)]
    if not lines:
        raise RuntimeError("Le contrôle s’est arrêté sans résultat.")
    data = json.loads(lines[-1][len(MARK):])
    if data.get("error"):
        raise RuntimeError(data["error"])
    return data


def isolated_probe():
    try:
        return child("probe")
    except (RuntimeError, OSError, ValueError, subprocess.TimeoutExpired):
        return dict(ok=False, name=None, reason="Le test du GPU n’a pas abouti.")


class Monitor:
    """The studio's current knowledge of the GPU. Never written to disk."""
    def __init__(self, test=isolated_probe):
        self.test = test
        self.lock = Lock()
        self.value = None
        self.thread = None

    def _run(self):
        value = self.test()
        with self.lock:
            self.value = value

    def start(self):
        """Begin a new test unless one is already running."""
        with self.lock:
            if self.thread is None or not self.thread.is_alive():
                self.value = None
                self.thread = Thread(target=self._run, name="gpu-test", daemon=True)
                self.thread.start()
            return self.thread

    def result(self):
        """Wait for the answer. Call from a worker thread, never from the event loop."""
        if self.value is None:
            self.start().join()
        return self.value or dict(ok=False, name=None, reason="Le test du GPU n’a pas abouti.")

    def failed(self, reason):
        """A failure during an analysis overrides the earlier successful test."""
        with self.lock:
            name = (self.value or {}).get("name")
            self.value = dict(ok=False, name=name, reason=reason)

    def snapshot(self):
        return dict(self.value) if self.value else None


def preference(store):
    try:
        mode = json.loads((store / "preferences.json").read_text(encoding="utf8"))["device"]
    except (OSError, ValueError, KeyError, TypeError):
        return "auto"
    return mode if mode in MODES else "auto"


def set_preference(store, mode):
    if mode not in MODES:
        raise ValueError("Appareil de calcul inconnu.")
    from app.analysis import save
    save(store / "preferences.json", dict(device=mode))


def label(mode, gpu):
    """Short description of what the next analysis will use."""
    if mode == "colab":
        return "Google Colab"
    if mode == "cpu":
        return "CPU"
    if gpu is None:
        return "Test du GPU…"
    if gpu["ok"]:
        return "GPU · " + gpu["name"]
    return "CPU · aucun GPU utilisable" if mode == "auto" else "GPU indisponible"


def estimate(folder, registry, frames=3):
    """Time a few real frames on the CPU. Keep them in the cache, so the work is not lost."""
    import cv2
    from app.checkpoint import DetectionCache
    from app.pipeline import Pipeline, sampling_step
    folder = Path(folder)
    source = folder / "source.mp4"
    cap = cv2.VideoCapture(str(source))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or total < 1:
            raise ValueError("Vidéo illisible")
        step = sampling_step(fps)
        samples = (total + step - 1) // step
        pipe = Pipeline(registry, device="cpu")
        cache = DetectionCache(folder, source, pipe.model_config, step)
        times = []
        try:
            # Read in order. A seek can land on a neighbouring frame, and these
            # detections are kept for the real analysis.
            for index in range(min(total, step * (frames - 1) + 1)):
                if not cap.grab():
                    break
                if index % step:
                    continue
                ok, frame = cap.retrieve()
                if not ok:
                    break
                if not index:
                    pipe._detect(frame)  # warm-up, not measured
                hits, saved, start = cache.hits, cache.saved_seconds, time.perf_counter()
                cache.get(index, frame, pipe._detect)
                times.append(cache.saved_seconds - saved if cache.hits > hits
                             else time.perf_counter() - start)
        finally:
            cache.close()
    finally:
        cap.release()
    if not times:
        raise ValueError("Aucune image mesurable")
    each = statistics.median(times)
    return dict(seconds=round(each * samples), ms_per_frame=round(each * 1000), measured=len(times),
                samples=samples, video_s=round(total / fps, 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["probe", "estimate"])
    parser.add_argument("folder", nargs="?", type=Path)
    parser.add_argument("--registry", type=Path)
    args = parser.parse_args()
    try:
        data = probe() if args.action == "probe" else estimate(args.folder, args.registry)
    except Exception as exc:
        data = dict(error=str(exc)[:200] or type(exc).__name__)
    print(MARK + json.dumps(data, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
