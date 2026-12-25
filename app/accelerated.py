"""Static-shape CPU/iGPU execution of the verified dynamic ONNX model."""
from __future__ import annotations

import ast
import math
from pathlib import Path

from app.detector import LABELS, decode, resize_input


class OpenVinoDetector:
    """One inference request per instance. Keep application queues outside the runtime."""

    def __init__(self, path, size=768, threshold=.23, ball_threshold=.16, threads=3,
                 device="CPU", aspect=16/9):
        import openvino as ov
        import onnx

        self.path = str(path)
        self.size = size
        self.threshold = threshold
        self.ball_threshold = ball_threshold
        meta = {p.key: p.value for p in onnx.load(self.path, load_external_data=False).metadata_props}
        names = ast.literal_eval(meta["names"])
        self.labels = tuple(names[i] for i in range(len(names)))
        if set(self.labels) != set(LABELS):
            raise ValueError("Le modèle doit distinguer les quatre classes du football.")
        self.generic = False
        stride = int(meta.get("stride", 32))
        self.shape = (math.ceil(size / aspect / stride) * stride, size)
        core = ov.Core()
        cache = Path(__file__).resolve().parents[1] / "outputs/runtime/openvino"
        cache.mkdir(parents=True, exist_ok=True)
        core.set_property({"CACHE_DIR": str(cache)})
        model = core.read_model(self.path)
        model.reshape([1, 3, *self.shape])
        config = {"PERFORMANCE_HINT": "LATENCY"}
        if device == "CPU":
            config.update(INFERENCE_NUM_THREADS=threads, NUM_STREAMS=1, ENABLE_CPU_PINNING=False)
        self.provider = f"OpenVINO {device}"
        self.hardware = core.get_property(device, "FULL_DEVICE_NAME")
        self.compiled = core.compile_model(model, device, config)
        self.request = self.compiled.create_infer_request()

    def __call__(self, frame):
        blob, mapping = resize_input(frame, self.size, self.shape)
        self.request.infer([blob], share_inputs=True)
        result = self.request.get_output_tensor().data
        return decode(result, mapping, frame.shape, self.labels, self.threshold, self.ball_threshold)


def create_detector(config, cuda=True):
    from app.detector import Detector
    params = dict(path=config["file"], size=config["input_size"],
                  threshold=config["threshold"], ball_threshold=config.get("ball_threshold", config["threshold"]),
                  threads=config.get("threads", 3))
    if config.get("backend") == "openvino":
        return OpenVinoDetector(**params, device=config["device"])
    return Detector(**params, cuda=cuda)
