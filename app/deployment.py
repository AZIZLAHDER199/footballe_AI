"""Promotion requires a hash-bound comparison with the held-out detector evidence."""
from functools import lru_cache
import json
from pathlib import Path

from app.checkpoint import digest

ROOT=Path(__file__).resolve().parents[1]
WEIGHTS=ROOT/"models/football11n.onnx"
RECEIPT=ROOT/"outputs/training/football11n/deployment.json"
RUNTIMES=ROOT/"outputs/runtime"
SPECIALIZED_SHA256="e868a0d1f32a41700e0a4f23ab7cfedc44ec41bd4a1b42f2810b76dc7ff87440"


@lru_cache(maxsize=2)
def verified(model,receipt,stat):
    try:
        cfg=json.loads(Path(receipt).read_text(encoding="utf8"))
        if (cfg["live_accepted"] is True and cfg["size"] in {416,512,640,768,960,1152}
                and cfg["sha256"]==digest(model) and cfg["epoch"]==65):
            return cfg
    except (OSError,ValueError,TypeError,KeyError):
        return None


@lru_cache(maxsize=4)
def runtime_ready(device, hardware, version):
    """Do not transfer a timing decision to a different device or OpenVINO release."""
    try:
        import openvino as ov
        core = ov.Core()
        return (ov.__version__ == version and device in core.available_devices
                and core.get_property(device, "FULL_DEVICE_NAME") == hardware)
    except (ImportError, RuntimeError, OSError):
        return False


def qualified(model, receipt, device):
    if not receipt.is_file():
        return None
    row = verified(model, receipt, (model.stat().st_mtime_ns, receipt.stat().st_mtime_ns))
    try:
        if (row and row["backend"] == "openvino" and row["device"] == device
                and row["sha256"] == SPECIALIZED_SHA256
                and select_size(row["val"]) == row["size"]
                and decision(row["test"], row["generic"], row["baseline"])["live_accepted"]
                and runtime_ready(device, row["hardware"], row["openvino"])):
            return row
    except (ValueError, KeyError, TypeError):
        return None


def active_model(model=WEIGHTS, receipt=None):
    if receipt is None:
        if model == WEIGHTS and model.is_file():
            for device in ("GPU", "CPU"):
                row = qualified(model, RUNTIMES / device.lower() / "deployment.json", device)
                if row:
                    return row
        receipt = RECEIPT
    if model.is_file() and receipt.is_file():
        return verified(model,receipt,(model.stat().st_mtime_ns,receipt.stat().st_mtime_ns))


def settings():
    cfg=active_model()
    if cfg:
        runtime = {key: cfg[key] for key in ("backend", "device", "threads") if key in cfg}
        return dict(file="models/football11n.onnx",threshold=.23,ball_threshold=.16,
                    input_size=cfg["size"],generic=False, **runtime)
    candidate=Path("models/yolo11n.onnx")
    return dict(file=str(candidate if candidate.exists() else Path("models/yolo11n.pt")),
                threshold=.23,ball_threshold=.16,input_size=640,generic=True)


def select_size(rows):
    # Fix the operating point on validation only. Speed is measured on the target CPU.
    eligible=[(int(size),row) for size,row in rows.items() if row["median_ms"]<=200]
    if not eligible:
        eligible=[(int(size),row) for size,row in rows.items() if row["median_ms"]<=350]
    if not eligible:
        return int(min(rows,key=lambda s:rows[s]["median_ms"]))
    return max(eligible,key=lambda x:(x[1]["mean_matches"]/22+(x[1]["ball_f1"] or 0),-x[1]["p95_ms"]))[0]


def decision(live,generic,reference):
    # A failed target is disclosed even when the live candidate is preferable to COCO.
    checks={
        "more_players_than_generic":live["mean_matches"]>generic["mean_matches"],
        "usable_player_precision":(live["precision"] or 0)>=.75,
        "better_ball_f1_than_generic":(live["ball_f1"] or 0)>(generic["ball_f1"] or 0),
        "faster_than_offline":live["median_ms"]<reference["median_ms"],
        "live_budget":live["median_ms"]<=350 and live["p95_ms"]<=550,
    }
    targets={"wide_20":live["mean_matches"]>=20,"median_200_ms":live["median_ms"]<200,
             "ball_recall_80":(live["ball_recall"] or 0)>=.8}
    return dict(live_accepted=all(checks.values()),checks=checks,targets=targets)
