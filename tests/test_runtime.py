"""Runtime selection, geometry and download limits are independent of sample assets."""
import json
from dataclasses import asdict

import pytest

from app import deployment
from app.calibration import project
from app.demo_media import extract
from app.virtual_camera import CameraTrack, Rig


def test_validated_runtime_recomputes_gates_and_checks_hardware(tmp_path, monkeypatch):
    # Even a syntactically valid receipt must lose to a failed holdout comparison.
    accepted = dict(mean_matches=20, precision=.86, median_ms=120, p95_ms=225,
                    ball_f1=.2, ball_recall=.25)
    row = dict(backend="openvino", live_accepted=True, device="GPU", hardware="Test",
               sha256=deployment.SPECIALIZED_SHA256, size=960, epoch=65, openvino="2026",
               val={"960": accepted}, test=accepted,
               generic=dict(accepted, mean_matches=10, ball_f1=0),
               baseline=dict(accepted, median_ms=1200))
    model, receipt = tmp_path / "candidate.onnx", tmp_path / "report.json"
    model.touch()
    receipt.write_text(json.dumps(row))
    monkeypatch.setattr(deployment, "verified", lambda *args: row)
    monkeypatch.setattr(deployment, "runtime_ready", lambda *args: True)
    assert deployment.qualified(model, receipt, "GPU") == row
    assert deployment.qualified(model, receipt, "CPU") is None
    row["test"] = dict(accepted, ball_f1=0)
    assert deployment.qualified(model, receipt, "GPU") is None
    row["test"] = accepted
    monkeypatch.setattr(deployment, "runtime_ready", lambda *args: False)
    assert deployment.qualified(model, receipt, "GPU") is None


@pytest.mark.parametrize("yaw", [-.73, .0, .73])
def test_moving_camera_roundtrip_and_quality_gate(yaw):
    rig = Rig()
    data = dict(rig=asdict(rig), yaw=[.5, yaw],
                quality=dict(landmarks=65, median_m=.4, p80_m=.85))
    camera = CameraTrack(data, 25)
    point = [52.5 + 35*yaw, 33.]
    pixel = project(rig.projection(yaw), [point])[0]
    assert camera.at(.04, (360, 640)).point(pixel/2) == pytest.approx(point)
    assert not camera.at(.08, (720, 1280)).valid
    assert not camera.at(.04, (300, 300)).valid
    camera.quality["median_m"] = 2.
    assert not camera.at(.04, (720, 1280)).valid


@pytest.mark.parametrize("start,duration", [(0, 601), (0, 0), (-1, 30)])
def test_media_excerpts_are_bounded(start, duration):
    with pytest.raises(ValueError):
        extract("118576-2", start, duration)
