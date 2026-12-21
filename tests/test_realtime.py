"""Tests for the real-time pipeline. No demonstration events enter the model."""
from __future__ import annotations

import json
from queue import Queue
from threading import Event
import time

import cv2
import numpy as np
import pytest

from app.analysis import Ball
from app.calibration import Calibration
from app.observations import BallEvidence, KeeperEvidence, on_pitch, pitch_polygon
from app.realtime import Realtime, Telemetry, advance_people, calibrated_camera, replace_latest
from app.validate_shots import ideal, observed


def test_newest_tick_displaces_only_waiting_frame():
    q = Queue(1)
    assert replace_latest(q, 3) == 0
    assert replace_latest(q, 4) == 1
    assert q.get_nowait() == 4


def test_paint_feedback_uses_monotonic_serial():
    meter = Telemetry()
    assert not meter.ack(1, float("nan"))
    assert meter.ack(2, 284.2)
    assert not meter.ack(2, 241.2)
    assert not meter.ack(1, 50)
    assert not meter.ack(3, -105)
    assert meter.ack(4, 103.4)
    meter.started = 1
    meter.finished = 7
    meter.observe(dict(inferred=False, t=1.12), 2.)
    meter.observe(dict(inferred=True, inference_ms=95., t=1.27), 3.)
    out = meter.summary()
    assert out["analysed"] == 1 and out["results"] == 2
    assert out["max_latency_ms"] == 284.2 and out["painted"] == 2
    assert out["mean_fps"] == pytest.approx(1/6, abs=.001)


def test_alignment_expires_and_respects_pitch_translation():
    person = dict(id=7, bbox=[32, 8, 38, 24], velocity=[155, 0], safe=True,
                  world=[3.5, 2.4], ground_velocity=[1, 0])
    old = np.diag([.1, .1, 1.])
    H = old.copy()
    H[0, 2] = -2.
    cal = Calibration(H, .9, reason="")
    moved, = advance_people([person], .2, old, cal)
    np.testing.assert_allclose(moved["bbox"], [54, 8, 60, 24])
    assert person["bbox"] == [32, 8, 38, 24]
    assert moved["world"][0] == pytest.approx(3.7)
    assert not advance_people([person], .38, old, cal)[0]["safe"]
    assert not advance_people([person], .6)
    assert not advance_people([person], -.1)


def test_no_opaque_trajectory_or_fake_jersey():
    field = ideal()
    path = Ball()
    for t, x in [(0., 80), (.2, 80.5), (.4, 85.)]:
        candidates = observed([x, 34.])
        candidates[0].update(confidence=0., motion_quality=.92, source="mouvement")
        obj = path.update(t, candidates, field, [], 1050)
        assert "shot" not in obj
    assert path.update(.6, [], field, [], 1050) is None


def test_no_false_velocity_from_weak_frame():
    path = Ball()
    for t, x, conf in [(0.,80,.9), (.2,80.5,.91), (.25,81.2,.2), (.4,85.,.95)]:
        candidates = observed([x,34.])
        candidates[0]["confidence"] = conf
        obj = path.update(t,candidates,ideal(),[],1050)
    assert obj["shot"]["speed_m_s"] == 22.5
    assert obj["shot"]["release_s"] == .2


def test_colour_outlier_needs_repeated_goal_area_evidence():
    kits = np.array([[24.,131.,90.],[54.,123.,121.]])
    estimator = KeeperEvidence()
    for i in range(7):
        t = i/6
        assert not estimator.update(1,t,[28,170,137],kits,[57,34],.96)
        assert not estimator.update(2,t,kits[0],kits,[3,34],.88)
        result = estimator.update(3,t,[28,170,137],kits,[102,31],.85)
        if i < 4:
            assert not result
    assert result
    assert not estimator.update(3,1.01,[28,170,137],kits,[89,34],.86)
    assert not estimator.update(3,3.,[28,170,137],kits,[101,34],.86)


def test_motion_respects_scale_and_ignores_stationary_objects():
    f = np.full((680,1050,3), (44,125,43), np.uint8)
    cal = Calibration(np.diag([.1,.1,1]), .95, reason="")
    assert pitch_polygon(cal.H,1050,680) is not None
    ev = BallEvidence()
    for i in range(5):
        img=f.copy()
        cv2.circle(img,(180,205),2,(240,250,252),-1)
        cv2.circle(img,(450+i*8,300),2,(235,240,242),-1)
        found=ev.select(img, i*.08, cal, [], [])
        if i >= 2:
            assert found[0]["source"] == "mouvement"
            assert found[0]["corroborated"] and not found[0]["confidence"]
            assert found[0]["bbox"][0] > 440
        else:
            assert not found
    assert not ev.select(img, 1.6, cal, [], [])
    assert not ev.select(img, 1.7, Calibration(), [], [])


def test_projected_filter_drops_impossible_bodies_and_duplicates():
    good = {"bbox":[30,122,40,142]}
    duplicate = {"bbox":[31,123,41,142]}
    shoe = {"bbox":[34,139,40,142]}
    off_pitch = {"bbox":[1100,122,1110,142]}
    people = [good, duplicate, shoe, off_pitch]
    assert on_pitch(people, Calibration()) == people
    assert on_pitch(people, Calibration(np.diag([.1,.1,1]), .95, reason="")) == [good]


def test_geometry_must_belong_to_same_media(tmp_path):
    path = tmp_path/"test.mp4"
    path.write_bytes(b"changed")
    path.with_suffix(".camera.json").write_text(json.dumps(dict(sha256="0"*64)))
    with pytest.raises(ValueError, match="correspondent"):
        calibrated_camera(path)


class SlowFixture:
    """Block exactly one test frame to exercise the pending queues reliably."""
    def __init__(self):
        self.camera = None
        self.first = Event()
        self.release = Event()
        self.closed = False

    def process(self, image, t, **kw):
        self.first.set()
        assert self.release.wait(timeout=5)
        return dict(t=t, inference_ms=1., people=[], pause=False, inferred=True, ball=None)

    def close(self):
        self.closed = True


def test_bounded_overload_seek_and_cleanup():
    jpeg = cv2.imencode(".jpg",np.zeros((40,80,3),np.uint8))[1].tobytes()
    engine = SlowFixture()
    stream = Realtime(engine).start()
    try:
        with pytest.raises(ValueError):
            stream.offer(float("nan"),0)
        with pytest.raises(RuntimeError):
            stream.start()
        stream.offer(5.,0,jpeg)
        assert engine.first.wait(2.)
        for index in range(1,91):
            stream.offer(5.+index/25, index, jpeg)
        stream.offer(.08,95,jpeg)
        stream.offer(.08,96,jpeg)
        assert stream.epoch == 1
        assert stream.stats.received == 92
        assert all(q.maxsize==1 and q.qsize()<=1 for q in [stream.clock,stream.pending,stream.completed])
        until = time.monotonic()+1
        while (not stream.pending.qsize() or stream.clock.qsize()) and time.monotonic()<until:
            time.sleep(.005)
    finally:
        engine.release.set()
        data = stream.close()
    assert not stream.error and stream.stopped.is_set() and engine.closed
    assert data["dropped"]>40 and data["analysed"] == 1
    assert stream.latest["t"] == .08
    assert all(r["epoch"]==1 for r in stream.history)
    assert stream.close()==data


def test_decode_failure_never_counts_as_inference():
    stream=Realtime(SlowFixture()).start()
    stream.offer(0,2,b"broken")
    data=stream.close()
    assert data["drop_reasons"]["decode"] == 1
    assert not data["analysed"] and data["latency_ms"] is None


def test_slow_seek_keeps_the_single_frame_at_pause_but_never_an_old_epoch():
    stream=Realtime(SlowFixture())
    stream.offer(10,2)
    first=stream.clock.get_nowait()
    first.received-=3.
    assert not stream.obsolete(first,.5)
    stream.offer(10.04,3)
    assert stream.obsolete(first,.5)
    other=stream.clock.get_nowait()
    stream.offer(2,4,discontinuity=True)
    assert stream.obsolete(other,10.)
