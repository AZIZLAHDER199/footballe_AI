"""Causal live processing driven by the presentation clock of an actual video.

The browser supplies presented frame times for local media and JPEGs for external
sources. Only the newest unconsumed frame is retained at each stage. Inference
never receives a future frame, a replay file of detections or an event index.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
import json
import math
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Thread
import time

import cv2
import numpy as np

from app.analysis import Ball
from app.calibration import project
from app.checkpoint import digest
from app.observations import BallEvidence
from app.virtual_camera import CameraTrack


def replace_latest(queue, item):
    """A single producer can never wait on stale work."""
    try:
        queue.put_nowait(item)
        return 0
    except Full:
        try:
            queue.get_nowait()
        except Empty:
            pass
        else:
            queue.put_nowait(item)
            return 1
        queue.put_nowait(item)
        return 0


@dataclass(slots=True)
class Frame:
    t: float
    stamp: float
    serial: int
    epoch: int
    received: float
    jpeg: bytes | None = None
    image: np.ndarray | None = None


def calibrated_camera(path):
    """Only a sidecar for these exact video bytes can supply camera geometry."""
    metadata = path.with_suffix(".camera.json")
    data = json.loads(metadata.read_text(encoding="utf8"))
    if digest(path) != data["sha256"] or data["frames"] != len(data["yaw"]):
        raise ValueError("La vidéo et la calibration ne correspondent pas.")
    return CameraTrack(data, float(data["fps"]))


def advance_people(people, elapsed, old_H=None, new_cal=None):
    """Short constant-velocity tracks, with known lens changes on the edited clip."""
    if elapsed < -.001 or elapsed > .52:
        return []
    if elapsed <= 0 or not people:
        return people
    calibrated = new_cal and new_cal.valid and old_H is not None
    boxes = np.array([p["bbox"] for p in people])
    velocity = np.array([p.get("velocity", (0,0)) for p in people])
    dest = boxes + np.tile(velocity * min(elapsed, .3), (1,2))
    if calibrated:
        inv = np.linalg.inv(new_cal.H)
        camera_change = inv @ np.asarray(old_H)
        warped = project(camera_change, boxes.reshape(-1,2)).reshape(-1,4)
        valid = np.isfinite(warped).all(axis=1)
        dest[valid] = warped[valid]
        moving = [i for i,p in enumerate(people) if p.get("world") and p.get("ground_velocity")]
        if moving:
            shift = np.array([people[i]["ground_velocity"] for i in moving]) * min(elapsed, .28)
            old_positions = np.array([people[i]["world"] for i in moving])
            delta = project(inv, old_positions+shift) - project(inv, old_positions)
            dest[moving] += np.tile(delta,(1,2))
    out = []
    for p, box in zip(people, dest.tolist()):
        q = dict(p, bbox=box, safe=bool(p.get("safe") and elapsed < .3))
        if calibrated and p.get("ground_velocity") and p.get("world"):
            q["world"] = [v + s*min(elapsed,.28) for v,s in zip(p["world"], p["ground_velocity"])]
        out.append(q)
    return out


class Telemetry:
    """Counts full neural passes separately from ordering, capture and tracking."""
    def __init__(self):
        self.received = self.decoded = self.completed = self.inferred = self.tracked = 0
        self.intermediate_decodes = 0
        self.dropped = Counter()
        self.latency = deque(maxlen=12000)
        self.ends = deque(maxlen=240)
        self.processing = deque(maxlen=12000)
        self.started = self.finished = None
        self.acks = 0
        self.max_latency = 0.
        self.last_ack = -1
        self.first_t = self.last_t = None

    def observe(self, result, now):
        self.completed += 1
        if self.first_t is None:
            self.first_t = result["t"]
        self.last_t = result["t"]
        if result["inferred"]:
            self.ends.append(now)
            self.inferred += 1
            self.processing.append(result["inference_ms"])

    def ack(self, serial, delay):
        if serial <= self.last_ack or not math.isfinite(delay) or delay < 0:
            return False
        self.last_ack = serial
        self.acks += 1
        self.latency.append(delay)
        self.max_latency = max(self.max_latency, delay)
        return True

    def counters(self):
        now = self.finished or time.perf_counter()
        span = max(.001, now - (self.started or now))
        recent = list(self.ends)
        hz = sum(t > now-5 for t in recent) / min(5, span)
        return dict(received=self.received, decoded=self.decoded, analysed=self.inferred,
                    intermediate_decodes=self.intermediate_decodes,
                    results=self.completed, tracked=self.tracked, dropped=sum(self.dropped.values()),
                    drop_reasons=dict(self.dropped), elapsed_s=round(span,3),
                    fps=round(hz,2), mean_fps=round(self.inferred/span,3),
                    first_pts=self.first_t, last_pts=self.last_t,
                    latency_ms=round(self.latency[-1],1) if self.latency else None)

    def summary(self):
        def describe(samples):
            return {str(i):round(float(np.percentile(samples,i)),2) for i in (50,95,99)} if samples else {}
        return dict(**self.counters(), painted=self.acks, latency_percentiles_ms=describe(list(self.latency)),
                    max_latency_ms=round(self.max_latency,2) if self.latency else None,
                    processing_percentiles_ms=describe(list(self.processing)))


class Realtime:
    """Bounded decoder, detector and ball tracking. One instance per live session."""

    def __init__(self, engine, media=None, journal=None):
        self.engine = engine
        self.media = Path(media) if media else None
        self.camera = engine.camera
        self.journal = journal
        self.clock = Queue(maxsize=1)
        self.pending = Queue(maxsize=1)
        self.completed = Queue(maxsize=1)
        # Retain a small rolling set for fast ball observations between neural passes.
        self.recent = deque(maxlen=18)
        self.history = deque(maxlen=380)
        self.stats = Telemetry()
        self.latest = None
        self.shots = []
        self.epoch = 0
        self.last_t = None
        self.error = None
        self.threads = []
        self.stopping = Event()
        self.stopped = Event()
        self._read_done = Event()
        self._detect_done = Event()
        self._serial = 0
        self._last_shot = -10.

    def start(self):
        if self.threads:
            raise RuntimeError("La session est déjà ouverte.")
        cv2.setNumThreads(1)
        for name, func, done in (("capture", self._reader, self._read_done),
                                 ("yolo", self._detect, self._detect_done),
                                 ("tracking", self._track, self.stopped)):
            worker = Thread(target=self._run, args=(func, done), name="onze-"+name, daemon=True)
            self.threads.append(worker)
            worker.start()
        return self

    def _run(self, func, done):
        try:
            func()
        except Exception as exc:
            import logging
            logging.exception("Session interrompue")
            self.error = str(exc)[:240]
            self.stopping.set()
        finally:
            done.set()

    def offer(self, t, stamp, jpeg=None, *, discontinuity=False):
        if not math.isfinite(t) or t<0 or not math.isfinite(stamp):
            raise ValueError("Temps vidéo incorrect")
        if self.stopping.is_set():
            return
        if self.last_t is not None:
            if not discontinuity and abs(t-self.last_t) < .001:
                return
            if discontinuity or t < self.last_t or t-self.last_t > 1.25:
                self.epoch += 1
                self.history.clear()
                self.latest = None
                self._last_shot = -10.
        self.last_t = t
        now = time.perf_counter()
        if self.stats.started is None:
            self.stats.started = now
        self._serial += 1
        tick = Frame(t, stamp, self._serial, self.epoch, now, jpeg)
        self.stats.received += 1
        self.stats.dropped["capture"] += replace_latest(self.clock, tick)

    def _reader(self):
        cap = cv2.VideoCapture(str(self.media)) if self.media else None
        next_index = 0
        last_epoch = None
        try:
            if cap is not None:
                fps = cap.get(cv2.CAP_PROP_FPS)
                count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if not cap.isOpened() or not fps:
                    raise OSError("Source illisible")
            while not self.stopping.is_set() or not self.clock.empty():
                try:
                    tick = self.clock.get(timeout=.1)
                except Empty:
                    continue
                if self.obsolete(tick,.65):
                    self.stats.dropped["late_input"] += 1
                    continue
                if cap is not None:
                    # The source timestamp is the actual presented media PTS.
                    index = min(count-1, round(tick.t*fps))
                    if index < next_index or index-next_index > 20:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
                        next_index = index
                    # The browser can skip a display callback. Two just-elapsed
                    # camera frames may still be useful for ball motion. Never
                    # run YOLO on them or read beyond the presented timestamp.
                    bridge = self.camera and tick.epoch == last_epoch and index-next_index<=2
                    while next_index < index:
                        if not cap.grab():
                            raise OSError("Lecture vidéo interrompue")
                        if bridge:
                            ok, missed=cap.retrieve()
                            if ok:
                                self.recent.append(Frame(next_index/fps,tick.stamp,tick.serial,
                                                         tick.epoch,tick.received,image=missed))
                                self.stats.intermediate_decodes+=1
                        next_index += 1
                    ok, tick.image = cap.read()
                    if not ok:
                        raise OSError("Fin inattendue de la source")
                    next_index += 1
                    tick.t = index/fps
                    last_epoch = tick.epoch
                elif tick.jpeg:
                    tick.image = cv2.imdecode(np.frombuffer(tick.jpeg, np.uint8), cv2.IMREAD_COLOR)
                    tick.jpeg = None
                if tick.image is None:
                    self.stats.dropped["decode"] += 1
                    continue
                self.stats.decoded += 1
                self.recent.append(tick)
                self.stats.dropped["waiting_for_detector"] += replace_latest(self.pending, tick)
        finally:
            if cap is not None:
                cap.release()

    def obsolete(self,frame,limit):
        """Drop superseded work. A paused seek can be the only frame in a GOP."""
        return (frame.epoch != self.epoch or
                (frame.serial < self._serial and time.perf_counter()-frame.received > limit))

    def _detect(self):
        epoch = None
        try:
            while not self._read_done.is_set() or not self.pending.empty():
                try:
                    frame = self.pending.get(timeout=.1)
                except Empty:
                    continue
                if self.obsolete(frame,.5):
                    self.stats.dropped["late_detection"] += 1
                    continue
                if epoch != frame.epoch:
                    epoch = frame.epoch
                    self.engine.last = frame.t
                result = self.engine.process(frame.image, frame.t, separate_ball=bool(self.camera))
                if frame.epoch != self.epoch:
                    self.stats.dropped["seek"] += 1
                    continue
                result.update(serial=frame.serial, stamp=frame.stamp, epoch=frame.epoch,
                              pipeline_ms=round((time.perf_counter()-frame.received)*1000,2))
                self.stats.observe(result, time.perf_counter())
                self.stats.dropped["late_tracking"] += replace_latest(self.completed, (frame, result))
        finally:
            self.engine.close()

    def _track(self):
        previous = None
        while not self._detect_done.is_set() or not self.completed.empty():
            try:
                frame, row = self.completed.get(timeout=.1)
            except Empty:
                continue
            if frame.epoch != self.epoch:
                continue
            if previous is None or previous["epoch"] != frame.epoch or previous["pause"] or row["pause"]:
                evidence = BallEvidence()
                path = Ball()
                previous = None
            if self.camera and not row["pause"]:
                # Process real intervening frames in order, never extrapolations as measurements.
                samples = []
                if previous:
                    samples = [f for f in list(self.recent) if f.epoch == frame.epoch
                               and previous["t"] < f.t < frame.t]
                # Bound catch-up for a slow device. The newest detector image always wins.
                samples = samples[-5:] + [frame]
                last_event = None
                observed = []
                for sample in samples:
                    if sample.t >= frame.t and sample is not frame:
                        continue
                    cal = self.camera.at(sample.t, sample.image.shape)
                    if sample is frame:
                        people, neural = row["people"], row.pop("ball_candidates")
                    else:
                        people = advance_people(previous["people"], sample.t-previous["t"], previous["cal"]["H"], cal)
                        neural = []
                        self.stats.tracked += 1
                    cues = evidence.select(sample.image, sample.t, cal, people, neural)
                    ball = path.update(sample.t, cues, cal, people, row["width"])
                    if ball and not ball.get("predicted"):
                        observed.append({"t":sample.t, **ball})
                        if ball.get("shot"):
                            last_event = {"t":sample.t, "H":cal.H.tolist() if cal.valid else None, **ball}
                row.update(ball=ball, observations=observed)
                if last_event:
                    row["event"] = last_event
            elif row.get("ball") and row["ball"].get("shot"):
                row["event"] = {"t":frame.t, **row["ball"]}
            row.pop("ball_candidates", None)
            if frame.epoch != self.epoch:
                continue
            if "event" in row:
                if row["event"]["t"]-self._last_shot > 1.2:
                    self._last_shot = row["event"]["t"]
                    if not any(abs(e["t"]-self._last_shot)<1.2 for e in self.shots):
                        self.shots.append(row["event"])
                else:
                    row.pop("event")
            row["pipeline_ms"] = round(1000*(time.perf_counter()-frame.received),2)
            if self.obsolete(frame,1.5):
                self.stats.dropped["stale_output"] += 1
                continue
            if self.journal:
                self.journal.append(row)
            self.history.append(row)
            self.latest = previous = row

    def close(self):
        self.stopping.set()
        for worker in self.threads:
            worker.join(timeout=12)
        if any(worker.is_alive() for worker in self.threads):
            raise RuntimeError("Le traitement ne s’est pas arrêté à temps.")
        if not self.stats.finished:
            self.stats.finished = time.perf_counter()
        self.recent.clear()
        return self.stats.summary()
