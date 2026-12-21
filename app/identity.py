"""Associate ByteTrack observations using camera motion, body size and shirt colour."""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from app.motion import estimate_motion, pan_seed


@dataclass
class State:
    xy: np.ndarray
    velocity: np.ndarray
    height: float
    shirt: np.ndarray
    last: int
    raw: int | None


class IdentityTracker:
    config = dict(memory_samples=60, confirmation_hits=3, confirmation_window=5, containment=0.74, max_cost=1.55,
                  appearance_weight=0.55, size_weight=0.85, byte_bonus=0.27,
                  velocity_weight=0.55, camera="pan votes + LK + RANSAC similarity")

    def __init__(self):
        self.states = {}
        self.next_id = 1
        self.frame = 0
        self.previous = None
        self.confirmed = set()
        self.byte_ids = set()
        self.history = {}
        self.duplicates = 0
        self._blackout = False

    def unique_people(self, objects):
        """Discard overlapping duplicate hypotheses for a single body across classes."""
        kept = []
        for item in sorted(objects, key=lambda o: -o["confidence"]):
            if item["class"] == "ball":
                kept.append(item)
                continue
            x, y, u, v = item["bbox"]
            area = (u-x)*(v-y)
            for other in kept:
                if other["class"] == "ball":
                    continue
                a, b, c, d = other["bbox"]
                overlap = max(0, min(u,c)-max(x,a))*max(0, min(v,d)-max(y,b))
                if overlap > self.config["containment"] * min(area, (c-a)*(d-b)):
                    self.duplicates += 1
                    break
            else:
                kept.append(item)
        return kept

    def on_field(self, frame, objects):
        """Suppress tiny split detections and spectators on wide TV shots.

        The size estimate varies with vertical position. Disable the filter
        without enough bodies or a green pitch under the camera.
        """
        people=[o for o in objects if o["class"]!="ball"]
        if len(people)<9:return objects
        height,width=frame.shape[:2]
        boxes=np.asarray([o["bbox"] for o in people])
        sizes=boxes[:,3]-boxes[:,1]
        depth=.52+boxes[:,3]/height
        typical=np.quantile(sizes/depth,.78)
        if typical<.025*height or typical>.21*height:return objects
        scale=min(1.,480/width)
        small=cv2.resize(frame,None,fx=scale,fy=scale)
        hsv=cv2.cvtColor(small,cv2.COLOR_BGR2HSV)
        green=cv2.inRange(hsv,(29,33,26),(96,255,255))
        if cv2.countNonZero(green)<.34*green.size:return objects
        kept=[]
        for obj in objects:
            if obj["class"]=="ball":
                kept.append(obj)
                continue
            x,y,u,v=obj["bbox"]
            expected=typical*(.52+v/height)
            if v-y < .64*expected and y>1 and v<height-2:
                continue
            a,b=round((x+u)*.5*scale),round(v*scale)
            r=max(4,round(.45*expected*scale))
            area=green[max(0,b-r//2):b+r,max(0,a-r):a+r]
            if area.size and cv2.countNonZero(area)<.16*area.size:
                continue
            kept.append(obj)
        return kept

    def cut(self):
        """Keep historical IDs for export without associating across edits."""
        self.previous=None
        self.states.clear()
        self._blackout = False

    def pause(self, frame):
        """Bridge a single blank capture only if the same scene returns."""
        if (not self._blackout and self.previous is not None
                and np.max(frame[::8, ::8]) < 12):
            self._blackout = True
        else:
            self.cut()

    def _move_camera(self, frame, objects):
        scale = min(1., 720 / frame.shape[1])
        gray = cv2.cvtColor(cv2.resize(frame, None, fx=scale, fy=scale), cv2.COLOR_BGR2GRAY)
        if self._blackout:
            self._blackout = False
            if (self.previous.shape != gray.shape or
                    cv2.mean(cv2.absdiff(self.previous, gray))[0] > 12):
                self.cut()
        previous, self.previous = self.previous, gray
        if previous is None:
            return
        active = [s for s in self.states.values() if s.last == self.frame-1]
        seed = pan_seed(active, objects, frame.shape[1])
        affine = estimate_motion(previous, gray, scale, seed)
        if affine is None:
            return
        for s in self.states.values():
            s.xy = affine[:, :2] @ s.xy + affine[:, 2]
            s.velocity = affine[:, :2] @ s.velocity
            s.height *= affine[0, 0]

    def _warp(self, transform):
        """Apply an independently known change of camera without re-estimating a pan."""
        if not self.states:
            return
        from app.calibration import project
        points = np.asarray([s.xy for s in self.states.values()])
        delta = np.asarray([s.velocity for s in self.states.values()])
        projected = project(transform, points)
        velocities = project(transform, points + delta) - projected
        vertical = project(transform, points + [0., 1.]) - projected
        scales = np.linalg.norm(vertical, axis=1)
        for (key, state), xy, vel, scale in zip(list(self.states.items()), projected, velocities, scales):
            if not (.6 <= scale <= 1.6 and np.isfinite(xy).all()):
                del self.states[key]
                continue
            state.xy = xy
            state.velocity = vel
            state.height *= scale

    def update(self, frame, objects, transform=None):
        self.frame += 1
        cfg = self.config
        self.states = {k: v for k, v in self.states.items()
                       if self.frame - v.last <= cfg["memory_samples"]}
        if transform is None:
            self._move_camera(frame, objects)
        else:
            self.previous = None
            self._warp(transform)
        if not objects:
            return
        boxes = np.array([o["bbox"] for o in objects])
        coords = (boxes[:, :2] + boxes[:, 2:]) / 2
        heights = np.maximum(1., boxes[:, 3] - boxes[:, 1])
        colors = np.array([o["shirt"] for o in objects])
        raw = np.array([o.pop("byte_id", -1) for o in objects])
        self.byte_ids.update(int(i) for i in raw if i >= 0)
        keys = list(self.states)
        matches = {}
        if keys:
            costs = []
            for state in self.states.values():
                gap = self.frame - state.last
                predicted = state.xy + state.velocity * min(gap, 4)
                distance = np.linalg.norm(coords - predicted, axis=1) / state.height
                deviation = abs(np.log(heights / state.height))
                shirt = np.linalg.norm(colors - state.shirt, axis=1) / 90.
                motion = distance / (0.7 + 0.32 * min(gap, 10))
                cost = (motion + cfg["size_weight"] * deviation + cfg["appearance_weight"] * shirt
                        + min(0.45, (gap - 1) * 0.04)
                        - cfg["byte_bonus"] * ((raw >= 0) & (raw == state.raw)))
                cost[(deviation > 0.8) | (cost > cfg["max_cost"])] = 1e4
                costs.append(cost)
            # Births are allowed in a crowded frame. A mandatory one-to-one
            # match for a new entrant can dislodge a good existing identity.
            births = np.full((len(objects),len(objects)),cfg["max_cost"])
            rows, cols = linear_sum_assignment(np.vstack((costs,births)))
            matches = {j: keys[i] for i, j in zip(rows, cols) if i<len(keys)}
        for j, item in enumerate(objects):
            if j in matches:
                key = matches[j]
                state = self.states[key]
                measured = (coords[j] - state.xy) / (self.frame - state.last)
                alpha = cfg["velocity_weight"]
                state.velocity = alpha * measured + (1-alpha) * state.velocity
                state.xy = coords[j]
                state.height = 0.65 * state.height + 0.35 * heights[j]
                state.shirt = 0.8 * state.shirt + 0.2 * colors[j]
                state.last, state.raw = self.frame, raw[j]

            else:
                key = self.next_id
                self.next_id += 1
                state = State(coords[j], np.zeros(2), heights[j], colors[j], self.frame, raw[j])
                self.states[key] = state
            item["track_id"] = key
            if key in self.confirmed:
                continue
            hits = self.history.setdefault(key, [])
            hits.append(self.frame)
            if len(hits) > cfg["confirmation_hits"]:
                hits.pop(0)
            if len(hits) == cfg["confirmation_hits"] and hits[-1]-hits[0] < cfg["confirmation_window"]:
                self.confirmed.add(key)
