"""Perspective-aware filtering and a measured small-ball motion cue."""
from __future__ import annotations

from collections import deque

import cv2
import numpy as np

from app.calibration import project


def field_scale(H, xy):
    """Major axis in pixels of a one-metre ground displacement, at each pixel."""
    metres = project(H, xy)
    inverse = np.linalg.inv(H)
    dx = project(inverse, metres + [1, 0]) - xy
    dy = project(inverse, metres + [0, 1]) - xy
    local = np.nan_to_num(np.stack((dx, dy), axis=1))
    pixels = np.linalg.svd(local, compute_uv=False)[:, 0]
    return metres, pixels


def on_pitch(people, cal):
    """Exclude advertising, split bodies and off-field objects without a head-count cap."""
    if not people or not cal.valid or cal.score < .75:
        return people
    boxes = np.array([obj["bbox"] for obj in people])
    x, y, u, v = boxes.T
    centres = np.column_stack(((x+u)/2, v))
    world, scale = field_scale(cal.H, centres)
    kept = []
    for obj, (a,b,c,d), (xx,yy), factor in zip(people, boxes, world, scale):
        if not -2.7 <= xx <= 107.7 or not -2.5 <= yy <= 70.5:
            continue
        if not 1.08*factor <= d-b <= 3.7*factor or c-a > (d-b)*1.18:
            continue
        for other in kept:
            l, t, r, bottom = other["bbox"]
            overlap = max(0, min(c,r)-max(a,l))*max(0, min(d,bottom)-max(b,t))
            if (overlap > .38*min((c-a)*(d-b), (r-l)*(bottom-t))
                    and abs(a+c-l-r) < .8*max(c-a, r-l)):
                break
        else:
            kept.append(obj)
    return kept


def midpoint(item):
    x, y, u, v = item["bbox"]
    return np.array([(x+u)*.5, (y+v)*.5])


class KeeperEvidence:
    """Distinguish an unusual kit sustained close to goal from a nearby defender.

    Treat this as a role proposal. A colour outlier must never create an xG
    estimate or silently assign the wearer to either of the two outfield teams.
    """
    def __init__(self):
        self.samples = {}

    def update(self, key, t, shirt, centers, world, confidence):
        if centers is None or world is None or shirt is None:
            return False
        x, y = world
        depth = min(x, 105-x)
        distinct = np.linalg.norm(np.asarray(centers) - shirt, axis=1).min()
        window = self.samples.setdefault(key, deque(maxlen=12))
        if window and (t <= window[-1][0] or t-window[-1][0] > .85):
            window.clear()
        window.append((t, bool(depth <= 6.5 and abs(y-34) <= 7.5
                               and distinct > 30 and confidence >= .3)))
        while t-window[0][0] > 2.4:
            window.popleft()
        observations = sum(match for _,match in window)
        return (depth < 11 and abs(y-34) < 11 and distinct > 19
                and t-window[0][0] >= .55 and observations >= 4
                and observations >= .6*len(window))


def pitch_polygon(H, w, h):
    """Clip the screen against pitch edges, including for corners behind the camera."""
    a, b, z = H if H[2] @ [w/2, h*.7, 1] > 0 else -H
    points = [(0., 0.), (w-1., 0.), (w-1., h-1.), (0., h-1.)]
    for x, y, c in (a+z, 106*z-a, b+z, 69*z-b):
        if not points:
            return None
        clipped = []
        u, v = points[-1]
        last = x*u+y*v+c
        for i, j in points:
            d = x*i+y*j+c
            if (d < 0) != (last < 0):
                t = last / (last-d)
                clipped.append((u+(i-u)*t, v+(j-v)*t))
            if d >= 0:
                clipped.append((i,j))
            u, v, last = i, j, d
        points = clipped
    return np.rint(points).astype(np.int32) if len(points) >= 3 else None


def bright_blobs(frame, cal, people, focus=None):
    """Compact, bright and locally isolated structures on grass, in plausible scale."""
    h, w = frame.shape[:2]
    polygon = pitch_polygon(cal.H, w, h)
    if polygon is None:
        return []
    left, top, width, height = cv2.boundingRect(polygon)
    right, bottom = left+width, top+height
    if focus is not None:
        x, y, radius = focus
        left, right = max(left,x-radius), min(right,x+radius)
        top, bottom = max(top,y-radius), min(bottom,y+radius)
    if right <= left or bottom <= top:
        return []
    mask = cv2.inRange(frame[top:bottom,left:right], (76, 162, 145), (255, 255, 255))
    area = np.zeros_like(mask)
    cv2.fillConvexPoly(area, polygon - np.int32([left, top]), 255)
    cv2.bitwise_and(mask, area, dst=mask)
    # Only suppress the torso. A projected box can lag a kicking leg by several
    # pixels. Masking the whole box erases the ball at the point of contact.
    for p in people:
        x, y, u, v = p["bbox"]
        edge = .12 * (u-x)
        cv2.rectangle(mask, (int(x+edge)-left, int(y)-top),
                      (int(u-edge)-left, int(y+.58*(v-y))-top), 0, -1)
    limit = max(14, round(.022*w))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE, offset=(left,top))
    proposals = []
    for contour in contours:
        x, y, a, b = cv2.boundingRect(contour)
        if not 2 <= min(a,b) or max(a,b) > limit or not .42 <= a/b <= 1.97:
            continue
        if cv2.contourArea(contour) < .24*a*b:
            continue
        proposals.append((x, y, x+a, y+b))
    if not proposals or len(proposals) > 700:
        return []
    boxes = np.asarray(proposals)
    points = (boxes[:, :2] + boxes[:, 2:] - 1) * .5
    world, pixels = field_scale(cal.H, points)
    valid = ((world[:, 0] >= -.35) & (world[:, 0] <= 105.35)
             & (world[:, 1] >= 0) & (world[:, 1] <= 68))
    sizes = np.sqrt(np.prod(boxes[:, 2:] - boxes[:, :2], axis=1))
    valid &= (sizes > np.maximum(2.1, pixels*.105)) & (sizes < pixels*.42 + 1.5)
    rows = np.flatnonzero(valid)
    if not len(rows):
        return []
    # Reject thin lines, isolated compression artifacts and white grass glare.
    angles = np.arange(16) * np.pi/8
    unit = np.column_stack((np.cos(angles), np.sin(angles)))
    circle = points[rows, None] + (sizes[rows]*.92+1)[:, None, None]*unit
    ring = np.rint(circle).astype(int)
    ring = frame[ring[:, :, 1].clip(0,h-1), ring[:, :, 0].clip(0,w-1)].astype(float)
    green = ((ring[:, :, 1] > ring[:, :, 0]+8) &
             (ring[:, :, 1] > ring[:, :, 2]+14)).mean(1)
    candidates = []
    for k, i in enumerate(rows):
        if green[k] < .5:
            continue
        x, y, r, b = boxes[i].tolist()
        crop = frame[y:b,x:r]
        active = mask[y-top:b-top, x-left:r-left] > 0
        centre = crop[active].mean(0)
        contrast = float(centre.mean() - np.mean(ring[k]))
        if contrast < 42 or centre[2] < centre[0]-10:
            continue
        # This is a ranking feature, never a class probability.
        shape = min(b-y, r-x) / max(b-y, r-x)
        compactness = float(active.mean())
        quality = (min(contrast/110, 1.) + green[k] + shape + compactness) / 4.
        if quality >= .65:
            candidates.append(dict(bbox=[x,y,r,b], quality=round(float(quality), 3),
                                   pos=points[i], world=world[i], contrast=round(contrast, 2)))
    return candidates


class BallEvidence:
    """Use consistent motion to recover a small ball between sparse YOLO hits.

    All associations are causal. A projected continuation is not an observation.
    No trajectory can be made from a prediction, static spare ball or lone blob.
    """
    def __init__(self):
        self.last = deque(maxlen=3)
        self.pending = []
        self.previous = None
        self.H = None
        self.time = None

    def select(self, frame, t, cal, people, detections):
        if not cal.valid or cal.score < .75:
            self.__init__()
            return detections
        if self.time is not None and (t <= self.time or t-self.time > .45):
            self.__init__()
        previous = self.last[-1] if self.last and 0 < t-self.last[-1][0] <= .36 else None
        focus = None
        if previous and (t-previous[0]) < .21:
            point = project(np.linalg.inv(cal.H), [previous[1]])[0]
            if np.isfinite(point).all():
                radius = round(frame.shape[1] * (.06 + (t-previous[0]) * .8))
                focus = (*np.rint(point).astype(int).tolist(), radius)
        candidates = bright_blobs(frame, cal, people, focus)
        for obj in detections:
            pos = midpoint(obj)
            if not (0 <= pos[0] < frame.shape[1]-.5 and 0 <= pos[1] < frame.shape[0]-.5):
                continue
            world = cal.point(pos)
            if world is None:
                continue
            near = min(candidates, key=lambda c:np.linalg.norm(c["pos"] - pos), default=None)
            if near is not None and np.linalg.norm(near["pos"] - pos) <= max(4,(obj["bbox"][2]-obj["bbox"][0])*.6):
                near["detector"] = obj
            else:
                candidates.append(dict(pos=pos, world=np.asarray(world), bbox=obj["bbox"],
                                       quality=0., detector=obj))
        viable = []
        pending = []
        back = np.linalg.inv(self.H) if self.H is not None else None
        for obj in candidates:
            xy, world = obj["pos"], obj["world"]
            neural = obj.get("detector", {}).get("confidence", 0.)
            moving = False
            if back is not None:
                old = project(back, [world])[0]
                if np.isfinite(old).all():
                    x, y = np.rint(old).astype(int)
                    if 2 <= x < frame.shape[1]-2 and 2 <= y < frame.shape[0]-2:
                        now = frame[round(xy[1]), round(xy[0])].mean()
                        old_gray = self.previous[y-1:y+2, x-1:x+2].mean(axis=2)
                        moving = float(now) - float(old_gray.max()) >= 26
            support = 0
            if moving and obj["quality"]:
                for last_t, last_world, streak in self.pending:
                    dist = np.linalg.norm(world - last_world)
                    if .08 <= dist <= 32*(t-last_t)+.55:
                        support = max(support, streak)
                pending.append((t, world, support+1))
            rank = neural + .46*obj["quality"] + .17*moving
            continuation = False
            if previous:
                elapsed = t - previous[0]
                dist = np.linalg.norm(world - previous[1])
                if dist > 43*elapsed + .6:
                    continue
                continuation = dist < 32*elapsed + .3
                velocity = np.zeros(2)
                if len(self.last) > 1:
                    before = self.last[-2]
                    interval = previous[0]-before[0]
                    if 0 < interval < .32:
                        velocity = (previous[1] - before[1])/interval
                offset = np.linalg.norm(world - previous[1] - velocity*elapsed)
                rank += .48*max(0, 1-offset/(2 + elapsed*20))
            if neural < .16 and not (moving and obj["quality"] >= .72 and (support or continuation)):
                continue
            if neural < .35 and not moving and not continuation:
                continue
            viable.append((rank, obj, moving, support))
        self.previous, self.H, self.time, self.pending = frame, cal.H.copy(), t, pending
        if not viable:
            return []
        viable.sort(key=lambda pair: -pair[0])
        rank, best, moving, support = viable[0]
        if len(viable) > 1 and rank - viable[1][0] < .065:
            return []
        self.last.append((t, best["world"]))
        box = best.get("detector")
        if box:
            return [{**box, "source": "YOLO"}]
        # Keep the image evidence distinct from a confidence returned by YOLO.
        return [{"class": "ball", "bbox": best["bbox"], "source": "mouvement",
                 "confidence": 0., "motion_quality": best["quality"],
                 "corroborated": bool(moving and (support >= 1 or (previous and t-previous[0] <= .18))
                                        and best["quality"] >= .73)}]
