"""Convert panoramic recordings to a rectilinear sideline view using field marks.

No ball, team, player, or event annotations are used. The saved parameters describe
only the camera. Pixel-to-pitch transforms can be reconstructed from them live.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass

import cv2
import numpy as np

from app.calibration import Calibration, project


@dataclass(frozen=True)
class Rig:
    # Approximate optical centre in pitch coordinates. The lens fit below
    # corrects the assembled panorama against the actual field markings.
    x: float = 52.5
    y: float = 82.0
    height: float = 10.5
    width: int = 1280
    rows: int = 720
    focal: float = 1250.0
    tilt: float = .245

    def projection(self, yaw):
        """Ground to virtual pinhole camera, metres to output pixels."""
        c, s = math.cos(yaw), math.sin(yaw)
        ct, st = math.cos(self.tilt), math.sin(self.tilt)
        local = np.array([[c, s, -self.x*c - self.y*s],
                          [s, -c, -self.x*s + self.y*c],
                          [0., 0., self.height]])
        rotation = np.array([[1., 0., 0.], [0., -st, ct], [0., ct, st]])
        intrinsic = np.array([[self.focal, 0., self.width/2],
                              [0., self.focal, self.rows/2], [0., 0., 1.]])
        return intrinsic @ rotation @ local

    def angular_coordinates(self, world):
        x, y = (world - [self.x, self.y]).T
        return np.arctan2(x, -y), np.arctan2(self.height, np.hypot(x, y))


def basis(theta, phi):
    # The stitch has a strong vertical curvature near each goal. Fit a smooth
    # angular polynomial, keeping the elevation terms low-order for the sky.
    v = (phi - .2) * 4
    return np.stack([theta**k for k in range(6)] +
                    [theta**k * v for k in range(5)] +
                    [theta**k * v*v for k in range(3)], axis=-1)


def read_marks(path):
    marks = json.loads(path.read_text(encoding="utf8"))
    world = []
    pixels = []
    for label, pixel in marks.items():
        pair = re.fullmatch(r"\(([0-9.]+),\s*([0-9.]+)\)", label)
        if not pair:
            raise ValueError(f"Repère incorrect {label}")
        world.append([float(v) for v in pair.groups()])
        pixels.append(pixel)
    if len(world) < 24:
        raise ValueError("Repères panoramiques insuffisants")
    return np.asarray(world), np.asarray(pixels)


class Lens:
    def __init__(self, rig, marks):
        self.rig = rig
        world, pixels = marks
        design = basis(*rig.angular_coordinates(world))
        self.params = np.linalg.lstsq(design, pixels, rcond=None)[0]
        # Leave one out residuals from the linear smoother. Express pixel
        # residuals in metres via the local inverse Jacobian at each mark.
        leverage = (design * np.linalg.pinv(design).T).sum(1)
        residual = (design @ self.params - pixels) / np.maximum(.0001, 1 - leverage[:, None])
        jac = []
        for delta in ([.02, 0], [0, .02]):
            shifted = basis(*rig.angular_coordinates(world + delta))
            jac.append((shifted - design) @ self.params / .02)
        errors = np.linalg.norm(np.einsum("nij,nj->ni", np.linalg.inv(np.stack(jac, axis=2)), residual), axis=1)
        self.quality = dict(landmarks=len(world), median_m=round(float(np.median(errors)), 3),
                            p80_m=round(float(np.percentile(errors, 80)), 3),
                            max_m=round(float(errors.max()), 3))
        # Pixel-centred coarse grid for fast warp updates, also for a moving view.
        u, v = np.meshgrid((np.arange(160)+.5) * rig.width/160 - .5,
                           (np.arange(90)+.5) * rig.rows/90 - .5)
        x = (u - rig.width/2) / rig.focal
        y = (v - rig.rows/2) / rig.focal
        depth = np.cos(rig.tilt) - y*np.sin(rig.tilt)
        down = np.sin(rig.tilt) + y*np.cos(rig.tilt)
        self.theta = np.arctan2(x, depth)
        self.phi = np.arctan2(down, np.hypot(depth, x))

    def render(self, frame, yaw):
        compact = basis(self.theta + yaw, self.phi) @ self.params
        size = (self.rig.width, self.rig.rows)
        mapping = cv2.resize(compact.astype(np.float32), size, interpolation=cv2.INTER_LINEAR)
        return cv2.remap(frame, mapping, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    def metadata(self, yaw):
        return {"rig": asdict(self.rig), "yaw": yaw, "quality": self.quality}


class CameraTrack:
    """The virtual lens orientation is the only per-frame metadata used at runtime."""
    def __init__(self, data, fps):
        self.rig = Rig(**data["rig"])
        self.angles = data["yaw"]
        self.fps = fps
        self.quality = data["quality"]
        if not self.angles or not np.isfinite(self.angles).all() or np.max(np.abs(self.angles)) > 1.5:
            raise ValueError("Piste caméra invalide")

    def at(self, time_s, shape):
        h, w = shape[:2]
        q = self.quality
        if (time_s < 0 or round(time_s*self.fps) >= len(self.angles)
                or abs(w / h - self.rig.width / self.rig.rows) > .003
                or q["landmarks"] < 24 or q["median_m"] > 1 or q["p80_m"] > 2):
            return Calibration(reason="Géométrie du panorama non validée")
        yaw = self.angles[round(time_s*self.fps)]
        scale = np.diag([self.rig.width/w, self.rig.rows/h, 1])
        transform = np.linalg.inv(self.rig.projection(yaw)) @ scale
        score = max(0., .97 - .12*q["median_m"] - .04*q["p80_m"])
        return Calibration(transform, score, "Panorama rectifié", q["landmarks"], q["median_m"], "")
