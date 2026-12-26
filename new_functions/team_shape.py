"""NEW function (not in original repo): team shape statistics.

From player positions in metres (x: 0..105 length, y: 0..68 width):
  - block height  : length covered by the team (max x - min x), metres
  - block width   : width covered (max y - min y), metres
  - compactness   : mean distance of players to their team centroid, metres
                    (smaller = more compact)
  - centroid      : average team position (how high the block plays)
  - occupied area : convex hull area, m^2 (needs >=3 players)
Only valid when positions are real metres from a calibrated camera.
"""
import numpy as np


def _hull_area(pts):
    pts = sorted(set(map(tuple, pts)))
    if len(pts) < 3:
        return None
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    area = 0.0
    for i in range(len(hull)):
        x1, y1 = hull[i]
        x2, y2 = hull[(i + 1) % len(hull)]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2.0


def team_shape(positions_m):
    """positions_m: iterable of (x_m, y_m). Returns dict or None if <2."""
    pts = np.array([(x, y) for x, y in positions_m if x is not None and y is not None],
                   dtype=float)
    if len(pts) < 2:
        return None
    centroid = pts.mean(axis=0)
    return {
        "players": int(len(pts)),
        "block_height_m": round(float(pts[:, 0].max() - pts[:, 0].min()), 2),
        "block_width_m": round(float(pts[:, 1].max() - pts[:, 1].min()), 2),
        "compactness_m": round(float(np.linalg.norm(pts - centroid, axis=1).mean()), 2),
        "centroid_x_m": round(float(centroid[0]), 2),
        "centroid_y_m": round(float(centroid[1]), 2),
        "occupied_area_m2": None if _hull_area(pts) is None else round(_hull_area(pts), 1),
    }


def shape_by_team(players):
    """players: [{x_m, y_m, team}] -> {team: shape_dict}"""
    out = {}
    for team in sorted({p.get("team", 0) for p in players}):
        out[team] = team_shape([(p["x_m"], p["y_m"]) for p in players
                                if p.get("team", 0) == team])
    return out
