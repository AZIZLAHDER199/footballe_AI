"""NEW function (not in original repo): minimap / radar renderer.

Draws a top-down 105x68 m pitch with one dot per player.
Input positions must already be in metres (x: 0..105, y: 0..68),
e.g. from the original repo's ViewTransformer 'position_transformed'
(after recalibrating it to a full pitch), or from our calibration module.
If only image positions exist, use draw_minimap_image_space() which
labels the output clearly as NOT metres.
"""
import cv2
import numpy as np

PITCH_L, PITCH_W = 105.0, 68.0
TEAM_COLORS = {1: (0, 0, 255), 2: (255, 255, 0), 0: (200, 200, 200)}  # BGR


def _pitch_canvas(width=840, margin=30):
    scale = (width - 2 * margin) / PITCH_L
    height = int(PITCH_W * scale) + 2 * margin
    img = np.full((height, width, 3), (40, 120, 40), dtype=np.uint8)
    def px(x, y):
        return int(margin + x * scale), int(margin + y * scale)
    cv2.rectangle(img, px(0, 0), px(PITCH_L, PITCH_W), (255, 255, 255), 2)
    cv2.line(img, px(PITCH_L / 2, 0), px(PITCH_L / 2, PITCH_W), (255, 255, 255), 2)
    cv2.circle(img, px(PITCH_L / 2, PITCH_W / 2), int(9.15 * scale), (255, 255, 255), 2)
    cv2.rectangle(img, px(0, 13.84), px(16.5, 54.16), (255, 255, 255), 2)
    cv2.rectangle(img, px(88.5, 13.84), px(105, 54.16), (255, 255, 255), 2)
    cv2.rectangle(img, px(0, 24.84), px(5.5, 43.16), (255, 255, 255), 2)
    cv2.rectangle(img, px(99.5, 24.84), px(105, 43.16), (255, 255, 255), 2)
    return img, px


def draw_minimap(players, width=840):
    """players: list of dicts {x_m, y_m, team (1/2), id optional}."""
    img, px = _pitch_canvas(width)
    for p in players:
        x, y = p["x_m"], p["y_m"]
        if x is None or y is None:
            continue
        c = px(float(np.clip(x, 0, PITCH_L)), float(np.clip(y, 0, PITCH_W)))
        cv2.circle(img, c, 9, TEAM_COLORS.get(p.get("team", 0), TEAM_COLORS[0]), -1)
        cv2.circle(img, c, 9, (0, 0, 0), 1)
        if p.get("id") is not None:
            cv2.putText(img, str(p["id"]), (c[0] - 6, c[1] + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    cv2.putText(img, "MINIMAP - positions en metres (105x68)", (30, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    return img


def draw_minimap_image_space(players, frame_w, frame_h, width=840):
    """Fallback when no calibration: dots from image coords, clearly labelled."""
    scaled = [{"x_m": p["x_px"] / frame_w * PITCH_L,
               "y_m": p["y_px"] / frame_h * PITCH_W,
               "team": p.get("team", 0), "id": p.get("id")} for p in players]
    img = draw_minimap(scaled, width)
    cv2.putText(img, "ATTENTION: coordonnees image, PAS des metres", (30, img.shape[0] - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
    return img
