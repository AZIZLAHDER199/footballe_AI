"""NEW function (not in original repo): shot / replay filter.

Classifies each sampled frame of a broadcast football video as:
  - "main"    : wide main camera shot (analyse this)
  - "replay_or_closeup" : replay, close-up, coach/crowd, graphic (skip stats)

Heuristics, no trained model needed:
  - pitch-colour fraction: share of green (grass) pixels. Main wide shot
    is mostly grass; close-ups/graphics are not.
  - player count + median player height (from detector boxes, optional):
    main shot has many small players; close-up has few big people.
  - VAR/replay banner: a wide, saturated mint-green graphic rectangle in
    the lower-left of the frame (e.g. Arryadia "VAR | GOAL REVIEW").
    A VAR replay can be a wide shot full of grass, so pitch fraction
    alone calls it "main"; the banner is the tell. Measured on the
    CODM-Raja Botola clip: banner mint is HSV hue ~76-79, saturation
    >140, value >190, while the grass is hue ~40-44, value ~120.

Works for 11v11 grass pitches by default; pitch hue range is configurable
(e.g. blue futsal court) so the same code can be reused.
"""
import cv2
import numpy as np


def pitch_fraction(frame_bgr, hsv_lower=(35, 40, 40), hsv_upper=(90, 255, 255)):
    """Fraction of pixels matching the pitch colour (default: grass green)."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(hsv_lower), np.array(hsv_upper))
    return float(np.count_nonzero(mask)) / mask.size


def detect_var_banner(frame_bgr):
    """Detect the broadcast's large green goal/VAR banner, not the small clock."""
    height, width = frame_bgr.shape[:2]
    top_left = frame_bgr[:int(height * 0.25), :int(width * 0.55)]
    hsv = cv2.cvtColor(top_left, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(
        hsv,
        np.array((40, 70, 60), dtype=np.uint8),
        np.array((100, 255, 255), dtype=np.uint8),
    )
    count, _, stats, _ = cv2.connectedComponentsWithStats(green, connectivity=8)
    for component in stats[1:count]:
        x, y, box_width, box_height, area = component
        if (
            box_width >= width * 0.12
            and height * 0.02 <= box_height <= height * 0.09
            and area >= width * height * 0.006
            and width * 0.03 <= x < width * 0.5
            and height * 0.09 <= y < height * 0.18
        ):
            return True
    return False


def var_banner(frame_bgr, lower=(68, 120, 170), upper=(88, 255, 255)):
    """Detect a VAR/replay banner: wide saturated mint rectangle, lower-left.

    Returns dict: detected (bool), banner_width_frac, banner_fill.
    The shape test (wide + short + mostly filled) is what separates a
    graphic banner from a green jersey or an advertising board.
    """
    h, w = frame_bgr.shape[:2]
    y0, x1 = int(0.70 * h), int(0.50 * w)
    roi = frame_bgr[y0:h, 0:x1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
    # Close the holes left by the dark text on the banner.
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5)))
    best = {"detected": False, "banner_width_frac": 0.0, "banner_fill": 0.0}
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        bx, by, bw, bh = cv2.boundingRect(c)
        if bw < 0.08 * w or bh < 0.015 * h or bh > 0.08 * h:
            continue
        if bw / max(bh, 1) < 3.0:
            continue
        fill = cv2.countNonZero(mask[by:by + bh, bx:bx + bw]) / float(bw * bh)
        if fill < 0.5:
            continue
        if bw / w > best["banner_width_frac"]:
            best = {"detected": True,
                    "banner_width_frac": round(bw / w, 3),
                    "banner_fill": round(float(fill), 3)}
    return best


def classify_frame(frame_bgr, player_boxes=None, hsv_lower=(35, 40, 40),
                   hsv_upper=(90, 255, 255), min_pitch_fraction=0.35,
                   max_median_height_frac=0.45, check_var_banner=True, banner_options=None):
    """Return dict with label + the evidence used."""
    h = frame_bgr.shape[0]
    pf = pitch_fraction(frame_bgr, hsv_lower, hsv_upper)
    n = len(player_boxes) if player_boxes else 0
    med_h = None
    if player_boxes:
        med_h = float(np.median([b[3] - b[1] for b in player_boxes])) / h
    banner = var_banner(frame_bgr, **(banner_options or {})) if check_var_banner else {"detected": False}
    is_main = pf >= min_pitch_fraction
    reason = "main" if is_main else "low_pitch_fraction"
    if med_h is not None and med_h > max_median_height_frac:
        is_main = False  # people huge in frame -> close-up/replay zoom
        reason = "closeup_people"
    top_banner = check_var_banner and detect_var_banner(frame_bgr)
    if banner["detected"] or top_banner:
        is_main = False  # VAR/replay graphic, even on a wide grass shot
        reason = "var_banner"
    return {
        "label": "main" if is_main else "replay_or_closeup",
        "reason": reason,
        "pitch_fraction": round(pf, 3),
        "players_detected": n,
        "median_player_height_frac": None if med_h is None else round(med_h, 3),
        "var_banner": banner["detected"] or top_banner,
        "var_banner_detected": banner["detected"] or top_banner,
        "top_banner": top_banner,
    }


def shot_timeline(video_path, sample_fps=2.0, detector=None, **kwargs):
    """Sample the video, classify each sample, merge into segments.

    detector: optional callable(frame_bgr) -> list of [x1,y1,x2,y2] boxes.
    Returns (samples, segments). Segments: [{start_s, end_s, label}].
    """
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(fps / sample_fps)))
    samples, idx = [], 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % step == 0:
            boxes = detector(frame) if detector else None
            r = classify_frame(frame, boxes, **kwargs)
            r["time_s"] = round(idx / fps, 2)
            samples.append(r)
        idx += 1
    cap.release()

    segments = []
    for s in samples:
        if segments and segments[-1]["label"] == s["label"]:
            segments[-1]["end_s"] = s["time_s"]
        else:
            segments.append({"start_s": s["time_s"], "end_s": s["time_s"],
                             "label": s["label"]})
    return samples, segments
