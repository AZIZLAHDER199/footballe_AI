"""Test the NEW modules only (does not import/run the original repo code).

1) Synthetic 11v11 positions -> minimap PNG + team shape stats (unit test).
2) Shot/replay filter on a local broadcast clip with known replays
   (Morocco-Algeria futsal TV clip, blue court) + YOLOv8s ONNX person
   detection from the existing futsal project. This tests the filter
   mechanism; on 11v11 grass the default green range is used instead.
"""
import json, os, sys


import numpy as np
import cv2

def main():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from shot_filter import shot_timeline
    from minimap import draw_minimap
    from team_shape import shape_by_team

    OUT = os.environ.get("ONZE_TEST_OUTPUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs"))
    os.makedirs(OUT, exist_ok=True)
    results = {}

    # --- 1) synthetic 11v11 ---
    rng = np.random.default_rng(7)
    players = []
    # team 1: 4-4-2-ish block around x=35 ; team 2 mirrored around x=70
    base1 = [(5,34),(20,12),(20,28),(20,42),(20,56),(38,15),(38,30),(38,40),(38,55),(52,28),(52,40)]
    for i,(x,y) in enumerate(base1, 1):
        players.append({"x_m": x+rng.normal(0,1), "y_m": y+rng.normal(0,1), "team": 1, "id": i})
    for i,(x,y) in enumerate(base1, 1):
        players.append({"x_m": 105-x+rng.normal(0,1), "y_m": y+rng.normal(0,1), "team": 2, "id": i})
    img = draw_minimap(players)
    cv2.imwrite(os.path.join(OUT, "minimap_synthetic_11v11.png"), img)
    results["synthetic_shape"] = shape_by_team(players)
    print("synthetic shape:", json.dumps(results["synthetic_shape"], indent=1))

    # --- 2) shot filter with ONNX person detector ---
    # Optional: set TEST_MODEL_ONNX and TEST_CLIP to run this part.
    # Without them it is skipped, the synthetic test above still passes.
    MODEL = os.environ.get("TEST_MODEL_ONNX", "")
    CLIP = os.environ.get("TEST_CLIP", "")
    if not (MODEL and os.path.exists(MODEL) and CLIP and os.path.exists(CLIP)):
        results["shot_filter"] = {"skipped": "set TEST_MODEL_ONNX and TEST_CLIP to run"}
        print("shot filter test skipped: set TEST_MODEL_ONNX and TEST_CLIP")
        with open(os.path.join(OUT, "test_results.json"), "w") as f:
            json.dump(results, f, indent=1, default=str)
        print("wrote test_results.json + minimap_synthetic_11v11.png in", OUT)
        sys.exit(0)
    import onnxruntime as ort
    sess = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0].name
    print("onnx input:", sess.get_inputs()[0].shape)

    def detect_persons(frame):
        h, w = frame.shape[:2]
        blob = cv2.resize(frame, (960, 544))
        blob = cv2.cvtColor(blob, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = blob.transpose(2, 0, 1)[None]
        out = sess.run(None, {inp: blob})[0][0]  # [84, N]
        conf = out[4]  # person class
        keep = conf > 0.35
        if not keep.any():
            return []
        cx, cy, bw, bh = out[0][keep], out[1][keep], out[2][keep], out[3][keep]
        boxes = np.stack([cx-bw/2, cy-bh/2, bw, bh], axis=1)
        idx = cv2.dnn.NMSBoxes(boxes.tolist(), conf[keep].tolist(), 0.35, 0.45)
        sx, sy = w/960.0, h/544.0
        res = []
        for i in np.array(idx).flatten():
            x, y, bw2, bh2 = boxes[i]
            res.append([x*sx, y*sy, (x+bw2)*sx, (y+bh2)*sy])
        return res

    clip = CLIP
    # blue futsal court instead of green grass
    samples, segments = shot_timeline(
        clip, sample_fps=2.0, detector=detect_persons,
        hsv_lower=(90, 60, 40), hsv_upper=(115, 255, 255),
        min_pitch_fraction=0.30)
    results["shot_filter"] = {
        "clip": os.path.basename(CLIP),
        "samples": len(samples),
        "main_samples": sum(s["label"] == "main" for s in samples),
        "segments": segments,
    }
    print(json.dumps(results["shot_filter"], indent=1))
    with open(os.path.join(OUT, "test_results.json"), "w") as f:
        json.dump(results, f, indent=1, default=str)
    print("wrote test_results.json + minimap_synthetic_11v11.png in", OUT)


if __name__ == "__main__":
    main()
