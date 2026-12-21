"""One hour of generated video at 5 fps, with a deterministic test detector."""
import os
from pathlib import Path
import cv2
import numpy as np
from app.pipeline import Pipeline


def main():
    out = Path(os.environ.get("ONZE_SYNTHETIC_STORE", "outputs/hour_synthetic"))
    out.mkdir(exist_ok=True, parents=True)
    source = out / "hour.avi"
    writer = cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*"MJPG"),5,(128,96))
    assert writer.isOpened()
    frame = np.full((96,128,3),(12,120,20),np.uint8)
    for i in range(18000):
        writer.write(frame)
    writer.release()
    p = Pipeline.__new__(Pipeline)
    p.device = "cpu"
    p.model_config = dict(name="synthetic",file=__file__,input_size=96,threshold=0.3)
    p._detect = lambda frame: [{"class":"player", "confidence":0.95, "bbox":[10,12,25,40]}]
    stats = p.run(source,out)
    assert stats["duration_s"] == 3600 and stats["frames"] == 18000
    assert len(list((out / "parts").glob("*.mp4"))) == 60
    assert stats["number_of_tracks"] == 1
    print("PASS synthetic hour",stats["processing_time_s"])


if __name__ == "__main__":
    main()
