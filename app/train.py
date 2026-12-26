"""Resume a trusted local Ultralytics run from its last completed epoch."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO


def publish(source, destination):
    temp = destination.with_suffix(".tmp")
    shutil.copyfile(source, temp)
    temp.replace(destination)


def train(data, directory, epochs=50, model="yolo11n.pt", size=640, batch=8,
          after_save=None):
    data = Path(data).resolve()
    run = Path(directory).resolve()
    run.mkdir(parents=True, exist_ok=True)
    spec = dict(data=str(data), yaml_hash=hashlib.sha256(data.read_bytes()).hexdigest(),
                model=str(model), size=size, epochs=epochs, batch=batch)
    manifest = run / "training.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != spec:
            raise ValueError("Different dataset or settings. Choose another run directory.")
    else:
        if any(run.iterdir()):
            raise ValueError("Choose a new run directory to protect existing files.")
        tmp = run / "training.tmp"
        tmp.write_text(json.dumps(spec, indent=2))
        tmp.replace(manifest)
    recovery = run / "resume.pt"
    best = run / "weights" / "best.pt"
    complete = run / "complete.json"
    if complete.exists():
        if not best.is_file():
            raise FileNotFoundError(best)
        return best

    def checkpoint(trainer):
        publish(trainer.last, recovery)
        if after_save:
            after_save(trainer.epoch + 1)

    net = YOLO(str(recovery) if recovery.exists() else str(model))
    if recovery.exists() and net.ckpt["epoch"] + 1 >= epochs:
        if not best.exists():
            raise FileNotFoundError(best)
    else:
        net.add_callback("on_model_save", checkpoint)
        net.train(data=str(data), device=0 if torch.cuda.is_available() else "cpu",
                  project=str(run.parent), name=run.name, exist_ok=True, save=True,
                  epochs=epochs, imgsz=size, batch=batch, workers=0, plots=False,
                  resume=recovery.exists(), amp=False, close_mosaic=0)
    if not best.exists():
        raise FileNotFoundError(best)
    tmp = run / "complete.tmp"
    tmp.write_text(json.dumps({"weights": str(best)}))
    tmp.replace(complete)
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data")
    parser.add_argument("--run", default="runs/football")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    print(train(args.data, args.run, args.epochs, args.model, args.size, args.batch))


if __name__ == "__main__":
    main()
