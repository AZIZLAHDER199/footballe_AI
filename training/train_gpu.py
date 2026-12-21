"""Single-GPU transfer learning, resumable on Drive. Use from the project root."""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import zipfile

import torch
from ultralytics import YOLO
from ultralytics.utils import LOGGER


def sync_file(source, dst):
    tmp = dst.with_suffix(dst.suffix+".tmp")
    shutil.copyfile(source,tmp)
    tmp.replace(dst)


def fine_tune(data, persistent, fingerprint, run_name="football11n-v1", size=960, batch=10,
              epochs=65, weights="yolo11n.pt", options=None):
    """Persist recoverable, optimizer-bearing state before final optimizer stripping."""
    assert torch.cuda.is_available()
    persistent = Path(persistent) / run_name
    persistent.mkdir(parents=True,exist_ok=True)
    local = (Path("runs") / run_name).resolve()
    local.mkdir(parents=True, exist_ok=True)
    spec = dict(dataset=fingerprint, input_size=size, batch=batch, epochs=epochs,
                weights=weights, settings=options or {}, gpu=torch.cuda.get_device_name(0))
    spec_file = persistent / "experiment.json"
    if spec_file.exists():
        old = json.loads(spec_file.read_text())
        if any(old[k]!=v for k,v in spec.items() if k!="gpu"):
            raise ValueError("Mismatched checkpoint parameters. Use another run name.")
    spec_file.write_text(json.dumps(spec,indent=2))
    resume = persistent / "resume.pt"
    best = persistent / "best.pt"
    done = persistent / "complete.json"
    progress = persistent / "progress.json"
    if done.exists() and best.exists():
        return best
    def saved(trainer):
        epoch = trainer.epoch + 1
        if trainer.best.exists() and (not best.exists() or trainer.best_fitness==trainer.fitness):
            sync_file(trainer.best,best)
        sync_file(trainer.csv, persistent / "results.csv")
        sync_file(trainer.last,resume)
        msg = dict(epoch=epoch, total=epochs, best=float(trainer.best_fitness),
                   fitness=float(trainer.fitness), checkpoint_bytes=resume.stat().st_size)
        progress.write_text(json.dumps(msg))
        if epoch==1 or epoch%5==0 or epoch==epochs:
            print("FA: epoch",json.dumps(msg),file=status_stream,flush=True)
    if resume.exists():
        for name in ("results.csv","best.pt"):
            dest = local / ("weights" if name.endswith(".pt") else "") / name
            dest.parent.mkdir(exist_ok=True)
            if (persistent / name).exists():
                sync_file(persistent / name,dest)
    print("FA: starting",run_name,spec,"resume",resume.exists(),flush=True)
    status_stream = sys.stdout
    previous_level = LOGGER.level
    try:
        LOGGER.setLevel("ERROR")
        with (local/"training.log").open("a") as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            net = YOLO(str(resume) if resume.exists() else weights)
            if not resume.exists() or net.ckpt["epoch"]+1 < epochs:
                net.add_callback("on_model_save",saved)
                params = dict(data=str(data),device=0,epochs=epochs,imgsz=size,batch=batch,
                              workers=2,cache="ram",amp=True,save=True,pretrained=True,
                              project=str(local.parent),name=local.name,exist_ok=True,plots=False,
                              optimizer="AdamW",lr0=0.0015,lrf=0.03,cos_lr=True,patience=18,
                              mosaic=0.45,close_mosaic=12,translate=0.07,scale=0.35,
                              seed=37,verbose=False,resume=resume.exists())
                params.update(options or {})
                net.train(**params)
                sync_file(local/"weights"/"best.pt",best)
    finally:
        LOGGER.setLevel(previous_level)
    assert best.exists() and progress.exists()
    done.write_text(progress.read_text())
    print("FA: complete",done.read_text(),flush=True)
    return best


def export_bundle(best, name="football11n", size=640):
    """Keep the PT and dynamic ONNX weights plus training metrics together."""
    best = Path(best)
    net = YOLO(str(best))
    onnx_path = Path(net.export(format="onnx",device="cpu",imgsz=size,dynamic=True,
                                simplify=False,opset=17))
    checks = {}
    archive = best.parent / (name + ".zip")
    with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for path, dest in [(best,name+".pt"),(onnx_path,name+".onnx")] + [
                (best.parent/f,f) for f in ["experiment.json","results.csv","complete.json"]]:
            z.write(path,dest)
            checks[dest] = hashlib.sha256(path.read_bytes()).hexdigest()
        z.writestr("sha256.json",json.dumps(checks,indent=2))
    print("FA: bundle",archive.name,archive.stat().st_size,hashlib.sha256(archive.read_bytes()).hexdigest())
    return archive
