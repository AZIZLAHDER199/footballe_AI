"""Compare YOLO detector operating points, counting real matched boxes at IoU 0.50."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics
import time

import cv2
import numpy as np

from app.detector import Detector, LABELS
from app.checkpoint import digest


def ratio(a,b):
    return round(a/b,5) if b else None


def iou(a,b):
    w=max(0,min(a[2],b[2])-max(a[0],b[0]))
    h=max(0,min(a[3],b[3])-max(a[1],b[1]))
    area=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])
    return (w*h)/max(area-w*h,1e-12)


def read_labels(path,shape):
    h,w=shape[:2]
    output=[]
    for line in (path.parents[1]/"labels"/(path.stem+".txt")).read_text().splitlines():
        c,x,y,r,b=map(float,line.split())
        output.append({"class":LABELS[int(c)],"bbox":[(x-r/2)*w,(y-b/2)*h,(x+r/2)*w,(y+b/2)*h]})
    return output


def score(raw,confidence=.25,ball_confidence=.25):
    results={}
    for label in [*LABELS,"players+keepers"]:
        group={label} if label!="players+keepers" else {"player","goalkeeper"}
        hits=predicted=truth=frames=positive=correct_frames=0
        clean=[]
        for sample in raw:
            actual=[item["bbox"] for item in sample["labels"] if item["class"] in group]
            candidates=[item for item in sample["boxes"] if item["class"] in group and
                        item["confidence"]>=(ball_confidence if label=="ball" else confidence)]
            truth+=len(actual)
            positive+=bool(actual)
            predicted+=len(candidates)
            frames+=bool(candidates)
            count=0
            n=len(actual)
            for det in sorted(candidates,key=lambda d:-d["confidence"]):
                if not actual:
                    break
                quality,index=max((iou(det["bbox"],r),i) for i,r in enumerate(actual))
                if quality>=.5:
                    actual.pop(index)
                    count+=1
            hits+=count
            correct_frames+=count>0
            if label=="players+keepers" and n>=20:
                clean.append([n,len(candidates),count])
        results[label]=dict(labels=truth,detections=predicted,matched=hits,precision=ratio(hits,predicted),
                            recall=ratio(hits,truth),f1=ratio(2*hits,predicted+truth),
                            avg_count=ratio(predicted,len(raw)),frame_coverage=ratio(frames,len(raw)),
                            positive_frames=positive,matched_frames=correct_frames,
                            positive_frame_recall=ratio(correct_frames,positive))
        if clean:
            results[label]["wide_at_least_20_labels"]=dict(n=len(clean),
                mean_labels=ratio(sum(r[0] for r in clean),len(clean)),
                mean_predicted=ratio(sum(r[1] for r in clean),len(clean)),
                mean_matched=ratio(sum(r[2] for r in clean),len(clean)),
                frames_at_least_20_matched=sum(r[2]>=20 for r in clean))
    return results


def evaluate(path, size, split, threads, confidence, ball_confidence, dest, cuda=False):
    source=Path("datasets/grouped")/(split+".txt")
    files=[Path(s) for s in source.read_text(encoding="utf8").splitlines()]
    version=hashlib.sha256((digest(path)+digest(source)+str((size,threads,cuda))+
                            digest(Path(__file__).with_name("detector.py"))).encode()).hexdigest()
    root=dest/f"{Path(path).stem}_{Path(path).suffix[1:]}_{size}_{threads}_{split}"
    root.mkdir(parents=True,exist_ok=True)
    raw=[]
    detector=None
    for idx,src in enumerate(files):
        result=root/f"{idx:03}.json"
        record=json.loads(result.read_text()) if result.exists() else {}
        if record.get("run")!=version or record["source"]!=src.name:
            im=cv2.imread(str(src))
            if detector is None:
                detector=Detector(path,size,.05,.05,threads,cuda=cuda)
                for _ in range(2):
                    detector(im)
            started=time.perf_counter()
            objects=detector(im)
            ms=(time.perf_counter()-started)*1000
            record=dict(run=version,source=src.name,provider=detector.provider,
                        latency_ms=round(ms,3),boxes=objects,labels=read_labels(src,im.shape))
            tmp=result.with_suffix(".tmp")
            tmp.write_text(json.dumps(record))
            tmp.replace(result)
        raw.append(record)
        if idx%10==0:
            print(path,size,idx+1,len(files),flush=True)
    timings=[r["latency_ms"] for r in raw]
    metrics=dict(provider=raw[0]["provider"],model=path,size=size,threads=threads,split=split,
                 sha256=digest(path),images=len(raw),conf=confidence,ball_conf=ball_confidence,
                 median_ms=round(statistics.median(timings),2),p95_ms=round(float(np.percentile(timings,95)),2),
                 metrics=score(raw,confidence,ball_confidence))
    (root/"summary.json").write_text(json.dumps(metrics,indent=2))
    print(json.dumps(metrics),flush=True)
    return metrics


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--sizes",type=int,nargs="+",default=[640])
    parser.add_argument("--threads",type=int,default=3)
    parser.add_argument("--conf",type=float,default=.25)
    parser.add_argument("--ball",type=float,default=.25)
    parser.add_argument("--split",choices=["val","test"],default="val")
    parser.add_argument("--gpu",action="store_true")
    args=parser.parse_args()
    cv2.setNumThreads(1)
    for size in args.sizes:
        evaluate(args.model,size,args.split,args.threads,args.conf,args.ball,
                 Path("outputs/evaluation"),args.gpu)
