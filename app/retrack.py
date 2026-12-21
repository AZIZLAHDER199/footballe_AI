"""Re-associate frozen detections and score sparse labels without writing to the proof."""
import argparse
import csv
from collections import Counter,defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3

import cv2
import numpy as np
import torch

from app.analysis import save
from app.pipeline import Pipeline,TRACKED_CLASSES,_team_majority
from app.score_tracks import inspect


def run(key,source,video,labels,dest):
    original=json.loads((source/"stats.json").read_text(encoding="utf8"))
    pipe=Pipeline.__new__(Pipeline)
    pipe._reset()
    cap=cv2.VideoCapture(str(video),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    if not cap.isOpened():raise ValueError(video)
    dest.mkdir(exist_ok=True,parents=True)
    step=original["step_frames"]
    teams=defaultdict(Counter)
    lengths=Counter()
    with closing(sqlite3.connect((source/"detections.sqlite3").resolve().as_uri()+"?mode=ro",uri=True)) as db:
        runs=db.execute("SELECT run,count(*) FROM samples GROUP BY run").fetchall()
        if len(runs)!=1 or runs[0][1]!=len(original["detections_per_frame"]):
            raise ValueError("Need one complete immutable detector run")
        fields="frame track_id class team x1 y1 x2 y2".split()
        def processed():
            for info in original["detections_per_frame"]:
                n=info["frame"]
                if not cap.grab():raise ValueError(n)
                if info["shot"]!="main":
                    pipe.identity.cut()
                else:
                    ok,frame=cap.retrieve()
                    if not ok:raise ValueError(n)
                    row=db.execute("SELECT results FROM samples WHERE run=? AND frame=?",(runs[0][0],n)).fetchone()
                    boxes=pipe.identity.unique_people(json.loads(row[0]))
                    if key!="clean":boxes=pipe.identity.on_field(frame,boxes)
                    pipe.team_classifier.assign(frame,boxes)
                    pipe._track(boxes)
                    people=[o for o in boxes if o["class"] in TRACKED_CLASSES]
                    pipe.identity.update(frame,people)
                    for p in people:
                        who=p["track_id"]
                        if p.get("team"):teams[who][p["team"]]+=1
                        lengths[who]+=1
                        yield [n,who,p["class"],p.get("team"),*p["bbox"]]
                for _ in range(step-1):cap.grab()
        try:
            with (dest/"observations.csv").open("w",newline="") as f:csv.writer(f).writerows(processed())
        finally:cap.release()
    majority=_team_majority(teams)
    ids=pipe.identity.confirmed
    with (dest/"observations.csv").open() as f,(dest/"tracks.csv").open("w",newline="") as out:
        writer=csv.writer(out)
        writer.writerow(fields)
        for row in csv.reader(f):
            who=int(row[1])
            if who not in ids:continue
            row[3]=majority.get(who,"") if row[2]!="referee" else ""
            writer.writerow(row)
    summary=dict(number_of_tracks=len(ids),median_track_length=float(np.median([lengths[k] for k in ids])) if ids else None,
                 run=runs[0][0],config=pipe.identity.config)
    save(dest/"stats.json",summary)
    if key in labels:
        result=inspect(key,dest,labels)
        save(dest/"identity.json",result)
        print(key,{k:v for k,v in result.items() if k!="evidence"},flush=True)
    else:print(key,summary,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("keys",nargs="+",choices=["tv","clean","broadcast"])
    parser.add_argument("--name",default="pan")
    args=parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    labels=json.loads(Path("tests/visual_labels.json").read_text(encoding="utf8"))
    for key in args.keys:
        src=Path("outputs")/key
        if key=="broadcast":
            src=Path("outputs/studio")/json.loads(Path("outputs/validation/broadcast.json").read_text())["key"]
        video={"tv":"tv_botola_0-30","clean":"sample_30s","broadcast":"broadcast_120s"}[key]
        run(key,src,Path("sample")/(video+".mp4"),labels,Path("outputs/validation/retrack")/args.name/key)
