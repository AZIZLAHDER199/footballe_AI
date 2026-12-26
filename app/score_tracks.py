"""Sparse point-to-track evaluation on held visual annotations, separate from fragmentation."""
import csv
from collections import Counter,defaultdict
from pathlib import Path
import json
import math

import numpy as np
from scipy.optimize import linear_sum_assignment
from app.analysis import save


def inspect(key,source,truth):
    labels=truth[key]["identities"]
    points=defaultdict(dict)
    for who,data in labels.items():
        for index,xy in zip(truth[key]["frames"],data["feet"],strict=True):
            if xy:points[index][who]=xy
    boxes=defaultdict(list)
    stats=json.loads((source/"stats.json").read_text(encoding="utf8"))
    scale=960/truth[key]["source_width"]
    with (source/"tracks.csv").open() as f:
        for r in csv.DictReader(f):
            k=int(r["frame"])
            if k not in points or not r["track_id"] or r['class']=="ball":continue
            x1,y1,x2,y2=[float(r[s])*scale for s in ('x1','y1','x2','y2')]
            boxes[k].append(((x1+x2)/2,y2,int(r["track_id"]),r["team"]))
    previous={}
    changes=0
    transitions=0
    observations=0
    assigned=0
    matched=defaultdict(Counter)
    teams=defaultdict(Counter)
    evidence=[]
    for n,rows in sorted(points.items()):
        keys=list(rows)
        candidates=boxes[n]
        observations+=len(keys)
        costs=np.array([[math.dist(rows[pid],b[:2]) for b in candidates] for pid in keys]).reshape(len(keys),-1)
        ii,jj=linear_sum_assignment(np.where(costs<=13,costs,10000.))
        for i,j in zip(ii,jj):
            if costs[i,j]>13:continue
            who=keys[i]
            x,y,key_id,team=candidates[j]
            if who in previous:
                transitions+=1
                changes+=int(previous[who]!=key_id)
            previous[who]=key_id
            matched[who][key_id]+=1
            if team: teams[labels[who]['kit']][team]+=1
            assigned+=1
            evidence.append(dict(frame=n,subject=who,predicted=key_id,error=round(float(costs[i,j]),2),team=team))
    def association(table):
        ids=sorted({x for row in table.values() for x in row})
        if not ids:return 0
        matrix=np.array([[row[k] for k in ids] for row in table.values()])
        m,j=linear_sum_assignment(-matrix)
        return int(matrix[m,j].sum())
    aligned=association(matched)
    correct=association(teams)
    return dict(subjects=len(labels),points=observations,matched=assigned,correct_after_one_to_one=aligned,
                identity_fraction=aligned/observations if observations else None,transitions=transitions,id_switches=changes,
                matched_kits=correct,kit_fraction_of_matched=correct/assigned if assigned else None,
                evidence=evidence,total_confirmed=stats["number_of_tracks"],median_samples=stats["median_track_length"])


def main():
    root=Path("outputs/validation/manual")
    root.mkdir(parents=True,exist_ok=True)
    truth=json.loads(Path("tests/visual_labels.json").read_text(encoding="utf8"))
    for key in ["clean","tv"]:
        results=inspect(key,Path("outputs")/key,truth)
        save(root/f"{key}-identity.json",results)
        print(key,{k:v for k,v in results.items() if k!="evidence"})
    stats=json.loads(Path("outputs/tv/stats.json").read_text(encoding="utf8"))
    rows=stats["detections_per_frame"]
    counts=Counter()
    for i,tag in enumerate(truth['tv']['segments']):
        if tag=="?":continue
        nearest=min(rows,key=lambda r:abs(r["time_s"]-i-.5))
        excluded=nearest["shot"]!="main"
        counts["tn" if tag=="M" and not excluded else "fp" if tag=="M" else "tp" if excluded else "fn"]+=1
    print(counts)
    save(root/"tv-pauses.json",dict(confusion=counts,unit="midpoint of each labelled second, positive = pause"))


if __name__=="__main__":
    main()
