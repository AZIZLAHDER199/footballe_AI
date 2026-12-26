"""Evaluate the production trajectory rule independently of the video detector.

Metrica Sports sample data provides synchronized, anonymized tracking and events.
Use Game 1 to develop, then freeze the rule and use Game 2 as a holdout.
All attempts are counted, including false alarms outside the labelled windows.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from app.analysis import Ball, save
from app.calibration import Calibration

ROOT=Path("datasets/metrica")
OUT=Path("outputs/validation/shots")


def labels(game):
    with (ROOT/f"Sample_Game_{game}_RawEventsData.csv").open() as f:
        return [dict(time=int(r['Start Frame'])/25,outcome=r['Subtype'],
                     on_target='ON TARGET' in r['Subtype'],goal='GOAL' in r['Subtype'])
                for r in csv.DictReader(f) if r['Type']=='SHOT']


def frames(game,step=5,first=0,last=math.inf):
    sources=[ROOT/f"Sample_Game_{game}_RawTrackingData_{side}_Team.csv" for side in ('Home','Away')]
    with sources[0].open() as a,sources[1].open() as b:
        home,away=csv.reader(a),csv.reader(b)
        next(home);next(away)
        ids=[next(r) for r in (home,away)]
        next(home);next(away)
        for u,v in zip(home,away,strict=True):
            n=int(u[1])
            if n>last:break
            if n<first or n%step:continue
            if v[1]!=u[1]:raise ValueError("Time alignment error")
            people=[]
            for i,row in enumerate((u,v)):
                for k in range(3,len(row)-2,2):
                    x,y=float(row[k])*105,float(row[k+1])*68
                    if math.isfinite(x+y):
                        people.append(dict(id=int(ids[i][k]),team=i+1,world=[x,y],
                                           **{'class':'goalkeeper' if k==3 else 'player'}))
            x,y=float(u[-2])*105,float(u[-1])*68
            yield n,people,([x,y] if math.isfinite(x+y) and 0<=x<=105 and 0<=y<=68 else None)


def observed(point):
    if point is None: return []
    x,y=point
    return [dict(bbox=[x*10-1,y*10-1,x*10+1,y*10+1],confidence=1.)]


def ideal():
    return Calibration(H=np.diag([.1,.1,1.]),score=1.,method="Metrica Sports",reason="")


def score(pred,events):
    unmatched=set(range(len(events)))
    matched=[]
    for row in pred:
        possible=[i for i in unmatched if -.2<=row['time']-events[i]['time']<=.8]
        if not possible: continue
        i=min(possible,key=lambda j:abs(row['time']-events[j]['time']))
        unmatched.remove(i)
        ex=events[i]
        matched.append(dict(**row,label_s=ex['time'],outcome=ex['outcome'],
                            correct=(row['color']=='green')==ex['on_target'] if row['color']!='yellow' else None))
    certain=[r for r in matched if r['correct'] is not None]
    tp=len(matched)
    return dict(labelled=len(events),predicted=len(pred),matched=tp,false_alarms=len(pred)-tp,
                missed=len(unmatched),precision=tp/len(pred) if pred else None,recall=tp/len(events) if events else None,
                correct_direction=sum(r['correct'] for r in certain),decisive=len(certain),uncertain=tp-len(certain),
                accuracy_decisive=sum(r['correct'] for r in certain)/len(certain) if certain else None,
                matched_events=matched,unmatched_events=[events[i] for i in sorted(unmatched)],predictions=pred)


def evaluate(game,step):
    ball=Ball()
    cal=ideal()
    shots=[]
    last=-10
    total=seen=0
    for n,people,point in frames(game,step):
        t=n/25
        total+=1
        seen+=point is not None
        result=ball.update(t,observed(point),cal,people,1050)
        if result and result.get('shot') and t-last>1.2:
            shot=result['shot']
            shots.append(dict(time=t,color=shot['color'],blocked=shot['blocked'],ball=point,
                              end=[round(x/10,3) for x in shot['end']],probability=shot.get('probability')))
            last=t
    report=score(shots,labels(game))
    report.update(game=game,sample_hz=25/step,frames=total,on_pitch_samples=seen,
                  source='Metrica Sports sample data',scope='Annotated tracking to event, no detector; match window [-0.2, +0.8] s; one-to-one; 1.2 s cooldown')
    OUT.mkdir(parents=True,exist_ok=True)
    save(OUT/f"metrica-{game}-{step}.json",report)
    print({k:v for k,v in report.items() if not isinstance(v,list)},flush=True)
    return report


def replays(game=2,step=5):
    """Expose every candidate, false positive and missed shot. No cherry picking."""
    data=json.loads((OUT/f"metrica-{game}-{step}.json").read_text())
    events=[dict(**r,kind='matched') for r in data["matched_events"]]
    used={r["time"] for r in events}
    events.extend(dict(**r,kind='false') for r in data['predictions'] if r["time"] not in used)
    events.extend(dict(**r,kind='missed') for r in data['unmatched_events'])
    events.sort(key=lambda r:r['time'])
    requested={}
    for index,event in enumerate(events):
        event['frames']=[]
        n=round(event['time']*25/step)*step
        for frame in range(n-15*step,n+11*step,step):
            requested.setdefault(frame,[]).append((index,n))
    cal=ideal()
    tracks={i:Ball() for i in range(len(events))}
    for n,people,ball in frames(game,step):
        if n not in requested:continue
        for i,center in requested[n]:
            r=tracks[i].update(n/25,observed(ball),cal,people,1050)
            event=events[i]
            row=dict(t=round((n-center)/25,2),people=[[p['team'],p['id'],round(p['world'][0],2),
                         round(p['world'][1],2),int(p['class']=='goalkeeper')] for p in people],
                     ball=[round(x,3) for x in ball] if ball else None)
            if center==n and event["kind"]!="missed":
                if r and r.get("shot"):
                    event["end"]=[round(x/10,3) for x in r["shot"]["end"]]
            event["frames"].append(row)
    totals={k:v for k,v in data.items() if not isinstance(v,list)}
    save(OUT/"replays.json",dict(score=totals,events=events))
    return events


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument('--games',type=int,nargs='+',default=[1,2])
    cli.add_argument('--step',type=int,default=5)
    cli.add_argument('--replays',action='store_true')
    args=cli.parse_args()
    if args.replays:
        print("Examples",len(replays()))
        raise SystemExit(0)
    for game in args.games:evaluate(game,args.step)
