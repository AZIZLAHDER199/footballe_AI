"""Synchronized samples for the local player. All locations use the original video pixels."""
import csv
import itertools
import json
import math
import sqlite3
from collections import Counter, defaultdict, deque
from pathlib import Path

import cv2
import numpy as np

from app.calibration import Calibration, DynamicPitch, manual, project
from app.goal import estimate as goal_estimate
from app.tactics import Timeline
from new_functions.team_shape import shape_by_team


def save(path, obj):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False),encoding='utf8')
    tmp.replace(path)


class Ball:
    def __init__(self):
        self.seen=deque(maxlen=5)
        self.last=-1
        self.pos=None
        self.velocity=np.zeros(2)
        self.fired=-10.
        self.context=[]

    def update(self,t,candidates,cal,people,scale):
        gap=t-self.last
        if gap>.46 or gap<=0:
            fired = self.fired if gap > 0 else -10.
            self.__init__()
            self.fired = fired
        if not candidates:
            if self.pos is not None and 0<gap<=.21 and len(self.seen)>=2:
                return {"xy":(self.pos+self.velocity*gap).tolist(),"predicted":True}
            return None
        def measure(p):
            x,y,r,b=p["bbox"]
            return np.array([(x+r)/2,(y+b)/2])
        def quality(p):
            offset=0 if self.pos is None else np.linalg.norm(measure(p)-self.pos-self.velocity*gap)
            return p["confidence"]-min(.7,offset/scale*3)
        obj=max(candidates,key=quality)
        pt=measure(obj)
        if self.pos is not None:
            if np.linalg.norm(pt-self.pos)>.17*scale:
                self.__init__()
            else:
                self.velocity=(pt-self.pos)/gap
        self.last=t
        self.pos=pt
        world=cal.point(pt)
        result=dict(xy=pt.tolist(),confidence=round(obj["confidence"],3),world=world,
                    source=obj.get("source","YOLO"))
        if obj.get("motion_quality") is not None:
            result["motion_quality"] = obj["motion_quality"]
        if world is None:
            self.seen.clear()
            return result
        if obj["confidence"]<.35 and not obj.get("corroborated"):
            # A brief occlusion at a player's foot adds no motion evidence.
            # Each interval below still requires two reliable measurements.
            return result
        context=self.context
        self.context=people
        self.seen.append((t,np.array(world)))
        if len(self.seen)<3:
            return result
        (t0,p0),(t1,p1),(t2,p2)=list(self.seen)[-3:]
        if not 0<t1-t0<=.32 or not 0<t2-t1<=.32:
            return result
        old=(p1-p0)/(t1-t0)
        v=(p2-p1)/(t2-t1)
        speed=np.linalg.norm(v)
        if not 11<=speed<=43 or abs(v[0])<8 or cal.score<.7 or t-self.fired<1.2:
            return result
        goal=105 if v[0]>0 else 0
        dt=(goal-p2[0])/v[0]
        # Attacking crosses and long clearances can be fast. Require a central
        # approach and a change of velocity. A close-range header can redirect
        # the incoming ball without increasing the scalar speed.
        delta=speed-np.linalg.norm(old)
        redirect=(abs(goal-p1[0])<12 and abs(p1[1]-34)<10 and np.linalg.norm(old)>=8 and
                  np.dot(v,old)<.82*speed*np.linalg.norm(old))
        drive=speed>=16 and delta>=3 and abs(p2[1]-34)<13 and abs(p1[1]-34)<16
        if not (drive or redirect) or not 0<dt<=2 or abs(goal-p2[0])>36:
            return result
        miss=abs(p2[1]+v[1]*dt-34)
        if miss>13:
            return result
        nearest=sorted((math.dist(p1,p["world"]),p.get("team") or 0) for p in context
                       if p.get("world") and p["class"]=="player")
        attacking=nearest[0][1] if nearest and nearest[0][0]<3.5 else None
        blockers=[]
        for player in people:
            if player.get("world") is None or player["class"]=="referee":
                continue
            if attacking and player.get('team')==attacking and player["class"]=="player":
                continue
            d=np.array(player["world"])-p2
            along=np.dot(v,d)/speed**2
            if .07<along<dt and np.linalg.norm(d-v*along)<.85:
                blockers.append(player["class"])
        side="red" if miss>4.8 or "player" in blockers else "green" if miss<2.7 else "yellow"
        if cal.score<.76 or "goalkeeper" in blockers:
            side="yellow"
        end=project(np.linalg.inv(cal.H),[p2+v*min(dt,.6)])[0]
        if np.isfinite(end).all():
            self.fired=t
            band=goal_estimate(p1,goal,context,cal,speed,v)
            start = project(np.linalg.inv(cal.H), [p1])[0]
            result["shot"]=dict(start=start.tolist(), release_s=float(t1), end=end.tolist(),
                                color=side,probability=band,blocked=bool(blockers),
                                speed_m_s=round(float(speed),1),toward=int(goal))
        return result


def shape(people):
    pts=[dict(x_m=p["world"][0],y_m=p["world"][1],team=p["team"]) for p in people
         if p.get("team") and p.get("world") and p['class']=='player']
    values=shape_by_team(pts)
    return {str(k):v for k,v in values.items() if v and v['players']>=4}


def rows(path):
    with path.open(encoding="utf8") as f:
        for frame,group in itertools.groupby(csv.DictReader(f),lambda p:int(p["frame"])):
            yield frame,[dict(id=int(p["track_id"] or 0),team=int(p["team"] or 0),
                confidence=float(p["confidence"]),bbox=[float(p[k]) for k in ("x1","y1","x2","y2")],
                **{"class":p["class"]}) for p in group]


def raw_export(source,dest):
    dbpath=source/"detections.sqlite3"
    if not dbpath.exists(): return
    db=sqlite3.connect(f"{dbpath.as_uri()}?mode=ro",uri=True)
    try:
        with (dest/"raw.csv").open("w",newline="") as f:
            writer=csv.writer(f)
            writer.writerow(["run","frame","class","confidence","x1","y1","x2","y2"])
            for key,index,data in db.execute("SELECT run,frame,results FROM samples ORDER BY run,frame"):
                for obj in json.loads(data):
                    writer.writerow([key,index,obj["class"],obj["confidence"],*obj["bbox"]])
    finally: db.close()


def build(video,source,dest,points=None,tv=True):
    video,source,dest=map(lambda p:Path(p).resolve(),(video,source,dest))
    dest.mkdir(exist_ok=True,parents=True)
    stats=json.loads((source/"stats.json").read_text(encoding="utf8"))
    cap=cv2.VideoCapture(str(video))
    fps=cap.get(5)
    w,h=int(cap.get(3)),int(cap.get(4))
    if not w or not fps: raise ValueError("Vidéo indisponible")
    fixed=manual(points,(h,w)) if points else Calibration()
    if points and not fixed.valid: raise ValueError(fixed.reason)
    dynamic=DynamicPitch()
    keyframes=sorted((int(p.stem),p) for p in (dest/"pitch").glob("*.json"))
    idx=0
    tracks=iter(rows(source/"tracks.csv"))
    at,group=next(tracks,(-1,[]))
    ball=Ball()
    prev={}
    timeline=Timeline()
    segments=Counter()
    metrics=defaultdict(lambda:dict(seconds=0.,metres=0.,valid_s=0.,zones=[0]*12))
    intervals=[]
    count=valid=shots=0
    last_shot=-10.0
    records=[]
    chunk=0
    active=0.
    skipped=0
    gap=0.
    longest=0.
    pos=-1
    frame_step=stats["step_frames"]/fps
    with (dest/"positions.csv").open("w",encoding="utf8",newline="") as file:
        out=csv.writer(file)
        out.writerow(["time_s","track_id","team","class","x_m","y_m","speed_m_s","identity_continuous","segment"])
        for info in stats["detections_per_frame"]:
            n=info["frame"]
            t=n/fps
            if int(t//10)>chunk:
                save(dest/f"sample-{chunk}.json",records)
                records=[]
                chunk=int(t//10)
            raw=None
            while idx<len(keyframes) and keyframes[idx][0]<=n:
                if n-keyframes[idx][0]<stats["step_frames"]: raw=json.loads(keyframes[idx][1].read_text())
                idx+=1
            objects=[]
            if n==at:
                objects=group
                at,group=next(tracks,(-1,[]))
            if info["shot"]!="main":
                records.append(dict(t=t,pause=True,people=[],ball=None,shape={},cal=Calibration().as_dict()))
                dynamic.reset()
                ball=Ball()
                prev.clear()
                skipped+=1
                gap=0
                continue
            if tv and keyframes:
                while pos<n:
                    if not cap.grab(): raise ValueError("Lecture vidéo incomplète")
                    pos+=1
                ok,frame=cap.retrieve()
                if not ok: raise ValueError("Image illisible")
                cal=dynamic.update(t,frame,objects,raw)
            else: cal=fixed
            count+=1
            valid+=int(cal.valid)
            dt=min(frame_step,stats["duration_s"]-t)
            active+=dt
            people=[obj for obj in objects if obj["class"]!="ball"]
            for p in people:
                key=p["id"]
                x,y,r,b=p["bbox"]
                foot=[(x+r)/2,b]
                p["world"]=cal.point(foot)
                previous=prev.get(key)
                continuous=False
                p["speed"]=None
                row=metrics[key]
                row["seconds"]+=dt
                if previous:
                    last,old,oldfoot=previous
                    elapsed=t-last
                    continuous=(0<elapsed<1.6*frame_step and
                                math.dist(foot,oldfoot)<1.35*max(b-y,1) and old["class"]==p["class"])
                    if continuous and p["world"] and old["world"]:
                        dist=math.dist(p["world"],old["world"])
                        if dist/elapsed<=12:
                            p["speed"]=round(dist/elapsed,2)
                            row["metres"]+=dist
                            row["valid_s"]+=elapsed
                if not continuous or (previous and old["team"] and p["team"] and old["team"]!=p["team"]):
                    segments[key]+=1
                p["segment"]=segments[key]
                p["safe"]=bool(continuous and p["confidence"]>=.48 and p["class"]!="referee"
                              and (not old["team"] or not p["team"] or old["team"]==p["team"]))
                if p["world"]:
                    xx,yy=p["world"]
                    row["zones"][min(2,int(yy*3/68))*4+min(3,int(xx*4/105))]+=1
                prev[key]=(t,p,foot)
                out.writerow([round(t,3),key,p["team"],p["class"],*(p["world"] or ["",""]),p["speed"],int(p["safe"]),p["segment"]])
            balls=[p for p in objects if p["class"]=="ball"]
            gap=0 if balls else gap+dt
            longest=max(longest,gap)
            tracked=ball.update(t,balls,cal,people,w)
            if tracked and tracked.get("shot") and t-last_shot<1.2:
                tracked.pop("shot")
            if tracked and tracked.get("shot"):
                last_shot=t
                shots+=1
                intervals.append(round(t,2))
            measured=shape(people)
            timeline.add(t,dt,cal,people,tracked,measured)
            records.append(dict(t=t,pause=False,people=people,ball=tracked,shape=measured,cal=cal.as_dict()))
    cap.release()
    save(dest/f"sample-{chunk}.json",records)
    raw_export(source,dest)
    summary={k:stats.get(k) for k in ('duration_s','frames','number_of_tracks','median_track_length',
        'players_per_main_frame','ball_percent_sampled_frames','replay_segments','model','detection_fps',
        'team_switches_after_majority_vote','raw_team_label_changes','processing_time_s')}
    summary.update(fps=fps,width=w,height=h,active_s=round(active,2),longest_loss=round(longest,2),
                   calibrated=valid,main=count,paused=skipped,players=metrics,shot_times=intervals,
                   chunk_count=chunk+1,manual=points or [],mode="tv" if tv else "fixed")
    summary.update(timeline.finish(stats))
    summary.update(schema=2,source_processing_s=stats.get("inference_and_pipeline_seconds_per_minute"))
    save(dest/"summary.json",summary)
    return summary


if __name__=="__main__":
    cv2.setNumThreads(1)
    for key,name in [("clean","sample_30s"),("tv","tv_botola_0-30")]:
        result=build(f"sample/{name}.mp4",f"outputs/{key}",f"outputs/studio/{key}")
        print(key,result["calibrated"],result["main"],flush=True)
