"""Bounded, asynchronous live inference. Only the latest pending image is retained."""
import asyncio
import json
import time
import math
from collections import Counter,defaultdict
from pathlib import Path

import cv2
import numpy as np
from fastapi import WebSocket,WebSocketDisconnect

from app.analysis import Ball,shape
from app.calibration import Calibration,manual
from app.accelerated import create_detector
from app.deployment import settings
from app.identity import IdentityTracker
from app.gate import FrameGate
from app.live_pitch import LivePitch
from app.observations import BallEvidence, KeeperEvidence, on_pitch


def lightweight():
    return settings()["file"]


class LiveEngine:
    def __init__(self,mode="fixed",points=None,source=None,*,camera=None,model=None):
        self.mode=mode
        self.points=points
        config=settings()
        if source:
            config = {**config, "file": source, "backend": "default"}
        self.model = model if model is not None else create_detector(config)
        self.camera = camera
        self.last_H = None
        self.evidence = BallEvidence()
        self.tracker=IdentityTracker()
        from app.team_classifier import TeamClassifier
        self.kits=TeamClassifier()
        self.teams=defaultdict(Counter)
        self.labels={}
        self.roles=defaultdict(Counter)
        self.role_locked={}
        self.keepers=KeeperEvidence()
        self.segments=Counter()
        self.ball=Ball()
        self.prev={}
        self.cal=None
        self.gate=FrameGate(mode=="tv")
        self.pitch=LivePitch() if mode=="tv" else None
        self.size=None
        self.count=0
        self.last=None

    def close(self):
        if self.pitch:self.pitch.close()

    def process(self,image,t,*,separate_ball=False):
        h,w=image.shape[:2]
        begin=time.perf_counter()
        if self.size!=(w,h) or self.last is not None and (t<=self.last or t-self.last>1.5):
            self.prev.clear()
            self.ball=Ball()
            self.evidence=BallEvidence()
            self.last_H=None
            self.gate.until=-1.
            self.tracker.cut()
            if self.pitch:self.pitch.reset()
            if self.size is not None and self.size!=(w,h):
                self.cal=None
                self.points=None
            self.size=(w,h)
        self.last=t
        if self.cal is None:
            self.cal=manual(self.points,(h,w)) if self.points and self.mode=="fixed" else Calibration()
        cal=self.camera.at(t,image.shape) if self.camera else self.cal
        small = cv2.resize(image, (384,216)) if self.camera else image
        gate=self.gate.classify(small,t)
        inferred=gate['label']=="main"
        detector_start = time.perf_counter()
        raw=self.tracker.unique_people(self.model(image)) if inferred else []
        detector_ms = (time.perf_counter()-detector_start)*1000 if inferred else None
        players=[obj for obj in raw if obj['class']!="ball"]
        if players and np.median([p["bbox"][3]-p["bbox"][1] for p in players])/h>self.gate.options.get("max_median_height_frac",.45):
            gate.update(label="replay_or_closeup",reason="closeup_people")
        paused=gate['label']!="main"
        people=[]
        ball=None
        if paused:
            if self.pitch:self.pitch.reset()
            self.prev.clear()
            self.tracker.pause(image)
            self.ball=Ball()
            self.evidence=BallEvidence()
            self.last_H=None
        else:
            if self.pitch:
                players=self.tracker.on_field(image,players)
                cal=self.pitch.update(t,image,players)
            transform = None
            if self.camera and cal.valid:
                players = on_pitch(players, cal)
                transform = np.linalg.inv(cal.H) @ self.last_H if self.last_H is not None else np.eye(3)
                self.last_H = cal.H.copy()
            self.kits.assign(image,players)
            self.tracker.update(image,players,transform)
            updated={}
            for p in players:
                key=p.pop("track_id")
                shirt=p.pop("shirt",None)
                p["id"]=key
                x,y,r,b=p["bbox"]
                center=np.array([(x+r)/2,b])
                p["world"]=cal.point(center)
                p["detected_class"]=p["class"]
                votes = self.roles[key]
                votes[p["class"]] += p["confidence"]
                if key not in self.role_locked and sum(votes.values()) >= 2.:
                    self.role_locked[key] = votes.most_common(1)[0][0]
                p["class"] = self.role_locked.get(key, p["class"])
                if (cal.valid and cal.score >= .80 and p["class"] != "goalkeeper"
                        and self.keepers.update(key,t,shirt,self.kits.centers,p["world"],p["confidence"])):
                    p["class"]="goalkeeper"
                    p["provisional_role"]=True
                p["raw_team"]=p.get("team",0)
                if p["class"] != "player":
                    p["team"] = 0
                if p.get("team"): self.teams[key][p["team"]]+=1
                if key not in self.labels and sum(self.teams[key].values())>=3:
                    self.labels[key]=self.teams[key].most_common(1)[0][0]
                p["team"]=self.labels.get(key,0) if p["class"]=="player" else 0
                last=self.prev.get(key)
                changed = bool(last and last[3] != p["class"])
                p["safe"]=bool(key in self.tracker.confirmed and last and .001<t-last[0]<.6
                               and p["confidence"]>.5 and p["class"]!="referee" and not changed)
                if not last or not .001<t-last[0]<.6 or changed:
                    self.segments[key]+=1
                p["segment"]=self.segments[key]
                p["velocity"]=[0,0]
                p["speed"]=None
                previous = last[1] if last else None
                if last and .01<t-last[0]<.65:
                    if last[2] is not None and p["world"] is not None:
                        velocity = (np.asarray(p["world"])-last[2])/(t-last[0])
                        speed = float(np.linalg.norm(velocity))
                        if speed <= 12:
                            p["speed"]=round(speed,2)
                            p["ground_velocity"]=velocity.tolist()
                    if transform is not None:
                        previous = transform @ [*last[1], 1.]
                        previous = previous[:2] / previous[2]
                    v=(center-last[1])/(t-last[0])
                    if np.linalg.norm(v)<w*.45:
                        p["velocity"]=v.tolist()
                    else: p["safe"]=False
                if last and math.dist(previous,center)>1.5*max(1,b-y):
                    p["safe"]=False
                    self.segments[key]+=1
                    p["segment"]=self.segments[key]
                updated[key]=(t,center,p["world"],p["class"])
                people.append(p)
            self.prev=updated
            if not separate_ball:
                cues = self.evidence.select(image,t,cal,people,[o for o in raw if o["class"]=="ball"])
                ball=self.ball.update(t,cues,cal,people,w)
        self.count+=1
        if self.count%100==0:
            keep=set(self.tracker.states)
            for table in (self.teams,self.labels,self.roles,self.role_locked,self.segments,
                          self.tracker.history,self.keepers.samples):
                for k in list(table):
                    if k not in keep:table.pop(k)
            self.tracker.confirmed.intersection_update(keep)
        result = dict(t=t,pause=paused,inferred=inferred,reason=gate["reason"],people=people,shape=shape(people),cal=cal.as_dict(),ball=ball,
                    width=w,height=h,inference_ms=round(1000*(time.perf_counter()-begin),1),
                    detector_ms=round(detector_ms,1) if inferred else None,
                    model=Path(self.model.path).name,generic=self.model.generic,provider=self.model.provider)
        if separate_ball:
            result["ball_candidates"]=[o for o in raw if o["class"]=="ball"] if not paused else []
        return result


async def stream(ws: WebSocket):
    await ws.accept()
    pending=asyncio.Queue(maxsize=1)
    dropped=0
    async def acquire():
        nonlocal dropped
        while True:
            msg=await ws.receive()
            if msg["type"]=="websocket.disconnect": return
            if "text" in msg:
                payload=json.loads(msg["text"])
                if not isinstance(payload.get("points"),list) or len(payload["points"])>40:
                    raise ValueError("Repères invalides")
                engine.points=payload["points"]
                engine.cal=None
                engine.ball=Ball()
                continue
            data=msg.get("bytes",b"")
            if not 8<len(data)<2500000:
                raise ValueError("Taille d'image incorrecte")
            if pending.full():
                pending.get_nowait()
                dropped+=1
            pending.put_nowait((data,time.monotonic()))
    async def detect(engine):
        nonlocal dropped
        import struct
        while True:
            data,received=await pending.get()
            if time.monotonic()-received>1.:
                dropped+=1
                continue
            stamp=struct.unpack("<d",data[:8])[0]
            im=cv2.imdecode(np.frombuffer(data[8:],dtype=np.uint8),cv2.IMREAD_COLOR)
            if im is None: continue
            result=await asyncio.to_thread(engine.process,im,stamp/1000)
            result.update(stamp=stamp,dropped=dropped)
            await ws.send_json(result)
    tasks=[]
    engine=None
    try:
        cfg=await ws.receive_json()
        engine=await asyncio.to_thread(LiveEngine,cfg.get("mode"),cfg.get("points"))
        await ws.send_json({"ready":True})
        tasks=[asyncio.create_task(acquire()),asyncio.create_task(detect(engine))]
        done,_=await asyncio.wait(tasks,return_when=asyncio.FIRST_COMPLETED)
        for task in done: task.result()
    except WebSocketDisconnect: pass
    except Exception as err:
        try: await ws.send_json({"error":str(err)[:180]})
        except Exception: pass
    finally:
        for task in tasks: task.cancel()
        await asyncio.gather(*tasks,return_exceptions=True)
        if engine is not None:engine.close()
