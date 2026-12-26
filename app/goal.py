"""Open-play conversion bands. Use shot context available at release only."""
from functools import lru_cache
import json
import math
from pathlib import Path

PATH=Path(__file__).resolve().parents[1]/"models"/"goal_context.json"
FEATURES=["range_m","opening_rad","keeper_depth_m","keeper_offset_m","defenders_in_cone"]


def features(pos,goal,keeper,defenders):
    """Pitch coordinates are metres. Mirror shots at the left goal."""
    x,y=pos
    dx=abs(goal-x)
    dy=34-y
    if not .25<=dx<=36 or not 0<=y<=68: return
    distance=math.hypot(dx,dy)
    angle=math.atan2(dy+3.66,dx)-math.atan2(dy-3.66,dx)
    sign=1 if goal==105 else -1
    kx=(keeper[0]-x)*sign
    ky=keeper[1]-y
    kd=abs(keeper[0]-goal)
    offset=abs(dx*ky-dy*kx)/distance
    if kd>18 or offset>15 or not 0<=keeper[1]<=68: return
    blocked=0
    for px,py in defenders:
        z=(px-x)*sign/dx
        if .01<z<1.03 and abs(py-y-z*dy)<3.66*z+.45:blocked+=1
    return [distance,angle,kd,offset,blocked]


@lru_cache(maxsize=1)
def load():
    if not PATH.is_file(): return
    data=json.loads(PATH.read_text())
    if not data.get("validated") or data.get("features")!=FEATURES: return
    return data


def estimate(pos,goal,people,cal,speed,velocity):
    # Motion is a gate, never a fabricated speed feature in an event-only model.
    if not cal.valid or cal.score<.82 or not 12<=speed<=43 or abs(velocity[0])<9: return
    data=load()
    if data is None: return
    keepers=[p["world"] for p in people if p["class"]=="goalkeeper" and p.get("world")
             and not p.get("provisional_role")
             and abs(p["world"][0]-goal)<18 and p.get("confidence",1.)>=.5]
    outfield=[p for p in people if p["class"]=="player" and p.get("world") and p.get('team') in (1,2)]
    if len(keepers)!=1 or len(outfield)<6: return
    ranked=sorted((math.dist(p["world"],pos),p["team"]) for p in outfield)
    if ranked[0][0]>3.5 or any(t!=ranked[0][1] and d<ranked[0][0]+.55 for d,t in ranked):return
    defenders=[p["world"] for p in outfield if p["team"]!=ranked[0][1]]
    if len(defenders)<3:return
    feats=features(pos,goal,keepers[0],defenders)
    if feats is None or any(v<low or v>hi for v,low,hi in zip(feats,data["min"],data["max"])):return
    logit=data["intercept"]+sum(k*x for k,x in zip(data["coef"],feats))
    p=1/(1+math.exp(-logit))
    for band in data["bins"]:
        if band["lo"]<=p<band["hi"] and band["supported"]:
            # Give a coarse interval, using the held-out frequency uncertainty.
            return dict(low=band['lower_pct'],high=band['upper_pct'],support=band['n'])
