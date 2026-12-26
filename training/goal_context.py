"""Validate an interpretable shot model with disjoint competitions and no post-shot variables."""
import json
import math
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from app.goal import FEATURES,PATH,features
from app.analysis import save
from training.collect_shots import DATA


def point(xy):
    return [xy[0]*105/120,xy[1]*68/80]


def prepare(part):
    folder=DATA/part
    ids=json.loads((folder/"matches.json").read_text())["matches"]
    X,y=[],[]
    total=0
    for i in ids:
        for item in json.loads((folder/f"{i}.json").read_text())["shots"]:
            total+=1
            gks=[point(p) for p,g in item["defenders"] if g]
            rest=[point(p) for p,g in item["defenders"] if not g]
            if len(gks)!=1 or len(rest)<3: continue
            row=features(point(item["start"]),105,gks[0],rest)
            if row is not None:
                X.append(row)
                y.append(item["goal"])
    return np.array(X),np.array(y),dict(open_play=total,eligible=len(y),goals=sum(y),matches=ids)


def interval(n,s):
    if not n:return 0.,1.
    z=1.96
    p=s/n
    mid=(p+z*z/(2*n))/(1+z*z/n)
    w=z*math.sqrt((p*(1-p)+z*z/(4*n))/n)/(1+z*z/n)
    return mid-w,mid+w


def validate():
    X,y,train=prepare("fit")
    Z,v,test=prepare("test")
    assert not set(train["matches"]).intersection(test["matches"])
    norm=StandardScaler().fit(X)
    reg=LogisticRegression(C=.5,max_iter=500).fit(norm.transform(X),y)
    w=reg.coef_[0]/norm.scale_
    a=float(reg.intercept_[0]-w@norm.mean_)
    p=reg.predict_proba(norm.transform(Z))[:,1]
    assert np.allclose(1/(1+np.exp(-Z@w-a)),p)
    base=float(((v-y.mean())**2).mean())
    brier=float(((v-p)**2).mean())
    bins=[]
    for lo,hi in [(0,.05),(.05,.1),(.1,.2),(.2,.35),(.35,1)]:
        idx=(p>=lo)&(p<hi)
        n=int(idx.sum())
        goals=int(v[idx].sum())
        lower,upper=interval(n,goals)
        mean=float(p[idx].mean()) if n else 0.
        supported=n>=60 and goals>=5 and lower<=mean<=upper and upper-lower<=.23 and upper<.95
        bins.append(dict(lo=lo,hi=hi,n=n,goals=goals,mean=mean,supported=supported,
                         lower_pct=5*math.floor(lower*20),upper_pct=5*math.ceil(upper*20)))
    info=dict(source="StatsBomb Open Data",features=FEATURES,coef=w.tolist(),intercept=a,
              min=X.min(axis=0).tolist(),max=X.max(axis=0).tolist(),brier=brier,prior_brier=base,
              bins=bins,validated=brier<base and any(b["supported"] for b in bins))
    out=Path("outputs/validation/shots")
    out.mkdir(parents=True,exist_ok=True)
    save(out/"goal-validation.json",dict(**info,train=train,test=test))
    save(PATH,info)
    print("Fit and test",len(X),len(Z),flush=True)
    print(json.dumps(info,indent=2))


if __name__=="__main__":
    validate()
