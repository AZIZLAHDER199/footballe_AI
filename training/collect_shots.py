"""Cache a minimal subset of StatsBomb Open Data. No names, faces or video are retained."""
from pathlib import Path
import gzip
import hashlib
import json
import time
import requests

DATA=Path("datasets/shot_events")
BASE="https://raw.githubusercontent.com/statsbomb/open-data/master/data/"
COMPETITIONS={"fit":"43/106", "test":"55/282"}


def fetch(name):
    for retry in range(5):
        try:
            r=requests.get(BASE+name+".json",timeout=(12,45))
            r.raise_for_status()
            return r
        except requests.RequestException:
            if retry==4: raise
            time.sleep(1.7**retry)


def selected(event):
    if event["type"]["name"]!="Shot" or event["period"]>4: return
    shot=event["shot"]
    if shot["type"]["name"]!="Open Play" or "freeze_frame" not in shot: return
    defenders=[(i["location"],i["position"]["name"]=="Goalkeeper")
               for i in shot["freeze_frame"] if not i["teammate"]]
    return dict(start=event["location"],defenders=defenders,goal=int(shot["outcome"]["name"]=="Goal"))


def main():
    for name,code in COMPETITIONS.items():
        folder=DATA/name
        folder.mkdir(parents=True,exist_ok=True)
        manifest=folder/"matches.json"
        if not manifest.exists():
            r=fetch("matches/"+code)
            ids=sorted(g["match_id"] for g in r.json())
            manifest.write_text(json.dumps(dict(source=BASE,competition=code,matches=ids)))
        ids=json.loads(manifest.read_text())["matches"]
        saved=0
        for i,ident in enumerate(ids):
            dest=folder/f"{ident}.json"
            if not dest.exists():
                r=fetch("events/"+str(ident))
                shots=[row for e in r.json() if (row:=selected(e))]
                data=dict(source="StatsBomb Open Data",match=ident,sha256=hashlib.sha256(r.content).hexdigest(),shots=shots)
                tmp=dest.with_suffix(".part")
                tmp.write_text(json.dumps(data))
                tmp.replace(dest)
                time.sleep(.35)
            saved+=len(json.loads(dest.read_text())["shots"])
            if i%8==0 or i==len(ids)-1:print(name,i+1,len(ids),saved,flush=True)


if __name__=="__main__":
    main()
