"""Check pitch position error against the public 32-keypoint label set."""
import json
import time
from pathlib import Path

import cv2
import numpy as np

from app.calibration import LANDMARKS, PitchModel, estimate, project


def measure():
    out=Path("outputs/validation/pitch")
    out.mkdir(parents=True,exist_ok=True)
    base=Path("datasets/pitch/data/test")
    files=sorted((base/"images").glob("*.jpg"))
    assert len(files)==28
    model=None
    results={}
    for stretch in [True,False]:
        rows=[]
        for p in files:
            f=out/f"{p.stem}-{int(stretch)}.json"
            if not f.exists():
                if model is None:
                    model=PitchModel()
                model.stretch=stretch
                frame=cv2.imread(str(p))
                start=time.perf_counter()
                raw=model(frame)
                elapsed=time.perf_counter()-start
                item=dict(raw=raw,ms=round(elapsed*1000,1),shape=frame.shape[:2])
                f.write_text(json.dumps(item))
            item=json.loads(f.read_text())
            h,w=item["shape"]
            target=np.array([float(v) for v in (base/"labels"/(p.stem+".txt")).read_text().split()[5:]]).reshape(32,3)
            gt=target[:,2]>0
            true=target[gt,:2]*[w,h]
            est=estimate(item["raw"],(h,w))
            errors=[]
            if est.valid:
                errors=np.linalg.norm(project(est.H,true)-LANDMARKS[gt],axis=1).tolist()
            rows.append(dict(file=p.name,valid=est.valid,confidence=round(est.score,3),ms=item["ms"],
                             err=errors,reason=est.reason,points=est.landmarks))
        e=[x for row in rows for x in row["err"]]
        m=[r["ms"] for r in rows]
        key="stretch" if stretch else "letterbox"
        results[key]=dict(images=len(rows),accepted=sum(row["valid"] for row in rows),
                          projected_landmarks=len(e),median_m=float(np.median(e)) if e else None,
                          p90_m=float(np.percentile(e,90)) if e else None,ms=float(np.median(m)))
        (out/(key+".json")).write_text(json.dumps(rows,indent=2))
        print(key,results[key],flush=True)
    (out/"summary.json").write_text(json.dumps(results,indent=2))


if __name__=="__main__":
    cv2.setNumThreads(1)
    measure()
