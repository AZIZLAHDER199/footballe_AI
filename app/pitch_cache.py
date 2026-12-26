import cv2,json
from pathlib import Path
from app.calibration import PitchModel,estimate
from app.checkpoint import digest

def generate(src,folder,model=None,notify=None,step=5,cuda=True):
    cap=cv2.VideoCapture(str(src))
    fps=cap.get(5)
    if fps<=0: raise ValueError("Vidéo illisible")
    limit=int(cap.get(7))
    path=Path(folder)/"pitch"
    path.mkdir(parents=True,exist_ok=True)
    index=0
    second=0
    try:
        while cap.grab():
            if index==round(second*fps/step)*step:
                dst=path/f"{index}.json"
                if not dst.exists():
                    if model is None: model=PitchModel(stretch=False,threads=2,cuda=cuda)
                    ok,im=cap.retrieve()
                    if not ok: raise ValueError("Image illisible")
                    raw=model(im)
                    tmp=dst.with_suffix('.tmp')
                    tmp.write_text(json.dumps(raw))
                    tmp.replace(dst)
                    c=estimate(raw,im.shape)
                    print(index,c.valid,c.error,flush=True)
                if notify: notify(index/max(limit,1))
                second+=1
            index+=1
    finally: cap.release()
    return model

if __name__=="__main__":
    cv2.setNumThreads(1)
    model=None
    for key,src in [('clean','sample/sample_30s.mp4'),('tv','sample/tv_botola_0-30.mp4')]:
        model=generate(src,'outputs/studio/'+key,model)
