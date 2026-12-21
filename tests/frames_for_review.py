"""Extract unlabelled source frames for visual scoring without displaying predicted identities."""
import cv2
from pathlib import Path
import numpy as np

ROOT=Path("outputs/validation/manual")
ROOT.mkdir(parents=True,exist_ok=True)
cv2.setNumThreads(1)


def extract(key,source,numbers,width=960):
    cap=cv2.VideoCapture(str(source))
    for n in numbers:
        dest=ROOT/f"{key}-{n}.jpg"
        if not dest.exists():
            cap.set(cv2.CAP_PROP_POS_FRAMES,n)
            ok,im=cap.read()
            if not ok:raise ValueError(f"Missing frame {n}")
            im=cv2.resize(im,(width,round(im.shape[0]*width/im.shape[1])))
            cv2.imwrite(str(dest),im,[cv2.IMWRITE_JPEG_QUALITY,97])
    cap.release()


def sheet(source,name,seconds):
    cap=cv2.VideoCapture(str(source))
    rate=cap.get(5)
    frames=[]
    for k in seconds:
        cap.set(cv2.CAP_PROP_POS_FRAMES,round(k*rate))
        ok,im=cap.read()
        if not ok:break
        im=cv2.resize(im,(352,198))
        cv2.rectangle(im,(0,0),(57,22),(0,0,0),-1)
        cv2.putText(im,str(k),(4,17),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
        frames.append(im)
    cap.release()
    while len(frames)%4:frames.append(np.zeros_like(frames[0]))
    cv2.imwrite(str(ROOT/f'{name}.jpg'),np.vstack([np.hstack(frames[i:i+4]) for i in range(0,len(frames),4)]))


if __name__=='__main__':
    extract("clean","sample/sample_30s.mp4",[25,50,75,100,125,150])
    extract("tv","sample/tv_botola_0-30.mp4",[90,115,140,165,190,215])
    sheet("sample/tv_botola_0-30.mp4","broadcast-cuts",[.5+i for i in range(30)])
    for k in (0,40,80):sheet('sample/broadcast_120s.mp4',f'broadcast-{k}',range(k,k+40,2))
