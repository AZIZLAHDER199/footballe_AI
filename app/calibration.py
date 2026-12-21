"""Pitch calibration and optical propagation. World convention is left to right, y down."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
import cv2
import numpy as np

from app.detector import resize_input, session

# Roboflow/SoccerPitchConfiguration landmark numbering. Intersection points on the
# penalty arc use its legal circle radius instead of the goal-area width.
ARC = math.sqrt(9.15**2 - 5.5**2)
LEFT = [(0,y) for y in [0,13.84,24.84,43.16,54.16,68]] + [
    (5.5,24.84),(5.5,43.16),(11,34),(16.5,13.84),
    (16.5,34-ARC),(16.5,34+ARC),(16.5,54.16)]
LANDMARKS=np.asarray(LEFT+[(52.5,y) for y in [0,24.85,43.15,68]]
                     +[(105-x,68-y) for x,y in reversed(LEFT)]
                     +[(43.35,34),(61.65,34)],dtype=float)


def project(H, xy):
    points=np.asarray(xy,dtype=np.float64).reshape(-1,2)
    r=points @ H[:2,:2].T+H[:2,2]
    w=points @ H[2,:2]+H[2,2]
    return r / np.where(abs(w)>1e-9,w,np.nan)[:,None]


def spread(points):
    return cv2.contourArea(cv2.convexHull(np.array(points,dtype=np.float32)))


@dataclass
class Calibration:
    H: np.ndarray | None = None
    score: float = 0.
    method: str = "aucune"
    landmarks: int = 0
    error: float | None = None
    reason: str = "Repères insuffisants"
    age: float = 0.

    @property
    def valid(self):
        return self.H is not None and self.score>=.65 and self.age<=1.3 and not self.reason

    def point(self, xy):
        if not self.valid:
            return None
        x,y=project(self.H,[xy])[0]
        if not (-1<=x<=106 and -1<=y<=69):
            return None
        return [round(float(np.clip(x,0,105)),3),round(float(np.clip(y,0,68)),3)]

    def as_dict(self):
        return dict(valid=self.valid,score=round(float(self.score),3),method=self.method,
                    points=self.landmarks,error_m=self.error,reason=self.reason,age_s=round(self.age,3),
                    H=self.H.tolist() if self.valid else None)


def fit(src, dst, shape, method="fixe", strength=1.0):
    """Require independent redundancy. Four clicks alone cannot validate the transform."""
    a,b=np.asarray(src,dtype=float).reshape(-1,2),np.asarray(dst,dtype=float).reshape(-1,2)
    auto=method!="fixe"
    bad=Calibration(method=method,landmarks=len(a))
    if len(a)!=len(b) or len(a)<4 or not np.isfinite([a,b]).all():
        return bad
    height,width=shape[:2]
    if (a<0).any() or (a>[width,height]).any() or (b<0).any() or (b>[105,68]).any():
        bad.reason="Repère hors du terrain ou de l'image"
        return bad
    if len(np.unique(a,axis=0))!=len(a) or len(np.unique(b,axis=0))!=len(a):
        bad.reason="Repère en double"
        return bad
    if spread(a)<.012*width*height or spread(b)<95:
        bad.reason="Repères trop rapprochés ou alignés"
        return bad
    H,mask=cv2.findHomography(a,b,cv2.RANSAC if auto else 0,2.0)
    if H is None or mask is None or not np.isfinite(H).all() or abs(np.linalg.det(H))<1e-12:
        bad.reason="Perspective indéterminée"
        return bad
    mask=mask.ravel().astype(bool)
    n=int(mask.sum())
    if n < (6 if auto else 5) or n < len(a)*.62:
        bad.reason="Ajoutez un repère de contrôle" if not auto else "Repères non concordants"
        return bad
    aa,bb=a[mask],b[mask]
    # Excluding each landmark in turn exposes overfitting and near-collinearity.
    held=[]
    for i in range(n):
        keep=np.arange(n)!=i
        if spread(aa[keep])<.003*width*height or spread(bb[keep])<40:
            continue
        test,_=cv2.findHomography(aa[keep],bb[keep],0)
        if test is None:
            continue
        err=np.linalg.norm(project(test,aa[i])[0]-bb[i])
        if np.isfinite(err):
            held.append(float(err))
    if len(held)<max(4,n-2):
        bad.reason="Contrôle géométrique impossible"
        return bad
    errors=np.linalg.norm(project(H,aa)-bb,axis=1)
    med=float(np.median(held))
    high=float(np.percentile(held,80))
    bad.error=round(med,3)
    if (not np.isfinite(errors).all() or max(errors)>2.7 or med>(1.7 if auto else 1.)
            or high>(3.5 if auto else 2.) or (not auto and max(held)>3)):
        bad.reason="Erreur de contrôle trop élevée"
        return bad
    if auto:
        center=np.mean(aa,axis=0)
        q=project(H,[center,center+[3,0],center+[0,3]])
        if q[1,0]<=q[0,0] or q[2,1]<=q[0,1]:
            bad.reason="Orientation incohérente"
            return bad
    coverage=min(1.,spread(aa)/(height*width*.13),spread(bb)/600.)
    score=.2*(n/len(a))+.18*min(n/9,1)+.22*min(1.,strength)+.17*coverage+.23*max(0,1-med/2.)
    return Calibration(H,score,method,n,round(med,3),"" if score>=.65 else "Qualité trop faible")


def manual(points, shape):
    h,w=shape[:2]
    return fit([[p["u"]*w,p["v"]*h] for p in points],
               [[p["x"],p["y"]] for p in points],shape)


class PitchModel:
    def __init__(self,path="models/pitch.onnx",stretch=False,threads=3,cuda=True):
        self.net=session(path,threads,cuda=cuda)
        self.input=self.net.get_inputs()[0]
        self.stretch=stretch

    def __call__(self,frame):
        blob,(sx,sy,x,y)=resize_input(frame,640,self.input.shape[-2:],self.stretch)
        pred=self.net.run(None,{self.input.name:blob})[0][0]
        if pred.shape[0]==101:
            pred=pred.T
        if pred.shape[1]!=101:
            raise ValueError("Modèle attendu avec 32 points de terrain")
        prediction=pred[pred[:,4].argmax()]
        points=prediction[5:].reshape(32,3).copy()
        points[:,0]=(points[:,0]-x)/sx
        points[:,1]=(points[:,1]-y)/sy
        return {"confidence":float(prediction[4]),"points":points.tolist()}


def estimate(raw,shape,cutoff=.48):
    pts=np.asarray(raw["points"],dtype=float)
    mask=((pts[:,2]>=cutoff)&(pts[:,0]>=0)&(pts[:,0]<=shape[1])&
          (pts[:,1]>=0)&(pts[:,1]<=shape[0]))
    if raw["confidence"]<.22 or mask.sum()<6:
        return Calibration(method="TV",landmarks=int(mask.sum()))
    return fit(pts[mask,:2],LANDMARKS[mask],shape,"TV",float(pts[mask,2].mean()))


def static_features(frame,objects):
    h,w=frame.shape[:2]
    ratio=min(1.,800/w)
    small=cv2.resize(frame,None,fx=ratio,fy=ratio)
    gray=cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
    hsv=cv2.cvtColor(small,cv2.COLOR_BGR2HSV)
    mask=cv2.inRange(hsv,(30,28,26),(98,255,255))
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((11,11),np.uint8))
    mask=cv2.erode(mask,np.ones((5,5),np.uint8))
    for obj in objects:
        x,y,x2,y2=[int(v*ratio) for v in obj["bbox"]]
        cv2.rectangle(mask,(x-3,y-3),(x2+3,y2+3),0,-1)
    return gray,mask,ratio


def flow_transform(prev,curr):
    """Map earlier pixels to current pixels using static grass and painted lines."""
    old,mask,r=prev
    new,newmask,_=curr
    if old.shape!=new.shape:
        return None
    corners=cv2.goodFeaturesToTrack(old,450,.007,6,mask=mask)
    if corners is None or len(corners)<15:
        return None
    nextpts,valid,err=cv2.calcOpticalFlowPyrLK(old,new,corners,None,winSize=(21,21),maxLevel=3)
    ix=np.clip(np.rint(nextpts[:,0,0]).astype(int),0,new.shape[1]-1)
    iy=np.clip(np.rint(nextpts[:,0,1]).astype(int),0,new.shape[0]-1)
    ok=(valid.ravel()>0)&(err.ravel()<18)&(newmask[iy,ix]>0)
    if ok.sum()<12:
        return None
    a,b=corners[ok]/r,nextpts[ok]/r
    trans,keep=cv2.estimateAffinePartial2D(a,b,ransacReprojThreshold=2.5/r)
    if trans is None or keep.sum()<10 or keep.mean()<.4 or not .88<trans[0,0]<1.14:
        return None
    if spread(a[keep.ravel()>0])<.006*old.size/(r*r):
        return None
    return np.vstack((trans,[0.,0.,1.]))


class DynamicPitch:
    def __init__(self):
        self.reset()

    def reset(self):
        self.state=Calibration(method="TV")
        self.previous=None
        self.last_t=None
        self.anchor_t=None

    def update(self,t,frame,objects,raw=None):
        current=static_features(frame,objects)
        prev=self.state
        anchor=estimate(raw,frame.shape) if raw else None
        transform=None
        if prev.valid and self.previous is not None and 0<t-self.last_t<.65:
            transform=flow_transform(self.previous,current)
        predicted=prev.H@np.linalg.inv(transform) if transform is not None else None
        self.previous,self.last_t=current,t
        if anchor is not None:
            if anchor.valid and predicted is not None:
                h,w=frame.shape[:2]
                grid=np.array([[w*x,h*y] for x in [.25,.5,.75] for y in [.35,.6,.8]])
                a,b=project(anchor.H,grid),project(predicted,grid)
                if np.isfinite([a,b]).all() and np.max(np.linalg.norm(a-b,axis=1))<2.5:
                    blended,_=cv2.findHomography(grid,.8*a+.2*b)
                    if blended is not None:
                        anchor.H=blended
            self.state=anchor
            self.anchor_t=t
        elif predicted is not None and self.anchor_t is not None:
            age=t-self.anchor_t
            self.state=Calibration(predicted,prev.score-.035*(age-prev.age),"TV + suivi",
                                   prev.landmarks,prev.error,"" if age<=1.3 else "Repères expirés",age)
        else:
            self.state=Calibration(method="TV",reason="Suivi du terrain perdu")
        return self.state
