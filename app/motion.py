"""Recover camera pans from repeated displacement votes and align the background."""
import cv2
import numpy as np
from scipy.spatial.distance import cdist


def pan_seed(previous, objects, width):
    """Coarse displacement, estimated without knowing any of the current IDs.

    On a fast pan LK alone often locks to a row of repeated seats or the TV
    clock. Find a translation supported by different bodies of plausible size
    and kit. The final transform still has to explain the image observations.
    """
    if len(previous)<5 or len(objects)<5:
        return None
    previous=sorted(previous,key=lambda s:-s.height)[:40]
    objects=sorted(objects,key=lambda o:-o["confidence"])[:40]
    boxes=np.asarray([o["bbox"] for o in objects],float)
    xy=(boxes[:,2:]+boxes[:,:2])*.5
    old=np.asarray([s.xy+s.velocity*.6 for s in previous])
    heights=np.asarray([s.height for s in previous])
    sizes=(boxes[:,3]-boxes[:,1])/heights[:,None]
    colours=cdist(np.asarray([s.shirt for s in previous]),np.asarray([o["shirt"] for o in objects]))
    changes=xy[None]-old[:,None]
    ok=((sizes>.62)&(sizes<1.58)&(colours<44)&(abs(changes[:,:,1])<width*.1)&
        (abs(changes[:,:,0])<width*.32))
    i,j=np.nonzero(ok)
    if len(i)<5:return None
    deltas=changes[i,j]
    radius=np.clip(np.median(heights)*.58,width*.011,width*.04)
    # A dense crowd cannot cast several votes for the same player.
    votes=np.zeros((len(i),len(old)),dtype=np.float32)
    rank=np.maximum(0.,1-cdist(deltas,deltas)/radius)
    rank*=np.exp(-colours[i,j]/75-abs(np.log(sizes[i,j])))
    np.maximum.at(votes,(slice(None),i),rank.astype(np.float32))
    k=votes.sum(axis=1).argmax()
    good=rank[k]>.13
    support=min(len(set(i[good])),len(set(j[good])))
    if support<max(4,min(len(xy),len(old))*.32):return None
    return np.median(deltas[good],axis=0)


def estimate_motion(old,gray,ratio,seed=None):
    if old is None or gray.shape!=old.shape:return None
    pan=seed is not None and np.linalg.norm(seed)*ratio>9
    coarse=np.array([[1.,0.,seed[0]],[0.,1.,seed[1]]]) if pan else None
    pts=cv2.goodFeaturesToTrack(old,400,.01,10)
    if pts is None or len(pts)<12:return coarse
    # Retain the small-motion estimator unless there is consensus for a pan.
    original=pts.copy()
    if pan:
        initial=np.asarray(pts+seed*ratio,dtype=np.float32)
        new,valid,error=cv2.calcOpticalFlowPyrLK(old,gray,original,initial,
            winSize=(23,23),maxLevel=2,flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    else:
        new,valid,error=cv2.calcOpticalFlowPyrLK(old,gray,pts,None)
    good=valid.ravel().astype(bool)
    if pan:
        good&=np.linalg.norm((new-pts).reshape(-1,2)-seed*ratio,axis=1)<max(32,gray.shape[1]*.06)
        good&=error.ravel()<32
    if good.sum()>=12:
        affine,mask=cv2.estimateAffinePartial2D(pts[good]/ratio,new[good]/ratio,
                                              ransacReprojThreshold=4/ratio)
        if affine is not None and mask.sum()>=10 and .85<affine[0,0]<1.15:
            if not pan:return affine
            center=np.asarray([gray.shape[1]/2,gray.shape[0]/2])/ratio
            movement=affine[:,:2]@center+affine[:,2]-center
            if np.linalg.norm(movement-seed)*ratio<20:return affine
    return coarse
