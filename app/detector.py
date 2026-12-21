"""Single-frame inference shared by offline, live and evaluation paths."""
from __future__ import annotations

import ast
import math
from pathlib import Path

import cv2
import numpy as np

LABELS = ("ball", "goalkeeper", "player", "referee")


def resize_input(frame, size, shape=None, stretch=False, stride=32):
    """Return CHW RGB float32 plus an exact inverse resize mapping."""
    h, w = frame.shape[:2]
    fixed = shape and all(isinstance(i, int) for i in shape)
    th, tw = shape if fixed else (size, size)
    scale = min(tw/w, th/h)
    rw, rh = (tw, th) if stretch else (max(1, round(w*scale)), max(1, round(h*scale)))
    if not fixed:
        tw, th = (int(math.ceil(i/stride))*stride for i in (rw, rh))
    x, y = (tw-rw)//2, (th-rh)//2
    resized = cv2.resize(frame, (rw, rh))
    padded = cv2.copyMakeBorder(resized,y,th-rh-y,x,tw-rw-x,cv2.BORDER_CONSTANT,value=(114,114,114))
    blob = cv2.dnn.blobFromImage(padded,1/255.,swapRB=True)
    return blob, (rw/w, rh/h, x, y)


def session(path, threads=3, cuda=True):
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.add_session_config_entry("session.intra_op.allow_spinning","0")
    options.add_session_config_entry("session.inter_op.allow_spinning","0")
    providers = ["CPUExecutionProvider"]
    if cuda and "CUDAExecutionProvider" in ort.get_available_providers():
        providers.insert(0,"CUDAExecutionProvider")
    return ort.InferenceSession(str(path),sess_options=options,providers=providers)


def decode(output, mapping, frame_shape, labels, threshold, ball_threshold, iou=0.5):
    """NMS per class for YOLOv8/11 [B,4+C,N] or YOLOv5 [B,N,5+C]."""
    data = np.asarray(output[0])
    nc = len(labels)
    if data.ndim != 2:
        raise ValueError(f"Unexpected detector output {data.shape}")
    if data.shape[0] in (4+nc,5+nc) and data.shape[1] > 5+nc:
        data=data.T
    if data.shape[1] not in (4+nc,5+nc):
        raise ValueError(f"Unknown detection layout {data.shape} for {nc} classes")
    probs=data[:,-nc:]
    if data.shape[1] == nc+5:
        probs=probs * data[:,4:5]
    best=probs.argmax(1)
    conf=probs[np.arange(len(best)),best]
    h,w=frame_shape[:2]
    sx,sy,px,py=mapping
    items=[]
    for k,label in enumerate(labels):
        if label not in LABELS:
            continue
        cutoff=ball_threshold if label=="ball" else threshold
        idx=np.flatnonzero((best==k)&(conf>=cutoff))
        if not len(idx):
            continue
        rects=data[idx,:4].astype(np.float32)
        rects[:,:2] -= rects[:,2:4]/2
        keep=cv2.dnn.NMSBoxes(rects.tolist(),conf[idx].tolist(),max(0.,cutoff-1e-6),iou)
        for j in np.asarray(keep,dtype=int).reshape(-1)[:100]:
            x,y,r,b=map(float,rects[j])
            l=max(0.,(x-px)/sx)
            t=max(0.,(y-py)/sy)
            r=min(float(w),(x+r-px)/sx)
            b=min(float(h),(y+b-py)/sy)
            if r-l >= 1 and b-t >= 1:
                items.append({"bbox":[l,t,r,b],"confidence":float(conf[idx[j]]),"class":label})
    return sorted(items,key=lambda i:-i["confidence"])


class Detector:
    def __init__(self, path, size=640, threshold=.25, ball_threshold=None, threads=3,
                 cuda=True, labels=LABELS):
        if not Path(path).is_file():
            raise FileNotFoundError(path)
        self.path=str(path)
        self.size=size
        self.threshold=threshold
        self.ball_threshold=threshold if ball_threshold is None else ball_threshold
        self.net=None
        if self.path.lower().endswith(".onnx"):
            self.net=session(path,threads,cuda)
            self.provider=self.net.get_providers()[0]
            self.input=self.net.get_inputs()[0]
            meta=self.net.get_modelmeta().custom_metadata_map
            self.stride=int(meta.get("stride",32))
            names=meta.get("names")
            names=ast.literal_eval(names) if names else labels
            self.labels=tuple(names[i] for i in range(len(names)))
        else:
            import torch
            from ultralytics import YOLO
            torch.set_num_threads(threads)
            self.pt=YOLO(self.path,task="detect")
            self.provider="cuda:0" if cuda and torch.cuda.is_available() else "cpu"
            self.labels=tuple(self.pt.names[i] for i in range(len(self.pt.names)))
        self.generic = "person" in self.labels and "sports ball" in self.labels
        self.labels=tuple({"person":"player","sports ball":"ball"}.get(label,label).lower() for label in self.labels)
        if not set(self.labels).intersection(LABELS):
            raise ValueError("Le modèle ne contient aucune classe compatible.")

    def __call__(self, frame):
        if self.net is not None:
            blob,mapping=resize_input(frame,self.size,self.input.shape[-2:],stride=self.stride)
            if self.input.type=="tensor(float16)":
                blob=blob.astype(np.float16)
            out=self.net.run(None,{self.input.name:blob})[0]
            return decode(out,mapping,frame.shape,self.labels,self.threshold,self.ball_threshold)
        result=self.pt.predict(frame,imgsz=self.size,conf=min(self.threshold,self.ball_threshold),
                               device=self.provider,verbose=False)[0]
        return [{"bbox":list(map(float,row[:4])),"confidence":float(row[4]),"class":self.labels[int(row[5])]}
                for row in result.boxes.data.cpu().numpy() if self.labels[int(row[5])] in LABELS
                and row[4]>=(self.ball_threshold if self.labels[int(row[5])]=="ball" else self.threshold)]
