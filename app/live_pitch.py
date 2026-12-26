"""Non-blocking TV calibration with a single outstanding anchor and flow-based alignment."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from app.calibration import Calibration,PitchModel,static_features,flow_transform,estimate


class LivePitch:
    def __init__(self,model=None):
        self.model=model
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix="pitch")
        self.pending=None
        self.disabled=model is None and not Path("models/pitch.onnx").is_file()
        self.closed=False
        self.next_anchor=0
        self.reset()

    def reset(self):
        self.prior=None
        self.anchor_time=None
        self.pending_source=None
        self.from_anchor=None
        self.previous_time=None
        self.cal=Calibration(method="TV",reason="Recherche des repères")

    def _anchor(self,frame):
        if self.model is None:
            self.model=PitchModel(threads=2)
        return estimate(self.model(frame),frame.shape)

    def update(self,t,frame,objects):
        if self.disabled or self.closed:return Calibration(reason="Modèle du terrain indisponible")
        now=static_features(frame,objects)
        step=None
        if self.prior is not None and 0<t-self.previous_time<.65:
            step=flow_transform(self.prior,now)
        self.previous_time=t
        self.prior=now
        if step is None:
            self.from_anchor=None
            self.cal=Calibration(method="TV",reason="Repères TV insuffisants")
        else:
            if self.from_anchor is not None:self.from_anchor=step@self.from_anchor
            if self.cal.valid:
                self.cal.H=self.cal.H@np.linalg.inv(step)
                self.cal.age=t-self.anchor_time
                if self.cal.age>1.3:self.cal.reason="Repères TV expirés"
        if self.pending is not None and self.pending.done():
            try:
                anchor=self.pending.result()
            except Exception:
                self.disabled=True
                return Calibration(reason="Erreur du modèle du terrain")
            self.pending=None
            if self.pending_source is not None and t-self.pending_source>1.3:
                self.next_anchor=t+3
                self.cal=Calibration(method="TV",reason="Repères TV trop anciens")
            elif self.from_anchor is not None and anchor.valid:
                self.anchor_time=self.pending_source
                anchor.H=anchor.H@np.linalg.inv(self.from_anchor)
                anchor.age=t-self.anchor_time
                anchor.score=max(0.,anchor.score-.04*anchor.age)
                anchor.method="TV + suivi"
                self.cal=anchor
            self.from_anchor=None
        if not self.closed and self.pending is None and t>=self.next_anchor:
            self.pending=self.pool.submit(self._anchor,frame.copy())
            self.pending_source=t
            self.from_anchor=np.eye(3)
            self.next_anchor=t+1
        return self.cal

    def close(self):
        self.closed=True
        self.pool.shutdown(wait=False,cancel_futures=True)
