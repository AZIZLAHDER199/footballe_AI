"""A configurable, local broadcaster profile shared by live and offline modes."""
import json
from pathlib import Path

from new_functions.shot_filter import classify_frame


class FrameGate:
    def __init__(self,tv=True,config=Path("models/broadcast.json")):
        self.options=json.loads(config.read_text(encoding="utf8")) if config.is_file() else {"min_pitch_fraction":.25}
        self.hold=float(self.options.pop("hold_seconds",5.5))
        if not tv:self.options["check_var_banner"]=False
        self.until=-1.

    def classify(self,frame,t,boxes=None):
        gate=classify_frame(frame,boxes,**self.options)
        if gate.get("top_banner"):
            self.until=max(self.until,t+self.hold)
        if t<=self.until:
            gate["label"]="replay_or_closeup"
            gate["var_banner_hold"]=True
            if not gate["var_banner_detected"]:gate["reason"]="banner_hold"
        return gate
