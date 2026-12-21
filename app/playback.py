"""One media timeline for the studio and the annotated H.264 exporter."""
from __future__ import annotations

import json
from bisect import bisect_right
from functools import lru_cache
from pathlib import Path

import numpy as np

from app.calibration import Calibration, project

LAYER_LABELS = {
    "names": ("Noms des joueurs", "person_outline"),
    "numbers": ("Numéros de maillot", "tag"),
    "ids": ("Identifiants", "badge"),
    "boxes": ("Rectangles de détection", "crop_free"),
    "ball": ("Ballon", "sports_soccer"),
    "arrows": ("Trajectoire du tir", "north_east"),
    "probability": ("Probabilité de but", "percent"),
    "colors": ("Couleurs des équipes", "palette"),
    "map": ("Minimap", "map"),
    "heat": ("Heatmaps", "local_fire_department"),
    "trails": ("Trajectoires des joueurs", "timeline"),
}
DEFAULT_LAYERS = {k: k not in ("boxes","heat","trails","probability") for k in LAYER_LABELS}
ARROWS = {"green": "#42ff9f", "yellow": "#ffda50", "red": "#ff544e"}
PROJECTION = {"green": "Vers le cadre", "yellow": "Incertain", "red": "Écart ou obstacle"}
ROLE = {"goalkeeper":"Gardien", "referee":"Arbitre", "player":"Joueur"}


def clock(seconds, *, precise=False):
    ticks = max(0, int((seconds or 0)*100+.0001))
    whole, hundredths = divmod(ticks, 100)
    minutes, sec = divmod(whole,60)
    hours, minutes = divmod(minutes,60)
    text = (f"{hours}:" if hours else "") + f"{minutes:02}:{sec:02}"
    return text+f",{hundredths:02}" if precise else text


def band_label(band):
    if not band or not band.get("support"):
        return "Estimation indisponible"
    return f"{band['low']}–{band['high']} %"


def selected(p, params):
    return ((not params.get("player") or params["player"] == p["id"])
            and (not params.get("team") or params["team"] == p["team"]))


def assignment(p, roster):
    """Hide a manually entered identity across every uncertain transition."""
    person = roster.get("players",{}).get(str(p["id"]))
    if person and p.get("safe") and (person.get("segment") or 1) == p.get("segment",1):
        return person
    return {}


def name(p, roster, show):
    linked = assignment(p,roster)
    parts = []
    if show.get("numbers") and linked.get("number"):
        parts.append(linked["number"])
    if show.get("names") and linked.get("name"):
        parts.append(linked["name"])
    if show.get("ids"):
        parts.append("#"+str(p["id"]))
    return "  ".join(parts)


def blank(t,reason="Intervalle sans mesure"):
    return dict(t=t, pause=True, reason=reason, people=[], ball=None, shape={},
                cal=Calibration(reason=reason).as_dict())


def interpolate(row, upcoming, t):
    """Only blend observations inside the same stable identity segment."""
    if (not upcoming or row["pause"] or upcoming["pause"] or
            row.get("epoch") != upcoming.get("epoch") or
            not row["t"] < t < upcoming["t"] or upcoming["t"]-row["t"] > .6):
        return row
    fraction = (t-row["t"])/(upcoming["t"]-row["t"])
    following = {p["id"]:p for p in upcoming["people"] if p.get("safe")}
    people = []
    for p in row["people"]:
        nxt = following.get(p["id"])
        if nxt and nxt.get("segment")==p.get("segment") and nxt["class"]==p["class"]:
            values = {}
            for field in ("bbox","world"):
                if p.get(field) and nxt.get(field):
                    values[field] = [a+(b-a)*fraction for a,b in zip(p[field],nxt[field])]
            p = dict(p,**values)
        people.append(p)
    return dict(row, people=people)


def recent_event(history, current, t, max_age=1.15):
    """Keep a short, camera-corrected direction cue following an observed shot."""
    if not current or current.get("pause"):
        return
    for row in reversed(history):
        if row["t"] > t+.001:
            continue
        if row["pause"] or t-row["t"] > max_age or row.get("epoch") != current.get("epoch"):
            break
        event = row.get("event")
        if event is None:
            ball = row.get("ball")
            if not ball or not ball.get("shot"):
                continue
            event = {"t":row["t"],**ball}
        if not 0 <= t-event["t"] < max_age:
            continue
        shot = event["shot"]
        start = shot.get("start",event["xy"])
        end = shot["end"]
        h0 = event.get("H") or row["cal"].get("H")
        h1 = current["cal"].get("H")
        if h0 and h1 and h0 != h1:
            try:
                pts = project(np.linalg.solve(np.asarray(h1),np.asarray(h0)), [start,end])
            except np.linalg.LinAlgError:
                return
            if not np.isfinite(pts).all():
                return
            start,end = pts.tolist()
        return {**shot,"start":start,"end":end,"t":event["t"]}


class Recording:
    """A bounded cache of ten-second pages with no look-ahead over missing data."""
    def __init__(self, src, summary):
        self.src = Path(src)
        self.summary = summary
        self.chunk = -1
        self.records = []
        self.time = []
        self.load = lru_cache(maxsize=4)(self._load)
        self.max_gap = (.6 if summary.get("mode")=="simulation"
                        else max(.52,1.6/(summary.get("detection_fps") or 5)))

    def _load(self, index):
        path = self.src/f"sample-{index}.json"
        if path.is_file():
            return json.loads(path.read_text(encoding="utf8"))
        return []

    def locate(self, t):
        count = self.summary["chunk_count"]
        chunk = min(count-1,max(0,int(t//10)))
        if self.chunk != chunk:
            self.records = [r for index in range(max(0,chunk-1),min(count,chunk+2))
                            for r in self.load(index)]
            self.time = [r["t"] for r in self.records]
            self.chunk = chunk
        return bisect_right(self.time,t+.00001)-1

    def at(self,t):
        index = self.locate(t)
        if index<0 or t-self.time[index] > self.max_gap:
            return blank(t),None
        other = self.records[index+1] if index+1<len(self.time) else None
        return self.records[index],other

    def snapshot(self, t):
        base,other = self.at(t)
        if base["pause"]:
            return base, []
        now = interpolate(base,other,t)
        first = bisect_right(self.time,t-10.)
        end = bisect_right(self.time,t+.00001)
        history = self.records[first:end]
        # A row can include measurements on interim camera frames. Keep their
        # original PTS during replay, including when the detector frame is later.
        if self.summary.get("mode") == "simulation":
            observations = [b for row in (base,other) if row and row["epoch"]==base["epoch"]
                            for b in row.get("observations",[]) if 0 <= t-b["t"] < .1]
            if observations:
                ball = max(observations,key=lambda b:b["t"])
                now = dict(now,ball=ball)
            elif t-base["t"] > .21:
                now = dict(now,ball=None)
        return now, history


def review_line(frame, selected_id, target, manual):
    """Project a discretionary pitch line or two manual points for video review."""
    if not frame["cal"]["valid"]:
        return manual if len(manual)==2 else []
    if target is None:
        point = next((p.get("world") for p in frame["people"] if p["id"]==selected_id),None)
        point = point or (frame.get("ball") or {}).get("world")
        if not point:
            return []
        target = point[0]
    H = np.asarray(frame["cal"]["H"])
    try:
        coords = project(np.linalg.inv(H),[(target,0),(target,68)])
    except np.linalg.LinAlgError:
        return []
    return coords.tolist() if np.isfinite(coords).all() else []


def player_at(people, x, y):
    """Prefer the centre of the smallest overlapping track when clicking."""
    choices = []
    for p in people:
        a,b,c,d = p["bbox"]
        pad = max(4,(d-b)*.14)
        if a-pad<=x<=c+pad and b-pad<=y<=d+pad:
            choices.append(((x-(a+c)/2)**2+(y-(b+d)/2)**2,p["id"]))
    return min(choices)[1] if choices else None
