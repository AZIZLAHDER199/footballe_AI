"""Durable replay and analytics from live measurements.

Only the writer thread appends to the log. Finalisation pages the results by
video time and is restartable. Recovery reads observations, never the detector.
The simulation engine does not open this log for reading.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
import json
import math
from pathlib import Path
from statistics import median
from types import SimpleNamespace
from uuid import uuid4

from app.analysis import save
from app.runtime import lease
from app.tactics import Timeline


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf8"))


class LiveJournal:
    def __init__(self, root: Path, meta: dict, roster: dict):
        self.key = uuid4().hex[:12]
        self.folder = root / self.key
        self.folder.mkdir()
        self.lock = lease(self.folder)
        if not self.lock.__enter__():
            raise OSError("Enregistrement déjà ouvert")
        self.closed = False
        try:
            label = "Campus · " + datetime.now().strftime("%d/%m · %Hh%M")
            save(self.folder/"config.json", dict(kind="simulation",mode="panorama",
                                                label=label,media=meta))
            save(self.folder/"roster.json",roster)
            save(self.folder/"status.json",dict(state="running",message="Simulation Live",progress=0))
            self.handle = (self.folder/"live.ndjson").open("xb")
        except BaseException:
            self.release()
            raise

    def append(self, row):
        data = json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",",":"))
        self.handle.write(data.encode("utf8") + b"\n")
        # Flush complete lines so a hard interruption only risks the last sample.
        self.handle.flush()

    def release(self):
        if not self.closed:
            self.closed = True
            if hasattr(self, "handle"):
                self.handle.close()
            self.lock.__exit__(None,None,None)

    def finish(self, stats, error=None):
        if self.closed:
            return
        try:
            self.handle.close()
            save(self.folder/"performance.json",dict(**stats,error=error))
            return archive(self.folder)
        except Exception as exc:
            save(self.folder/"status.json",dict(state="error",progress=0,message=str(exc)[:180]))
            raise
        finally:
            self.release()


def scan(handle, fps, count):
    """Index observations without holding a full game's tracks in memory.

    A jump in the media timeline starts a new epoch. Replace the revisited
    interval with measurements from its latest pass, without mixing identities.
    """
    entries = {}
    start = previous = epoch = None
    while True:
        offset = handle.tell()
        line = handle.readline()
        if not line or not line.endswith(b"\n"):
            break
        row = json.loads(line)
        index = round(row["t"]*fps)
        if index >= count or index < 0:
            raise ValueError("Horodatage hors de la vidéo")
        if epoch != row["epoch"] or (previous is not None and index < previous):
            start = index
            epoch = row["epoch"]
        elif index > previous:
            for position in range(previous+1,index):
                entries.pop(position,None)
        entries[index] = (offset,epoch,start)
        previous = index
    return entries


class Aggregates:
    """Keep exposure times, disappearance intervals and team switches separate."""
    def __init__(self):
        self.timeline = Timeline()
        self.players = defaultdict(lambda:dict(seconds=0.,metres=0.,valid_s=0.,zones=[0]*12))
        self.previous = {}
        self.counts = Counter()
        self.balls = Counter()
        self.total_people = []
        self.switches = Counter()
        self.main = self.valid = self.paused = self.ball_frames = 0
        self.active = self.loss = self.longest = 0.
        self.events = []
        self.previous_epoch = None
        self.last_t = None
        self.model = self.provider = ""

    def add(self, row, dt, positions):
        t = row["t"]
        self.model, self.provider = row["model"], row["provider"]
        if self.previous_epoch != row["epoch"] or self.last_t is None or t-self.last_t>.6 or row["pause"]:
            self.loss = 0
            self.previous.clear()
        self.previous_epoch, self.last_t = row["epoch"], t
        if row["pause"]:
            self.paused += 1
            return
        self.active += dt
        self.main += 1
        cal = SimpleNamespace(**row["cal"])
        self.valid += int(cal.valid)
        people = row["people"]
        self.total_people.append(sum(p["class"] in ("player","goalkeeper") for p in people))
        current = {}
        for p in people:
            key = p["id"]
            self.counts[key] += 1
            data = self.players[key]
            data["seconds"] += dt
            world = p.get("world")
            if world:
                x,y = world
                data["zones"][min(int(y*3/68),2)*4+min(int(x*4/105),3)] += 1
            before = self.previous.get(key)
            if before:
                last, old = before
                for field in ("team","raw_team"):
                    if old.get(field) and p.get(field) and old[field] != p[field]:
                        self.switches[field] += 1
                if (world and old.get("world") and p["segment"] == old["segment"]
                        and p["class"] == old["class"] and 0 < t-last < .6):
                    delta = math.dist(world,old["world"])
                    if delta <= 12*(t-last):
                        data["metres"] += delta
                        data["valid_s"] += t-last
            current[key] = t,p
            positions.writerow([round(t,4),key,p["team"],p["class"],*(world or ["",""]),
                                p.get("speed"),int(p["safe"]),p["segment"]])
        self.previous = current
        ball = row.get("ball")
        observed = row.get("observations",[])
        if not observed and ball and not ball.get("predicted"):
            observed = [dict(t=t,**ball)]
        for point in observed:
            self.balls[point.get("source","YOLO")] += 1
        # Coverage per detector frame excludes projections and interim samples.
        if ball and not ball.get("predicted"):
            self.ball_frames += 1
        self.loss = 0 if observed else self.loss + dt
        self.longest = max(self.loss,self.longest)
        self.timeline.add(t,dt,cal,people,ball,row["shape"])
        event = row.get("event")
        if event and (not self.events or event["t"]-self.events[-1]["t"]>=1.2):
            self.events.append(event)

    def summary(self, media, perf, chunks):
        n = max(self.main,1)
        for metrics in self.players.values():
            for field in ("seconds","metres","valid_s"):
                metrics[field] = round(metrics[field],3)
        result = dict(schema=3, mode="simulation", duration_s=media["frames"]/media["fps"],
                      source_credit=media.get("credit",""), source_url=media.get("url",""),
                      fps=media["fps"], width=media["width"], height=media["height"],
                      frames=media["frames"], chunk_count=chunks, model=self.model,provider=self.provider,
                      active_s=round(self.active,2), longest_loss=round(self.longest,2),
                      main=self.main, calibrated=self.valid, paused=self.paused,
                      players=self.players, number_of_tracks=len(self.players), manual=[],
                      median_track_length=median(self.counts.values()) if self.counts else None,
                      players_per_main_frame={"average":round(sum(self.total_people)/n,3)},
                      ball_percent_sampled_frames=round(100*self.ball_frames/n,2),
                      observations=dict(self.balls), shots=self.events,
                      shot_times=[round(e["t"],3) for e in self.events],
                      raw_team_label_changes=self.switches["raw_team"],
                      team_switches_after_majority_vote=self.switches["team"],
                      performance=perf,detection_fps=perf.get("mean_fps"),
                      processing_time_s=perf.get("elapsed_s"))
        result.update(self.timeline.finish(result))
        return result


def archive(folder: Path):
    """Create a replay from this session's real observations, including sparse seeks."""
    cfg = read(folder/"config.json")
    if cfg.get("kind") != "simulation":
        raise ValueError("Ce dossier ne contient aucune simulation.")
    media = cfg["media"]
    statsfile = folder/"performance.json"
    perf = read(statsfile) if statsfile.is_file() else {"error":"Session interrompue"}
    count,fps = media["frames"],media["fps"]
    metrics = Aggregates()
    chunks = math.ceil(count/fps/10)
    save(folder/"status.json",dict(state="running",message="Indexation du replay",progress=.98))
    with (folder/"live.ndjson").open("rb") as log:
        offsets = scan(log,fps,count)
        order = sorted(offsets)
        if not order:
            raise ValueError("Aucune image analysée dans cette session.")
        deltas = [(b-a)/fps for a,b in zip(order,order[1:])
                  if b-a<=fps*.6 and offsets[a][1] == offsets[b][1]]
        nominal = median(deltas) if deltas else 1/fps
        fields = ["frame","track_id","team","class","confidence","x1","y1","x2","y2"]
        with (folder/"positions.csv").open("w",newline="",encoding="utf8") as pf, \
                (folder/"tracks.csv").open("w",newline="",encoding="utf8") as tf, \
                (folder/"observations.csv").open("w",newline="",encoding="utf8") as bf:
            positions,tracks,observations = csv.writer(pf),csv.writer(tf),csv.writer(bf)
            positions.writerow(["time_s","track_id","team","class","x_m","y_m","speed_m_s",
                                "identity_continuous","segment"])
            tracks.writerow(fields+["detected_class","provisional_role","segment"])
            observations.writerow(["time_s","source","x_px","y_px","x_m","y_m",
                                   "yolo_confidence","motion_quality","shot_signal"])
            chunk = 0
            page = []
            for i,index in enumerate(order):
                log.seek(offsets[index][0])
                row = json.loads(log.readline())
                t = row["t"]
                while chunk < int(t//10):
                    save(folder/f"sample-{chunk}.json",page)
                    chunk += 1
                    page = []
                dt = nominal
                if i+1<len(order):
                    nxt = order[i+1]
                    gap = (nxt-index)/fps
                    dt = gap if gap <= .6 and offsets[nxt][1]==row["epoch"] else min(gap,nominal)
                dt = min(dt,(count-index)/fps)
                for p in row["people"]:
                    tracks.writerow([index,p["id"],p["team"],p["class"],p["confidence"],*p["bbox"],
                                     p.get("detected_class",p["class"]),int(p.get("provisional_role",False)),
                                     p["segment"]])
                for b in row.get("observations",[]):
                    observations.writerow([b["t"],b["source"],*b["xy"],*(b["world"] or ["",""]),
                                           b["confidence"] if b["source"]=="YOLO" else "",
                                           b.get("motion_quality",""),int("shot" in b)])
                metrics.add(row,dt,positions)
                page.append({k:row[k] for k in ("t","epoch","people","pause","reason","shape","cal",
                                               "ball","event","observations") if k in row})
            for j in range(chunk,chunks):
                save(folder/f"sample-{j}.json",page)
                page=[]
    summary = metrics.summary(media,perf,chunks)
    save(folder/"stats.json",{k:v for k,v in summary.items() if k not in ("players","timeline","heat","zones")})
    save(folder/"summary.json",summary)
    save(folder/"status.json",dict(state="done",message="Replay disponible",progress=1))
    return summary


def recover(folder):
    with lease(folder) as acquired:
        if not acquired:
            raise RuntimeError("La session est encore ouverte.")
        if (folder/"summary.json").exists():
            return read(folder/"summary.json")
        return archive(folder)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session",type=Path)
    data = recover(parser.parse_args().session.resolve())
    print(data["active_s"],"s analysées ·",len(data["shot_times"]),"signaux")
