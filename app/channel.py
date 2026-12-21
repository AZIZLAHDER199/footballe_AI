"""Bind a single tab's presentation clock to Python playback and live inference."""
from __future__ import annotations

import asyncio
import json
import math
import secrets
import struct
import time
from collections import deque

from fastapi import WebSocket, WebSocketDisconnect

from app.graphics import histories, pitch_svg, video_svg
from app.playback import DEFAULT_LAYERS, Recording, recent_event
from app.realtime import advance_people

# The token is private to one NiceGUI client. Never share display state or
# external camera frames across tabs.
channels = {}


class Channel:
    def __init__(self, api):
        self.api = api
        self.token = secrets.token_urlsafe(24)
        self.generation = 0
        self.socket = None
        self.ready = asyncio.Event()
        self.dirty = asyncio.Event()
        self.show = DEFAULT_LAYERS.copy()
        self.filters = {"team":None,"player":None}
        self.roster = api.Roster().model_dump()
        self.marks = []
        self.manual_line = []
        self.review = self.review_x = None
        self.playback = None
        self.session = None
        self.source = None
        self.key = None
        self.summary = {}
        self.on_point = None
        self.sample_listener = getattr(api,"on_paint",None)
        self.error = ""
        self.prepare()
        channels[self.token] = self

    def prepare(self):
        self.generation += 1
        self.current = self.event = None
        self.t = self.duration = 0.
        self.width,self.height = 1280,720
        self.playing = self.ended = self.seeking = False
        self.filters = {"team":None,"player":None}
        self.review = self.review_x = None
        self.manual_line = []
        self.marks = []
        self.ticks = deque(maxlen=100)
        self.presented = self.skipped = 0
        self.last_serial = -1
        self.waiting = {}
        self.error = ""
        self.dirty.set()

    def select(self,key):
        data = self.api.info(key)
        if not data.get("summary"):
            raise ValueError("Cette analyse est encore en cours.")
        self.prepare()
        self.key = key
        self.source = None
        self.summary = data["summary"]
        self.roster = data["roster"]
        self.playback = Recording(self.api.job(key), self.summary)
        self.width,self.height = self.summary["width"],self.summary["height"]
        self.duration = self.summary["duration_s"]
        self.current,_ = self.playback.snapshot(0.)
        return data

    def activate(self, session, source, roster):
        self.prepare()
        self.playback = None
        self.summary = {}
        self.roster = roster
        self.source = source
        self.session = session
        if session.camera:
            self.width = session.camera.rig.width
            self.height = session.camera.rig.rows
            self.duration = len(session.camera.angles)/session.camera.fps

    @property
    def camera(self):
        return self.source in ("camera","window","network")

    @property
    def input_fps(self):
        if not self.playing or len(self.ticks)<2 or time.perf_counter()-self.ticks[-1]>.9:
            return 0.
        elapsed = self.ticks[-1]-self.ticks[0]
        return (len(self.ticks)-1)/max(.01,elapsed)

    def tick(self, data, jpeg=None):
        if data.get("g")!=self.generation:
            return
        if "error" in data:
            self.error = str(data["error"])[:180]
            return
        if "ack" in data:
            self.acknowledge(data["ack"],data["delay"])
            return
        if "point" in data:
            x,y = data["point"]
            if self.on_point and 0<=x<=1 and 0<=y<=1:
                self.on_point(x,y)
            self.dirty.set()
            return
        if "state" in data:
            self.playing = data["state"]=="playing"
            self.ended = data["state"]=="ended"
            self.seeking = data["state"]=="seeking"
            if self.seeking:
                self.current=None
            self.dirty.set()
            return
        stamp = float(data["s"])
        t = float(data["t"])
        if not math.isfinite(stamp+t) or not 0<=t<=172800:
            raise ValueError("Temps média invalide")
        if bool(jpeg)!=self.camera:
            return
        self.width,self.height = int(data["w"]),int(data["h"])
        if not (1<=self.width<=16384 and 1<=self.height<=16384):
            raise ValueError("Taille vidéo invalide")
        if data.get("d") and math.isfinite(data["d"]):
            self.duration = data["d"]
        if data.get("present",True):
            now = time.perf_counter()
            self.ticks.append(now)
            while self.ticks and now-self.ticks[0]>2:
                self.ticks.popleft()
            self.presented += 1
        self.skipped = int(data.get("lost",0))
        self.t = t
        self.playing = bool(data["play"])
        self.seeking = False
        if self.session:
            self.session.offer(t,stamp,jpeg,discontinuity=bool(data.get("jump")))
        self.dirty.set()

    def acknowledge(self, serial, delay):
        # The browser measures presentation and paint against the same clock.
        # One acknowledgement per fresh result, never for tracking-only redraws.
        row = self.waiting.pop(serial,None)
        if not row or not self.session or not self.session.stats.ack(serial,delay):
            return
        if self.sample_listener:
            self.sample_listener(self,row,delay)

    def snapshot(self):
        if self.session is None:
            return self.playback.snapshot(self.t) if self.playback else (None,[])
        engine = self.session
        row = engine.latest
        if not row or row["epoch"]!=engine.epoch:
            return None,[]
        elapsed = self.t-row["t"]
        if elapsed < -.025 or elapsed>.52:
            return None,[]
        if not row["pause"] and elapsed>.001:
            cal = engine.camera.at(self.t,(self.height,self.width)) if engine.camera else None
            people = advance_people(row["people"],elapsed,row["cal"]["H"],cal)
            # A measured ball has a much shorter useful life than a body track.
            ball = row["ball"] if elapsed <= .21 else None
            row = dict(row,people=people,ball=ball,cal=cal.as_dict() if cal else row["cal"])
        history = list(engine.history)
        if self.show["trails"] or self.show["heat"]:
            history = [r for r in history if r["t"]>=self.t-10 and r["epoch"]==engine.epoch]
        else:
            history = history[-24:]
        return row,history

    def draw(self):
        frame,history = self.snapshot()
        self.current = frame
        self.event = recent_event(history,frame,self.t)
        paths = histories(history,frame,self.filters) if frame and self.show["trails"] else []
        overlay = video_svg(frame,self,self.width,self.height,paths,self.event)
        pitch = ""
        if self.show["map"] or self.show["heat"] or self.show["trails"]:
            pitch = pitch_svg(frame,self,self.width,self.height,history,paths)
        result = {"g":self.generation,"t":self.t,"overlay":overlay,"pitch":pitch}
        if self.session and frame and frame["serial"]>self.last_serial:
            self.last_serial = serial = frame["serial"]
            result.update(serial=serial,stamp=frame["stamp"])
            self.waiting[serial] = frame
            while len(self.waiting)>20:
                self.waiting.pop(next(iter(self.waiting)))
        return result

    async def _send(self, ws):
        while True:
            if self.session:
                try:
                    await asyncio.wait_for(self.dirty.wait(),.05)
                except asyncio.TimeoutError:
                    latest = self.session.latest if self.session else None
                    if not latest or latest["serial"]<=self.last_serial:
                        continue
            else:
                await self.dirty.wait()
            self.dirty.clear()
            await ws.send_json(self.draw())
            # Coalesce bursts after a seek. The receiving coroutine always
            # accepts new PTS ticks while the client paints a previous frame.
            await asyncio.sleep(.018)

    async def _receive(self,ws):
        while True:
            msg=await ws.receive()
            if msg["type"]=="websocket.disconnect":
                return
            if msg.get("text"):
                if len(msg["text"])>2048:
                    raise ValueError("Message trop volumineux")
                self.tick(json.loads(msg["text"]))
            elif msg.get("bytes"):
                buf=msg["bytes"]
                if not 4<len(buf)<2500000:
                    raise ValueError("Image incorrecte")
                size,=struct.unpack_from("<I",buf)
                if not 0<size<=2048 or 4+size>=len(buf):
                    raise ValueError("En-tête incorrect")
                self.tick(json.loads(buf[4:4+size]),buf[4+size:])

    async def handle(self,ws):
        if self.socket:
            await self.socket.close()
        await ws.accept()
        self.socket=ws
        self.ready.set()
        self.dirty.set()
        pending=[asyncio.create_task(task(ws)) for task in (self._receive,self._send)]
        try:
            done,_=await asyncio.wait(pending,return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        except WebSocketDisconnect:
            pass
        except (ValueError,KeyError,TypeError,OverflowError):
            import logging
            logging.exception("Horloge de présentation")
            self.error="La synchronisation vidéo a été interrompue."
        finally:
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending,return_exceptions=True)
            if self.socket is ws:
                self.socket=None
                self.ready.clear()

    async def dispose(self):
        channels.pop(self.token,None)
        if self.socket:
            try:
                await self.socket.close()
            except RuntimeError:
                pass


def register(api):
    @api.api.websocket("/sync/{token}")
    async def sync(ws: WebSocket,token:str):
        view = channels.get(token)
        if not view or not api.allowed(ws):
            await ws.close(code=1008)
            return
        await view.handle(ws)
