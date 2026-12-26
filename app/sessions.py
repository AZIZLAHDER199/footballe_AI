"""Own the detector, worker lifetime and recovery of one live browser view."""
from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from urllib.parse import urlsplit

import numpy as np

from app.journal import LiveJournal
from app.live import LiveEngine
from app.realtime import Realtime, calibrated_camera


@dataclass
class Result:
    key: str | None
    performance: dict
    error: str | None


def camera_url(address):
    url = urlsplit(address.strip())
    if (url.scheme not in ("http","https") or not url.hostname or
            url.username is not None or url.password is not None):
        raise ValueError("Indiquez une adresse HTTP(S) sans identifiants.")
    return address.strip()


def media_info(path):
    meta = json.loads(path.with_suffix(".camera.json").read_text(encoding="utf8"))
    return dict(width=meta["rig"]["width"],height=meta["rig"]["rows"],
                frames=meta["frames"],fps=meta["fps"],sha256=meta["sha256"],
                credit=meta["source"]["credit"],url=meta["source"]["url"])


def create_session(api, source, key, mode, points, roster):
    media = camera = journal = engine = None
    try:
        if source=="simulation":
            media=api.DEMO_MEDIA
            if not media.is_file() or not media.with_suffix(".camera.json").is_file():
                raise ValueError("Extrait absent. Préparez la démo avec python -m app.prepare_demo.")
            camera=calibrated_camera(media)
            points=None
            mode="fixed"
        elif source=="file":
            media=api.video(key)
            if media==api.DEMO_MEDIA:
                camera=calibrated_camera(media)
                mode="fixed"
        elif source not in ("camera","window","network"):
            raise ValueError("Source de direct inconnue.")
        engine=LiveEngine(mode=mode,points=points,camera=camera)
        # Initialise runtime kernels on a blank frame before playback. This is
        # never passed to the tracker, telemetry or recorder.
        engine.model(np.zeros((720,1280,3),np.uint8))
        if source=="simulation":
            journal=LiveJournal(api.OUT,media_info(media),roster)
        return Realtime(engine,media=media,journal=journal).start()
    except BaseException:
        if journal:
            journal.release()
        if engine:
            engine.close()
        raise


class LiveOwner:
    def __init__(self, api, clock):
        self.api=api
        self.clock=clock
        self.lock=asyncio.Lock()
        self.owner=False
        self.disposed=False
        self.previous=None
        self.result=None

    async def start(self, source, mode="fixed", address=""):
        if self.lock.locked() or self.owner or self.api.live_lock.locked():
            raise ValueError("Une session d’inférence est déjà ouverte.")
        if source=="network":
            address=camera_url(address)
        view=self.clock
        key=view.key
        if source=="file" and not key:
            raise ValueError("Sélectionnez une vidéo dans la bibliothèque.")
        async with self.lock:
            await self.api.live_lock.acquire()
            self.owner=True
            self.result=None
            self.previous=(key,view.t)
            try:
                # Every fresh stream receives new IDs. Do not reuse saved names.
                roster=self.api.Roster().model_dump()
                points=view.summary.get("manual") if source=="file" and mode=="fixed" else None
                session=await asyncio.to_thread(create_session,self.api,source,key,mode,points,roster)
                view.activate(session,source,roster)
                if self.disposed:
                    await self._close()
                    return
                if source=="simulation":
                    return "/api/demo.mp4"
                return f"/api/match/{key}/media" if source=="file" else address
            except BaseException:
                if self.owner:
                    self.owner=False
                    self.api.live_lock.release()
                raise

    async def _close(self):
        view=self.clock
        stream=view.session
        if not stream:
            return self.result
        view.session=None
        view.source=None
        view.generation+=1
        view.dirty.set()
        stream.stopping.set()
        key=None
        try:
            perf=await asyncio.to_thread(stream.close)
            perf.update(browser_presented=view.presented,browser_skipped=view.skipped,
                        model=stream.engine.model.path and str(stream.engine.model.path).split("/")[-1],
                        provider=stream.engine.model.provider)
            if stream.journal:
                if stream.stats.completed:
                    await asyncio.to_thread(stream.journal.finish,perf,stream.error)
                    key=stream.journal.key
                else:
                    self.api.progress(stream.journal.folder,"error",0,"Aucune image analysée.")
            self.result=Result(key,perf,stream.error)
            return self.result
        finally:
            if stream.journal:
                stream.journal.release()
            if self.owner:
                self.api.live_lock.release()
                self.owner=False

    async def stop(self):
        async with self.lock:
            return await self._close()

    async def dispose(self):
        self.disposed=True
        await self.clock.dispose()
        await self.stop()
