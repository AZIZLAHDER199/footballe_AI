"""NiceGUI workspace. One Python controller per tab, mounted on the local API."""
from __future__ import annotations

import asyncio
import json
import logging

from fastapi.responses import FileResponse
from nicegui import ui

from app.channel import Channel, register
from app.inspector import Inspector
from app.panels import Panels
from app.playback import DEFAULT_LAYERS, LAYER_LABELS, clock, player_at
from app.report import fmt
from app.sessions import LiveOwner
from app.widgets import box, button, indicator, reason, select, tag, text

LOG = logging.getLogger("onze")
SPEEDS = {.25:"0,25×",.5:"0,5×",1.:"1×",1.5:"1,5×",2.:"2×"}


class Studio:
    def __init__(self, api):
        self.api = api
        self.client = ui.context.client
        self.view = Channel(api)
        self.view.on_point = self.point
        self.owner = LiveOwner(api,self.view)
        self.panels = Panels(self)
        self.inspector = Inspector(self)
        self.updating = self.busy = self.drag = self.connected = False
        self.db = {"jobs":[]}
        self.layers = {}
        self.rate = 1.
        self.last_error = ""

    def build(self):
        ui.colors(primary="#1bd59c",positive="#17bf8e",negative="#c5485a",dark="#141a21")
        ui.add_css(self.api.ROOT/"studio"/"theme.css")
        with box("shell"):
            with box("rail"):
                ui.image("/assets/onze.svg").classes("mark").props("no-spinner")
                for label,icon,action,key in [
                    ("Studio","desktop_windows",self.home,"studio"),
                    ("Sources","video_library",self.panels.sources,"sources"),
                    ("Effectif","groups",self.panels.squad,"squad"),
                    ("Tactique","sports_soccer",self.panels.tactics,"tactics"),
                    ("Rapports","description",self.panels.reports,"reports"),
                    ("Modèle","memory",self.panels.model,"model")]:
                    button(label,action,icon,"nav-"+key,"railbtn"+(" on" if key=="studio" else "")).props("stack")
                with box("privacy"):
                    ui.icon("lock_outline",size="18px")
                    text("Local")
                    self.processor=button("Test…",self.panels.compute.device,"developer_board","device","railbtn",
                                          "Appareil de calcul").props("stack")
            with box("workspace"):
                self.toolbar()
                with box("workspace-grid"):
                    with box("stackcol"):
                        self.player()
                        self.controls()
                        self.metrics()
                    self.inspector.build()
                with box("foot"):
                    text("ONZE  /  Studio d’analyse football")
                    self.credit=text("Traitement et effectifs conservés localement","","credit")
        ui.keyboard(on_key=self.keypress,repeating=False)
        self.client.on_connect(self.connect)
        self.client.on_delete(self.owner.dispose)
        ui.timer(.17,self.refresh)

    def toolbar(self):
        with box("top"):
            with box("brand"):
                text("ONZE","wordmark")
                text("FOOTBALL AI","byline")
            self.library = select({},None,self.change,"library",css="library")
            self.badge = text("Chargement…","status","mode")
            self.resolution = text("","meta")
            self.telemetry = text("","telemetry","monitor")
            self.telemetry.set_visibility(False)
            with box("bar-buttons"):
                self.study=button("Étude des tirs",self.panels.study,"gps_fixed","shots","outline")
                button("Exporter",self.panels.reports,"file_download","export","outline")
                button("Importer",self.panels.sources,"add","import","outline")
                self.live_button = button("Simulation Live",self.toggle_live,"sensors","simulate","primary")
        self.notice=text("","notice","notice")
        self.notice.set_visibility(False)

    def player(self):
        with box("surface player"):
            self.stage=box("stage")
            with self.stage:
                tag(ui.element("video").props("muted playsinline preload=auto"),"video")
                box("tracking","overlay")
                self.message=text("Connexion au studio…","stage-label","pause-label")
                self.source_chip=text("","source-chip","source-chip")
                self.source_chip.set_visibility(False)
            with box("transport"):
                with box("timeline"):
                    self.marks=box("markers")
                    self.seekbar=tag(ui.slider(min=0,max=1,step=.01,value=0),"seek").props("dense thumb-size=13px")
                    self.seekbar.on("pan",self.pan)
                    self.seekbar.on("change",lambda e:self.seek(e.args))
                with box("rowline controls"):
                    self.play_button=button("",self.play,"play_arrow","play","play","Lecture / pause · Espace")
                    self.back=button("",lambda:self.skip(-5),"replay_5","back",hint="Reculer de cinq secondes")
                    self.next=button("",lambda:self.skip(5),"forward_5","next",hint="Avancer de cinq secondes")
                    self.now=text("00:00","readout","now")
                    self.total=text("/ 00:00","readout muted","duration")
                    ui.space()
                    self.speed=select(SPEEDS,1.,self.change_rate,"speed",css="speed")
                    self.ruler=button("Ligne",self.inspector.ruler,"straighten","ruler","outline")
                    self.ruler.set_visibility(False)
                    self.var=button("VAR 10 s",self.review,None,"review","outline")
                    button("",lambda:self.command("full"),"fullscreen","fullscreen",hint="Plein écran")
        self.session_line=box("surface session")
        self.session_line.set_visibility(False)

    def controls(self):
        with box("surface pad"):
            with box("rowline"):
                ui.icon("layers",size="18px").classes("mint")
                text("Calques d’analyse","heading")
                self.layer_count=text("","status","layer-count")
                ui.space()
                button("Réinitialiser",self.defaults,"restart_alt","reset","subtle")
            with box("layer-grid","layers"):
                for key,(label,icon) in LAYER_LABELS.items():
                    self.layers[key]=button(label,lambda k=key:self.toggle(k),icon,"layer-"+key,"layer")
            self.style_layers()

    def metrics(self):
        with box("surface kpis"):
            self.people = indicator("À l’image","people","Joueurs et gardiens visibles")
            self.ball = indicator("Ballon","ball-status")
            self.fps = indicator("Analyse","fps","Passages du détecteur par seconde")
            self.input = indicator("Lecture","input-fps","Images présentées par le lecteur")
            self.delay = indicator("Latence","latency","De la présentation de l’image au rendu de sa détection")
            self.dropped = indicator("Écartées","dropped","Images non traitées par le détecteur, suivi intermédiaire possible")
        self.details = button("Statistiques détaillées",self.panels.statistics,"bar_chart","details","outline details")

    async def connect(self):
        if self.connected:
            return
        try:
            await self.client.run_javascript(
                f"import('/assets/video_sync.js').then(m=>{{window.onze=m.connect('{self.view.token}');return true}})",
                timeout=20)
            await asyncio.wait_for(self.view.ready.wait(),10)
            self.connected=True
            await self.catalogue()
            first=next((row for row in self.db["jobs"] if row["state"]=="done"),None)
            if first:
                self.load(first["key"])
            else:
                self.message.set_text("Ajoutez une vidéo ou démarrez la simulation.")
                self.badge.set_text("Studio local")
        except Exception as exc:
            LOG.exception("Initialisation du studio")
            self.warn(reason(exc) or "Connexion impossible.")

    async def catalogue(self):
        self.db = await asyncio.to_thread(self.api.library)
        self.updating=True
        try:
            options={row["key"]:row["label"] for row in self.db["jobs"] if row["state"]=="done"}
            self.library.set_options(options,value=self.view.key if self.view.key in options else None)
            self.study.set_visibility(self.db.get("replays",False))
        finally:
            self.updating=False

    def warn(self, message=""):
        self.notice.set_text(message)
        self.notice.set_visibility(bool(message))

    def home(self):
        self.panels.close()
        self.inspector.tab("tactics")

    def command(self, op, **data):
        if self.connected:
            args=json.dumps({"op":op,**data},ensure_ascii=True,allow_nan=False)
            self.client.run_javascript("window.onze("+args+")")

    def load(self, key, at=0.):
        if self.view.session:
            return
        self.warn()
        self.view.select(key)
        self.updating=True
        try:
            self.library.value=key
        finally:
            self.updating=False
        self.badge.set_text("Replay" if self.view.summary.get("mode")=="simulation" else "Hors ligne")
        self.command("load",id=self.view.generation,url=f"/api/match/{key}/media",at=at,rate=self.rate)
        self.changed()
        self.update_markers()
        if self.view.summary.get("model","").startswith("yolo11n"):
            self.warn("Modèle généraliste · les rôles et les équipes sont moins fiables.")

    def changed(self):
        view = self.view
        live = bool(view.session)
        self.stage.style(f"aspect-ratio:{view.width}/{view.height}")
        self.library.set_enabled(not live)
        self.library.set_visibility(not live)
        self.resolution.set_visibility(not live)
        self.telemetry.set_visibility(live)
        for control in (self.play_button,self.back,self.next,self.seekbar):
            control.set_enabled(not view.camera)
        self.speed.set_enabled(not live)
        self.var.set_enabled(not live)
        self.ruler.set_visibility(False)
        self.var.set_text("VAR 10 s")
        self.source_chip.set_visibility(live)
        self.seekbar.props["max"]=max(.01,view.duration)
        self.seekbar.value=0.
        self.marks.clear()
        self.inspector.reset()
        self.session_line.clear()
        self.session_line.set_visibility(False)
        source=view.summary.get("source_credit","")
        if view.source=="simulation":
            source=self.api.read(self.api.DEMO_MEDIA.with_suffix(".camera.json"))["source"]["credit"]
        self.credit.set_text(source or "Traitement et effectifs conservés localement")
        view.dirty.set()

    def change(self, event):
        if event.value and not self.updating and event.value!=self.view.key:
            self.load(event.value)

    def toggle(self,key):
        self.view.show[key]=not self.view.show[key]
        self.style_layers()

    def defaults(self):
        self.view.show=DEFAULT_LAYERS.copy()
        self.style_layers()

    def style_layers(self):
        view=self.view
        for key,btn in self.layers.items():
            enabled=view.show[key]
            btn.props["aria-pressed"]=str(enabled).lower()
            btn.classes(add="active" if enabled else None,remove=None if enabled else "active")
        self.layer_count.set_text(f"{sum(view.show.values())} / {len(self.layers)}")
        view.dirty.set()

    def play(self):
        view=self.view
        if view.camera or self.busy:
            return
        if view.ended:
            self.seek(0)
        self.command("pause" if view.playing else "play")

    def seek(self, t):
        view=self.view
        if view.camera:
            return
        t=max(0.,min(float(t),max(0.,view.duration-.001)))
        self.command("seek",value=t)
        view.ended=False
        self.drag=False

    def pan(self,event):
        self.drag=event.args=="start"

    def skip(self,seconds):
        if not self.view.camera:
            self.command("offset",value=seconds)

    def change_rate(self,event):
        if not self.view.session and event.value:
            self.rate=float(event.value)
            if self.view.review is None:
                self.command("rate",value=self.rate)

    def keypress(self,event):
        if self.panels.modal.value or event.action.keyup or self.busy:
            return
        if event.key.space:
            self.play()
        elif event.key.arrow_left:
            self.skip(-5)
        elif event.key.arrow_right:
            self.skip(5)

    def review(self):
        view=self.view
        if view.session:
            return
        if view.review is not None:
            self.seek(view.review)
            self.end_review()
        else:
            view.review=view.t if view.t>=.1 else min(10.,view.duration)
            self.seek(max(0,view.review-10))
            self.command("rate",value=.5)
            self.command("play")
            self.var.set_text("Retour")
            self.ruler.set_visibility(True)

    def end_review(self):
        self.view.review=self.view.review_x=None
        self.view.manual_line=[]
        self.ruler.set_visibility(False)
        self.var.set_text("VAR 10 s")
        self.command("rate",value=self.rate)
        self.command("pause")
        self.view.dirty.set()

    def point(self,u,v):
        with self.client:
            frame=self.view.current
            if self.inspector.coordinate(u,v) or not frame:
                return
            who=player_at(frame["people"],u*self.view.width,v*self.view.height)
            if who:
                self.inspector.edit(who)
            else:
                self.play()

    def update_markers(self):
        s=self.view.summary
        seconds=max(self.view.duration,.1)
        self.marks.clear()
        with self.marks:
            for interval in s.get("replay_segments") or []:
                if interval["label"]!="main":
                    start,stop=interval["start_s"],interval["end_s"]
                    box("cut").style(f"left:{100*start/seconds}%;width:{100*(stop-start)/seconds}%")
            for t in self.signals():
                box("signal").style(f"left:{100*t/seconds}%")

    def signals(self):
        if self.view.session:
            return sorted(item["t"] for item in self.view.session.shots)
        return self.view.summary.get("shot_times",[])

    def replay(self, t):
        self.panels.close()
        self.seek(max(0,t-2.2))
        self.command("play")

    async def toggle_live(self):
        if self.view.session:
            await self.finish_live()
        else:
            await self.begin_live("simulation")

    def wait(self, value, message):
        self.busy=value
        self.live_button.set_enabled(not value)
        self.live_button.set_text(message)
        self.library.set_enabled(not value and not self.view.session)
        if value:
            self.message.set_text(message)
            self.message.set_visibility(True)

    async def begin_live(self, source, mode="fixed", address=""):
        if self.busy or self.view.session:
            return
        self.panels.close()
        self.warn()
        self.command("pause")
        self.wait(True,"Préparation du modèle…")
        try:
            url=await self.owner.start(source,mode,address)
            if self.owner.disposed:
                return
            self.rate=self.speed.value=1.
            self.changed()
            self.source_chip.set_text("●  Simulation Live · 1×" if source=="simulation" else "●  Direct")
            self.badge.set_text("Campus · 1×" if source=="simulation" else "Direct")
            self.live_button.set_icon("stop_circle")
            self.command("load",source=source if self.view.camera else None,
                         url=url,play=True,id=self.view.generation,rate=1)
        except Exception as exc:
            LOG.exception("Démarrage du flux")
            self.warn(reason(exc))
            if self.owner.owner:
                await self.owner.stop()
        finally:
            if not self.owner.disposed:
                self.wait(False,"Terminer" if self.view.session else "Simulation Live")

    async def finish_live(self, ended=False):
        if not self.view.session or self.busy:
            return
        self.wait(True,"Fermeture du flux…")
        self.command("stop")
        error=self.view.error
        key,at=self.owner.previous
        try:
            result=await self.owner.stop()
            if result:
                error=error or result.error
                if result.key:
                    await self.catalogue()
                    if ended or not key:
                        key,at=result.key,0.
            if key:
                self.load(key,at)
            else:
                self.view.prepare()
                self.changed()
            if result:
                self.summary_line(result)
        except Exception as exc:
            LOG.exception("Archivage")
            error=reason(exc)
            if key:
                self.load(key,at)
        finally:
            self.live_button.set_icon("sensors")
            self.wait(False,"Simulation Live")
            self.warn(error or "")

    def summary_line(self, result):
        self.session_line.set_visibility(True)
        s=result.performance
        p95=s["latency_percentiles_ms"].get("95")
        with self.session_line:
            ui.icon("check_circle_outline" if not result.error else "error_outline",size="19px").classes("mint")
            text(f"{s['analysed']} analyses · {fmt(s['mean_fps'],2)} ips · p95 {fmt(p95,0,' ms')} · {s['dropped']} écartées",
                 "small","session-result")
            ui.space()
            if result.key and result.key!=self.view.key:
                button("Ouvrir le replay",lambda:self.load(result.key),"replay","last-replay","outline")

    async def refresh(self):
        if not self.connected or self.busy or self.owner.disposed:
            return
        v=self.view
        if v.session and (v.ended or v.session.error or v.error):
            await self.finish_live(ended=v.ended)
            return
        if v.error and self.last_error!=v.error:
            self.last_error=v.error
            self.warn(v.error)
        if v.review is not None and not v.seeking and v.playing and v.t>=v.review:
            self.end_review()
        frame=v.current
        s=v.summary
        self.now.set_text(clock(v.t))
        self.total.set_text("/ "+clock(v.duration) if not v.camera else "· Direct")
        self.resolution.set_text(f"{v.width} × {v.height}")
        if not self.drag and not v.seeking:
            if self.seekbar.props["max"]!=max(.01,v.duration):
                self.seekbar.props["max"]=max(.01,v.duration)
            self.seekbar.value=round(v.t,2)
        self.play_button.set_icon("pause" if v.playing else "play_arrow")
        self.message.set_visibility(not frame or bool(frame["pause"]))
        if not frame:
            self.message.set_text("Synchronisation…" if v.session or v.key else "Ajoutez une vidéo pour commencer.")
        elif frame["pause"]:
            self.message.set_text("Intervalle sans mesure" if frame.get("reason")=="Intervalle sans mesure"
                                  else "Plan exclu · analyse en pause")
        people=frame["people"] if frame else []
        self.people.set_text(str(sum(p["class"]!="referee" for p in people)) if frame and not frame["pause"] else "—")
        self.input.set_text(fmt(v.input_fps,1," ips"))
        if v.session:
            stats=v.session.stats.counters()
            self.fps.set_text(fmt(stats["fps"],1," ips"))
            self.delay.set_text(fmt(stats["latency_ms"],0," ms"))
            self.dropped.set_text(str(stats["dropped"]+v.skipped))
            self.telemetry.set_text(f"Analyse {self.fps.text}  ·  Latence {self.delay.text}  ·  {self.dropped.text} écartées")
            ball=frame.get("ball") if frame else None
            self.ball.set_text("—" if not ball else "Projeté" if ball.get("predicted") else "Observé")
        else:
            self.fps.set_text(fmt(s.get("detection_fps"),1," Hz"))
            self.ball.set_text(fmt(s.get("ball_percent_sampled_frames"),1," %"))
            self.delay.set_text("—")
            self.dropped.set_text("—")
        self.inspector.update()
        self.panels.update()


def install(api):
    register(api)

    @api.api.get("/assets/video_sync.js")
    def sync_script():
        return FileResponse(api.ROOT/"studio/video_sync.js",media_type="text/javascript",
                            headers={"Cache-Control":"no-cache"})

    @api.api.get("/assets/onze.svg")
    def logo():
        return FileResponse(api.ROOT/"studio/onze.svg",media_type="image/svg+xml")

    @ui.page("/")
    def home():
        Studio(api).build()

    ui.run_with(api.api,title="ONZE · Studio d’analyse football",favicon=api.ROOT/"studio/onze.svg",
                dark=True,language="fr",binding_refresh_interval=None,show_welcome_message=False,
                message_history_length=150,reconnect_timeout=8,tailwind=False)
