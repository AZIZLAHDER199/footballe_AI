"""Review annotated tracking evidence separately from any uploaded video."""
from __future__ import annotations

import time

from nicegui import ui

from app.graphics import event_svg
from app.playback import PROJECTION, band_label, clock
from app.widgets import box, button, note, pair, select, tag, text

KIND = {"matched":"Tir détecté","missed":"Tir manqué par le suivi","false":"Fausse alerte"}


def outcome(event):
    if event["kind"]=="false":
        return "Aucun tir annoté"
    result=event.get("outcome") or ""
    for name,label in [("GOAL","But"),("SAVED","Arrêt"),("BLOCKED","Contré"),("WOODWORK","Montant")]:
        if name in result:
            return label
    return "Hors cadre"


class ShotReview:
    def __init__(self, evidence, roster):
        self.events=evidence["events"]
        self.score=evidence["score"]
        self.roster=roster
        self.index=15
        self.next_frame=0.
        self.event=None
        self.frame_time=None

    def build(self):
        score=self.score
        text("Metrica Sports · match 2  /  Positions annotées à 5 Hz","mint strong")
        text(f"{score['matched']} tirs retrouvés sur {score['labelled']} · {score['false_alarms']} fausses alertes · "
             f"{score['correct_direction']} directions correctes sur {score['decisive']} tranchées · "
             f"{score['uncertain']} incertaines","small","shot-score")
        choices={i:f"{clock(e['time'])} · {KIND[e['kind']]} · {outcome(e)}" for i,e in enumerate(self.events)}
        first=next((i for i,e in enumerate(self.events) if e.get("probability") and
                    e["kind"]=="matched" and e.get("color")=="green"),0)
        self.options=select(choices,first,lambda e:self.choose(e.value),"event-choice","Action annotée")
        with box("study"):
            with box("stackcol"):
                self.image=tag(ui.html("",sanitize=False),"shot-pitch").classes("drawing")
                self.seek=tag(ui.slider(min=0,max=30,value=15,step=1),"shot-seek")
                self.seek.on("change",lambda e:self.move(int(e.args)))
                with box("rowline wrap"):
                    self.replay=button("Revoir ×0,5",self.play,"replay","shot-replay","primary")
                    button("Arrêt sur tir",lambda:self.move(15),"pause","shot-freeze","outline")
                    ui.space()
                    self.frame_time=text("","readout","event-time")
            with box("stackcol"):
                self.verdict=text("","heading","shot-verdict")
                self.details=box("evidence","evidence")
                self.arrow=tag(ui.switch("Flèche",value=True,on_change=self.draw),"show-arrow")
                self.chance=tag(ui.switch("Probabilité de but",value=True,on_change=self.draw),"show-chance")
                for shade,label in PROJECTION.items():
                    with box("rowline"):
                        ui.icon("north_east",size="17px").style("color:"+{"red":"#ff6966","green":"#3beba0","yellow":"#ffda50"}[shade])
                        note(label)
        note("Cette étude mesure la règle de trajectoire indépendamment du détecteur vidéo. Les intervalles sont des fréquences observées sur des tirs comparables dans StatsBomb Open Data. L’estimation est masquée si les données sont insuffisantes.")
        self.choose(first)

    def choose(self,i):
        self.event=self.events[i]
        self.verdict.set_text(KIND[self.event["kind"]])
        self.seek.props["max"]=len(self.event["frames"])-1
        self.move(15)

    def move(self,index):
        self.next_frame=0.
        self.replay.set_text("Revoir ×0,5")
        self.index=index
        self.draw()

    def play(self):
        if self.next_frame:
            self.move(self.index)
            return
        self.replay.set_text("Pause")
        self.index=-1
        self.next_frame=time.monotonic()
        self.tick()

    def tick(self):
        if self.next_frame and time.monotonic()>=self.next_frame:
            self.index+=1
            if self.index>=len(self.event["frames"]):
                self.move(15)
                return
            self.draw()
            self.next_frame+=1.4 if self.index==15 else .4

    def draw(self):
        event=self.event
        self.image.set_content(event_svg(event,self.index,self.arrow.value,self.chance.value,self.roster))
        self.seek.value=self.index
        delta=event["frames"][self.index]["t"]
        self.frame_time.set_text(clock(event["time"])+" · "+f"{delta:+.1f} s".replace(".",","))
        signature=(event["time"],self.chance.value,self.arrow.value)
        if signature==getattr(self,"shown",None):
            return
        self.shown=signature
        self.details.clear()
        with self.details:
            pair("Annotation",outcome(event))
            pair("Projection",PROJECTION.get(event.get("color"),"—") if self.arrow.value else "Masquée")
            correct=event.get("correct")
            pair("Direction","—" if correct is None else "Correcte" if correct else "Erreur")
            band=event.get("probability")
            if self.chance.value:
                pair("Fréquence de but",band_label(band) if band else "—")
                if band:
                    pair("Tirs comparables",str(band["support"]))
                else:
                    note("Contexte ou échantillon insuffisant.")
