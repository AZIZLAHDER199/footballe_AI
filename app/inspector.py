"""Tools beside the player. Selection, names and calibration follow one media clock."""
from __future__ import annotations

import math

import numpy as np
from nicegui import ui
from pydantic import ValidationError

from app.calibration import LANDMARKS, project
from app.graphics import landmarks_svg, pitch_point
from app.playback import PROJECTION, ROLE, band_label, clock
from app.report import fmt
from app.widgets import (
    TeamShape,
    box,
    button,
    field,
    info,
    note,
    pair,
    reason,
    section,
    select,
    tag,
    teams,
    text,
)


class Inspector:
    def __init__(self,page):
        self.page=page
        self.api=page.api
        self.view=page.view
        self.active="tactics"
        self.sections={}
        self.buttons={}
        self.chosen=None
        self.syncing=False
        self.assigned_segment=None
        self.seen={}
        self.last_signals=None

    def build(self):
        with box("surface inspector"):
            with box("tabs"):
                for key,label in [("tactics","Tactique"),("team","Effectif"),("quality","Qualité")]:
                    self.buttons[key]=button(label,lambda k=key:self.tab(k),None,"tab-"+key,"tab")
            for key,builder in [("tactics",self.tactics),("team",self.team),("quality",self.quality),
                                ("geometry",self.geometry)]:
                self.sections[key]=box("stackcol pad")
                with self.sections[key]:
                    builder()
            self.tab("tactics")

    def tab(self, key):
        self.active=key
        for name,element in self.sections.items():
            element.set_visibility(key==name)
        for name,btn in self.buttons.items():
            active=name==key or key=="geometry" and name=="tactics"
            btn.classes(add="current" if active else None,remove=None if active else "current")
        if key!="geometry":
            self.view.marks=[]
            self.chosen=None
        if key=="team":
            self.refresh_tracks()
        self.view.dirty.set()

    def tactics(self):
        with box("rowline"):
            text("Minimap tactique","heading")
            ui.space()
            self.calibrate=button("Calibrer",self.begin_geometry,"center_focus_weak","calibrate","subtle")
        with box("duo"):
            self.filter_team=select({0:"Deux équipes"},0,self.filter_change,"filter-team")
            self.filter_track=select({0:"Tous les joueurs"},0,self.filter_change,"filter-player")
        self.map=box("pitch","pitch")
        self.legend=box()
        self.quality_line=text("En attente de la vidéo","cal","calibration")
        with box():
            with box("rowline shape-title"):
                text("Structure collective","heading")
                ui.space()
                button("",self.page.panels.tactics,"open_in_full","expand-pitch","subtle","Ouvrir le tableau tactique")
            self.shape=TeamShape()
        self.focus=text("","note","focus")
        with box("stackcol divider"):
            with box("rowline"):
                section("Tirs détectés","north_east")
                ui.space()
                self.shot_count=text("0","status")
            self.shots=box("shot-history","signals")
            self.probability=note("","chance")

    def team(self):
        with box("rowline"):
            section("Équipes et joueurs")
            ui.space()
            button("Voir tout",self.page.panels.squad,"open_in_new","all-players","subtle")
        self.team_inputs={}
        for i,k in enumerate(("home","away"),1):
            with box("team-edit"):
                self.team_inputs[k]=field("Équipe "+("A" if i==1 else "B"),key=k).props("maxlength=45")
                self.team_inputs["color"+str(i)]=field("Maillot",key="kit"+str(i)).props("type=color")
        button("Enregistrer les équipes",self.save_teams,"check","save-teams","outline")
        ui.separator()
        self.track=select({},None,self.new_assignment,"track","Piste à associer")
        self.link_state=note("Cliquez sur une personne dans la vidéo.","link-state")
        with box("team-edit"):
            self.name=field("Nom du joueur",key="name").props("maxlength=45")
            self.number=field("Maillot",key="number").props("maxlength=4")
        with box("rowline"):
            button("Enregistrer",self.link,"check","assign","primary")
            button("Dissocier",lambda:self.link(clear=True),"link_off","unlink","outline")
        note("Le nom et le numéro suivent uniquement la portion continue de la piste. Après une rupture, confirmez le lien.")
        self.identity=box("identity","identity")

    def quality(self):
        section("Qualité de l’analyse","analytics")
        self.facts={}
        for key,label in [
            ("model","Détecteur"),("provider","Moteur"),("count","Analyses"),
            ("time","Temps analysé"),("people","Joueurs + gardiens"),("ref","Arbitres"),
            ("keeper","Gardiens proposés"),("observed","Ballon"),("lost","Perte maximale"),
            ("geometry","Calibration"),("safe","Pistes continues"),("tracked","Suivis intermédiaires"),
            ("skipped","Images écartées"),("timing","Dernière latence")]:
            self.facts[key]=pair(label,"—","quality-"+key)
        note("G désigne un gardien, G? une proposition par position et couleur, A un arbitre. Un gardien proposé ne suffit jamais à estimer la probabilité de but.")
        button("Modèle et performances",self.page.panels.model,"memory","quality-details","outline")

    def geometry(self):
        section("Calibration manuelle","center_focus_weak")
        note("Caméra fixe. Choisissez un repère sur le terrain, puis cliquez au même endroit dans la vidéo. Répartissez au moins cinq points distincts.")
        self.plan=tag(ui.interactive_image(size=(670,448),on_mouse=self.place,cross=True,sanitize=False),
                      "landmarks").classes("fill").style("aspect-ratio:670/448")
        self.hint=note("","geometry-hint")
        with box("rowline wrap"):
            button("Annuler le point",self.undo,"undo","undo-point","outline")
            self.restore=button("Retour TV",lambda:self.apply_marks(True),"restore","restore-tv","outline")
        button("Valider",self.apply_marks,"check","apply-geometry","primary")
        button("Fermer",lambda:self.tab("tactics"),None,"cancel-geometry","outline")

    def reset(self):
        self.seen={}
        self.syncing=True
        try:
            self.track.set_options({},value=None)
            self.filter_track.set_options({0:"Tous les joueurs"},value=0)
            self.name.value=self.number.value=""
            self.assigned_segment=None
            self.identity.clear()
            self.last_signals=None
            self.refresh_roster()
            self.refresh_tracks()
        finally:
            self.syncing=False
        self.tab("tactics")
        self.calibrate.set_enabled(self.view.summary.get("mode")!="simulation" and
            (not self.view.session or (not self.view.session.camera and self.view.session.engine.mode=="fixed")))

    def refresh_roster(self):
        v=self.view
        self.legend.clear()
        with self.legend:
            teams(v.roster)
        for k,item in self.team_inputs.items():
            item.value=v.roster[k]
        self.filter_team.set_options({0:"Deux équipes",1:v.roster["home"],2:v.roster["away"]},
                                     value=v.filters["team"] or 0)

    def refresh_tracks(self):
        v=self.view
        for p in (v.current or {}).get("people",[]):
            self.seen[p["id"]]=p
        ids=set(self.seen)
        ids.update(int(k) for k in v.summary.get("players",{}))
        labels={}
        for key in sorted(ids):
            p=self.seen.get(key,{})
            link=v.roster.get("players",{}).get(str(key),{})
            suffix=link.get("name") or ROLE.get(p.get("class"),"Piste")
            labels[key]=f"#{key} · {suffix}"
        if self.track.options!=labels:
            self.track.set_options(labels,value=self.track.value if self.track.value in labels else None)
        track_list={0:"Tous les joueurs",**labels}
        if self.filter_track.options!=track_list:
            self.filter_track.set_options(track_list,value=v.filters["player"] or 0)

    def filter_change(self,event):
        if self.syncing:
            return
        if event.sender is self.filter_team:
            self.filter_track.value=0
        self.view.filters.update(player=self.filter_track.value or None,team=self.filter_team.value or None)
        self.view.dirty.set()

    def edit(self, who):
        if not self.view.camera:
            self.page.command("pause")
        self.tab("team")
        self.refresh_tracks()
        self.track.value=who
        self.new_assignment()

    def person(self):
        return next((p for p in (self.view.current or {}).get("people",[]) if p["id"]==self.track.value),None)

    def new_assignment(self):
        if self.syncing:
            return
        link=self.view.roster.get("players",{}).get(str(self.track.value),{})
        current=self.person()
        self.assigned_segment=current["segment"] if current else None
        self.name.value=link.get("name","")
        self.number.value=link.get("number","")
        self.identity.clear()
        data=self.view.summary.get("players",{}).get(str(self.track.value))
        if data:
            with self.identity:
                pair("Présence",fmt(data["seconds"],1," s"))
                pair("Distance partielle",fmt(data["metres"] if data["valid_s"] else None,1," m"))
                pair("Zones occupées",f"{sum(x>0 for x in data['zones'])} / 12" if any(data["zones"]) else "—")

    def persist(self, data):
        try:
            record=self.api.Roster.model_validate(data)
            session=self.view.session
            key=session.journal.key if session and session.journal else None if session else self.view.key
            if key:
                self.api.roster(key,record)
            self.view.roster=record.model_dump(mode="json")
            self.view.dirty.set()
            self.refresh_roster()
            self.refresh_tracks()
            info("Enregistré pour cette session." if not key else "Effectif enregistré.")
        except (ValidationError,OSError) as exc:
            info(reason(exc),True)

    def teams_data(self):
        return {k:item.value.strip() or self.view.roster[k] for k,item in self.team_inputs.items()}

    def save_teams(self):
        self.persist({**self.view.roster,**self.teams_data()})

    def link(self, *, clear=False):
        if not self.track.value:
            info("Sélectionnez une piste.",True)
            return
        key=str(self.track.value)
        players=self.view.roster.get("players",{}).copy()
        if clear:
            players.pop(key,None)
        else:
            p=self.person()
            if not p or p["class"]=="referee":
                info("Choisissez une piste de joueur présente à l’image.",True)
                return
            if p.get("segment")!=self.assigned_segment:
                self.assigned_segment=p.get("segment")
                info("La piste a changé. Vérifiez la personne et confirmez à nouveau.",True)
                return
            players[key]={"segment":p["segment"],"name":self.name.value.strip(),"number":self.number.value.strip()}
        self.persist({**self.view.roster,**self.teams_data(),"players":players})
        self.new_assignment()

    def begin_geometry(self):
        if not self.view.camera:
            self.page.command("pause")
        self.tab("geometry")
        self.restore.set_visibility(not self.view.session)
        self.view.marks=[]
        self.chosen=None
        self.refresh_plan()

    def refresh_plan(self):
        self.plan.set_content(landmarks_svg(self.chosen,self.view.marks))
        hint="Cliquez dans la vidéo." if self.chosen is not None else "Sélectionnez un repère."
        self.hint.set_text(f"{len(self.view.marks)} point(s) · {hint}")
        self.view.dirty.set()

    def place(self,event):
        key=min(range(len(LANDMARKS)),key=lambda i:math.dist(pitch_point(LANDMARKS[i]),(event.image_x,event.image_y)))
        if math.dist(pitch_point(LANDMARKS[key]),(event.image_x,event.image_y))<27:
            self.chosen=key
            self.refresh_plan()

    def undo(self):
        if self.view.marks:
            self.view.marks.pop()
        self.chosen=None
        self.refresh_plan()

    def ruler(self):
        self.page.command("pause")
        info("Cliquez pour placer la ligne. Sans calibration, choisissez deux points.")

    def coordinate(self,u,v):
        view=self.view
        if self.active=="geometry":
            if self.chosen is not None:
                x,y=map(float,LANDMARKS[self.chosen])
                view.marks=[m for m in view.marks if (m["x"],m["y"])!=(x,y)]
                view.marks.append(dict(x=x,y=y,u=u,v=v))
                self.chosen=None
                self.refresh_plan()
            return True
        if view.review is not None and view.current and not view.playing:
            pt=(u*view.width,v*view.height)
            cal=view.current["cal"]
            if cal["valid"]:
                x,y=project(np.asarray(cal["H"]),[pt])[0]
                if 0<=x<=105 and 0<=y<=68:
                    view.review_x=float(x)
            else:
                view.manual_line=([pt] if len(view.manual_line)==2 else [*view.manual_line,pt])
            return True
        return False

    async def apply_marks(self, restore=False):
        v=self.view
        points=[] if restore else v.marks.copy()
        if not restore and len(points)<5:
            info("Cinq repères distincts sont nécessaires.",True)
            return
        try:
            if v.session:
                self.api.geometry(self.api.Geometry(width=v.width,height=v.height,points=points))
                v.session.engine.points=points
                v.session.engine.cal=None
                self.tab("tactics")
            elif v.key:
                self.hint.set_text("Recalcul des projections…")
                await self.api.calibrate(v.key,points)
                self.page.load(v.key,v.t)
            info("Calibration mise à jour.")
        except Exception as exc:
            self.hint.set_text(reason(exc))

    def show_signals(self):
        times=self.page.signals()
        if self.last_signals!=times:
            self.last_signals=times.copy()
            self.page.update_markers()
            self.shots.clear()
            with self.shots:
                if not times:
                    note("Aucun signal exploitable pour l’instant.")
                for t in times:
                    button(clock(t,precise=True),lambda at=t:self.page.replay(at),"replay",
                           "signal-"+str(round(t*100)),"outline").set_enabled(not self.view.camera)
            self.shot_count.set_text(str(len(times)))
        event=self.view.event
        show=self.view.show
        labels=[]
        if event:
            if show["arrows"]:
                labels.append(PROJECTION.get(event["color"],"Incertain"))
            if show["probability"]:
                labels.append(band_label(event.get("probability")))
        self.probability.set_visibility(bool(labels))
        self.probability.set_text(" · ".join(labels))

    def update(self):
        v=self.view
        frame=v.current or {}
        people=frame.get("people",[])
        cal=frame.get("cal",{})
        if people and any(p["id"] not in self.seen for p in people):
            self.refresh_tracks()
        if self.active=="team":
            p=self.person()
            self.link_state.set_text(("Sélectionnez une piste visible." if not p else
                f"{ROLE[p['class']]} · segment {p['segment']} · "+("continu" if p["safe"] else "identité masquée")))
        elif self.active=="tactics":
            self.map.set_visibility(any(v.show[k] for k in ("map","heat","trails")))
            self.shape.update(frame.get("shape",{}))
            quality=(f"{cal['method']} · calibration {round(cal['score']*100)}/100" if cal.get("valid") else
                     "Vue image · projection indisponible")
            self.quality_line.set_text(quality)
            pid=v.filters["player"]
            who=next((p for p in people if p["id"]==pid),None)
            self.focus.set_text(("Positions des joueurs de champ visibles" if not pid else
                f"#{pid} · "+(fmt(who['speed']*3.6,1,' km/h') if who and who.get("speed") is not None else "Vitesse indisponible"))
                + (" · densité sur 10 s" if v.show["heat"] else ""))
        elif self.active=="quality":
            s=v.summary
            stats=v.session.stats.counters() if v.session else s.get("performance",{})
            ball=frame.get("ball")
            values=dict(model=s.get("model") or frame.get("model"),provider=frame.get("provider") or s.get("provider"),
                        count=stats.get("analysed",s.get("main")),time=fmt(stats.get("elapsed_s",s.get("active_s")),1," s"),
                        people=sum(p["class"]!="referee" for p in people),ref=sum(p["class"]=="referee" for p in people),
                        keeper=sum(p["class"]=="goalkeeper" for p in people),
                        observed=("Projeté" if ball.get("predicted") else ball.get("source","YOLO")) if ball else "—",
                        lost=fmt(s.get("longest_loss"),1," s"),geometry=cal.get("method") if cal.get("valid") else "—",
                        safe=sum(bool(p.get("safe")) for p in people),tracked=stats.get("tracked"),
                        skipped=stats.get("dropped"),timing=fmt(stats.get("latency_ms"),0," ms"))
            for key,label in self.facts.items():
                label.set_text(str(values[key]) if values[key] is not None else "—")
        self.show_signals()
