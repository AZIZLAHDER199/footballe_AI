"""Studio panels. All actions call the same Python services as the local API."""
from __future__ import annotations

import asyncio
import time
from uuid import uuid4

from nicegui import ui

from app.analysis import save
from app.colab_ui import ComputePanels
from app.graphics import pitch_svg
from app.playback import clock
from app.report import fmt
from app.shot_review import ShotReview
from app.widgets import (
    TeamShape,
    box,
    button,
    field,
    info,
    note,
    number,
    pair,
    progress,
    reason,
    section,
    select,
    tag,
    teams,
    text,
)

MODES={"tv":"Diffusion TV","fixed":"Caméra fixe"}
SOURCES={"simulation":"Simulation Live · campus", "file":"Vidéo actuelle · inférence réelle",
         "camera":"Caméra de cet appareil","window":"Partager une fenêtre",
         "network":"Caméra IP · MJPEG HTTP(S)"}
TITLES={"done":"Disponible","queued":"En attente","interrupted":"Interrompu",
        "running":"En cours","error":"Erreur","choice":"Choix à faire","colab":"En attente de Colab",
        "video":"Vidéo manquante"}
DOWNLOADS={"rapport.html":"Rapport du staff","summary.json":"Synthèse tactique","stats.json":"Statistiques",
           "positions.csv":"Positions calibrées","tracks.csv":"Pistes de détection",
           "observations.csv":"Observations du ballon","performance.json":"Performances du direct",
           "raw.csv":"Détections brutes","annotated.mp4":"Vidéo annotée d’origine",
           "contact_sheet.jpg":"Planche de contrôle","tracker.json":"Paramètres du suivi",
           "colab.json":"Exécution Google Colab","roster.json":"Effectif","names.json":"Noms saisis"}


def table(columns,rows,**args):
    fields=[dict(name=k,field=k,label=label,align="left",sortable=True) for k,label in columns.items()]
    return ui.table(columns=fields,rows=rows,row_key="id",pagination=8,**args).classes("fill").props("dense flat")


def download(path,title,name):
    link=ui.link(title,path).classes("download").props("download="+name)
    return tag(link,"download-"+name.replace(".","-"))


class Panels:
    def __init__(self,page):
        self.page=page
        self.api=page.api
        self.view=page.view
        self.compute=ComputePanels(self)
        self.modal=tag(ui.dialog(),"panel")
        self.mode=None
        self.film=None
        self.read_at=0.
        self.saved_review=None
        self.wait_job=None
        self.modal.on("hide",self.dismiss)

    def open(self,title,key):
        self.mode=key
        self.modal.clear()
        with self.modal:
            with ui.card().classes("sheet").props("flat"):
                with box("rowline sheet-head"):
                    text(title,"title","panel-title")
                    ui.space()
                    button("",self.close,"close","close","outline","Fermer")
                body=box("sheet-body stackcol")
        self.modal.open()
        return body

    def dismiss(self):
        self.mode=None
        self.film=None

    def close(self):
        self.modal.close()

    def sources(self):
        with self.open("Importer et diffuser","sources"):
            with box("split"):
                with box("subcard"):
                    section("Nouvelle analyse","upload_file")
                    self.import_mode=select(MODES,"tv",key="import-mode",label="Prise de vue")
                    active=self.page.db.get("deployment",{}).get("state")=="active"
                    options={"fast":"Football11n · validé" if active else "Aperçu généraliste",
                             "quality":"Football · précision hors ligne"}
                    self.model_option=select(options,"fast" if active else "quality",key="import-model",label="Détecteur")
                    self.uploader=tag(ui.upload(label="Choisir un MP4 et lancer",auto_upload=True,
                                        on_upload=self.upload,
                                        on_rejected=lambda:info("Sélectionnez une vidéo MP4.",True))
                                     .props("accept=.mp4 flat"),"upload").classes("fill")
                    note("Fichier local ou extrait public dont vous détenez les droits.")
                    self.url=field("Lien YouTube public",key="youtube")
                    with box("duo"):
                        self.start=number("Début (s)",0,"yt-start")
                        self.duration=number("Durée (s)",120,"yt-duration",1,14400)
                    button("Importer l’extrait",self.youtube,"add_link","yt-go","outline")
                with box("subcard"):
                    section("Quasi-direct","sensors")
                    self.source=select(SOURCES,"simulation",self.preview_source,"source","Source vidéo")
                    self.address=field("URL du flux MJPEG",key="feed")
                    self.live_mode=select(MODES,"fixed",key="source-mode",label="Prise de vue")
                    self.description=note("")
                    self.go=button("Démarrer",self.begin,"play_arrow","start-live","primary")
                    self.go.set_enabled(not self.view.session)
                    self.preview_source()
                    ui.separator()
                    note("La latence est mesurée de l’image présentée au rendu de l’analyse dans ce navigateur.")
                    note("La simulation crée un replay local distinct. Les autres entrées du direct restent temporaires.")
                    if self.view.session:
                        button("Terminer le direct",self.page.toggle_live,"stop_circle","finish-source","outline")
            self.compute.results_upload()
            with box("rowline"):
                section("Bibliothèque des analyses","video_library")
                ui.space()
                button(self.api.device_status()["label"],self.compute.device,"memory","open-device","subtle")
                button("Actualiser",self.reload_jobs,"refresh","refresh-library","subtle")
            self.jobs=box("stackcol","jobs")
            self.list_jobs()

    def preview_source(self):
        source=self.source.value
        self.address.set_visibility(source=="network")
        self.live_mode.set_visibility(source!="simulation")
        self.description.set_text({
            "simulation":"Extrait universitaire à vitesse normale. Nouvelle inférence à chaque session, sans détections précalculées.",
            "file":"Le détecteur repart de la première image de la vidéo active.",
            "network":"Flux sans identifiants accessible au navigateur. La caméra doit autoriser le studio via CORS.",
            "camera":"Le navigateur vous demandera l’accès à la caméra.",
            "window":"Choisissez une fenêtre de diffusion autorisée dans le sélecteur du navigateur."}[source])

    async def begin(self):
        await self.page.begin_live(self.source.value,self.live_mode.value,self.address.value)

    async def upload(self,event):
        data=event.file
        if not data.name.lower().endswith(".mp4"):
            info("Choisissez un MP4.",True)
            return
        label=data.name[:80]
        key=uuid4().hex[:12]
        folder=self.api.OUT/key
        folder.mkdir()
        try:
            config=dict(label=label,mode=self.import_mode.value,fast=self.model_option.value=="fast")
            await data.save(folder/"source.mp4")
            save(folder/"config.json",config)
            await self.started(await self.api.begin(key))
        except Exception as exc:
            info(reason(exc),True)

    async def youtube(self):
        try:
            body=self.api.Link(url=self.url.value.strip(),start=self.start.value,duration=self.duration.value,
                               mode=self.import_mode.value,fast=self.model_option.value=="fast")
            job=await self.api.link(body)
            await self.started(job)
        except Exception as exc:
            info(reason(exc),True)

    async def started(self,job):
        """Ask where to analyse, or follow the job that has just begun."""
        if job["state"]=="choice":
            await self.page.catalogue()
            self.compute.choose(job["key"])
            return
        self.wait_job=job["key"]
        await self.reload_jobs()
        info("Vidéo reçue. Analyse en cours.")

    async def reload_jobs(self):
        await self.page.catalogue()
        if self.mode=="sources":
            self.list_jobs()

    def list_jobs(self):
        self.jobs.clear()
        self.jobs_pending=False
        with self.jobs:
            if not self.page.db["jobs"]:
                note("La bibliothèque est vide.")
            for job in self.page.db["jobs"]:
                state=job["state"]
                key=job["key"]
                with box("job"):
                    with box("rowline"):
                        text(job["label"],"strong")
                        ui.space()
                        text(TITLES[state],"status")
                        if state=="done":
                            button("Ouvrir",lambda k=key:self.open_job(k),"play_arrow","job-"+key,"outline").set_enabled(not self.view.session)
                        elif state=="choice":
                            button("Choisir",lambda k=key:self.compute.choose(k),"alt_route","choose-"+key,"primary")
                        elif state=="colab":
                            button("Autre choix",lambda k=key:self.compute.choose(k),"alt_route","choose-"+key,"subtle")
                            button("Étapes Colab",lambda k=key:self.compute.steps(k),"cloud_queue","colab-"+key,"outline")
                        elif state=="video":
                            button("Ajouter la vidéo",lambda k=key:self.compute.video_upload(k),"video_file","video-"+key,"primary")
                        elif state in ("interrupted","error"):
                            button("Autre choix",lambda k=key:self.compute.choose(k),"alt_route","choose-"+key,"subtle")
                            button("Reprendre",lambda k=key:self.resume(k),"restart_alt","resume-"+key,"outline")
                    if state in ("running","queued"):
                        self.jobs_pending=True
                        progress("job-progress-"+key).set_value(job.get("progress",0))
                        note(job.get("message","En cours")+(f" · ≈ {clock(job['eta_s'])}" if job.get("eta_s") else ""))
                    if state in ("error","choice","colab","video"):
                        note(job.get("message","Traitement interrompu."))

    def open_job(self,key):
        self.close()
        self.page.load(key)

    async def resume(self,key):
        await self.started(await self.api.resume(key))

    def squad(self):
        v=self.view
        with self.open("Équipes et joueurs","squad"):
            teams(v.roster)
            with box("rowline wrap"):
                self.scope=select({"all":"Toutes les pistes","named":"Nommées","other":"Non nommées"},
                                  "all",self.refresh_squad,"scope")
                button("Modifier les équipes",lambda:self.open_identity(None),"palette","edit-teams","outline")
                button("Pointer dans la vidéo",self.close,"touch_app","point","outline")
                ui.space()
                self.edit_track=button("Associer la piste",self.picked,"person_add","pick","primary")
                self.edit_track.disable()
            self.grid=table({"id":"Piste","name":"Joueur","number":"Maillot","segment":"Segment lié",
                             "duration":"Présence (s)","distance":"Distance (m)","coverage":"Mesurée (s)","zones":"Zones"},
                            [],selection="single",on_select=lambda e:self.edit_track.set_enabled(bool(e.selection)))
            self.refresh_squad()
            note("Les distances excluent les interruptions et les vitesses aberrantes. Cliquez dans la vidéo pour confirmer une identité sur une portion continue. Aucune reconnaissance faciale.")

    def refresh_squad(self):
        rows=[]
        v=self.view
        ids=set(self.page.inspector.seen)
        ids.update(int(k) for k in v.summary.get("players",{}))
        for key in sorted(ids):
            data=v.summary.get("players",{}).get(str(key),{})
            assigned=v.roster.get("players",{}).get(str(key),{})
            named=bool(assigned.get("name") or assigned.get("number"))
            if self.scope.value!="all" and named!=(self.scope.value=="named"):
                continue
            rows.append(dict(id=key,name=assigned.get("name","—"),number=assigned.get("number","—"),
                             segment=assigned.get("segment","—"),duration=fmt(data.get("seconds")),
                             distance=fmt(data.get("metres") if data.get("valid_s") else None),
                             coverage=fmt(data.get("valid_s")),zones=sum(x>0 for x in data.get("zones",[])) or "—"))
        self.grid.rows=rows
        self.grid.selected.clear()
        self.grid.update()
        self.edit_track.disable()

    def picked(self):
        if self.grid.selected:
            self.open_identity(self.grid.selected[0]["id"])

    def open_identity(self,key):
        self.close()
        if key:
            self.page.inspector.edit(int(key))
        else:
            self.page.inspector.tab("team")

    def study(self):
        if not self.view.camera:
            self.page.command("pause")
        path=self.api.ROOT/"outputs/validation/shots/replays.json"
        if not path.is_file():
            info("Les reconstitutions annotées sont absentes.",True)
            return
        self.saved_review=self.saved_review or self.api.read(path)
        with self.open("Étude des tirs","study"):
            self.review=ShotReview(self.saved_review,self.view.roster)
            self.review.build()

    def tactics(self):
        v=self.view
        with self.open("Tableau tactique","tactics"):
            with box("rowline wrap"):
                modes={"current":"Positions instantanées","heat":"Densité cumulée"}
                self.map_mode=select(modes,"current" if v.session else "heat",self.draw_tactics,"map-mode")
                self.map_team=select({0:"Deux équipes",1:v.roster["home"],2:v.roster["away"]},0,
                                     self.draw_tactics,"map-team")
                ui.space()
                if self.page.db.get("replays"):
                    button("Étude des tirs",self.study,"gps_fixed","open-study","outline")
            with box("study"):
                with box("stackcol"):
                    self.pitch=tag(ui.html("",sanitize=False),"tactical-pitch").classes("drawing")
                    self.pitch_note=note("")
                with box("stackcol"):
                    teams(v.roster)
                    section("Structure collective")
                    self.shape=TeamShape()
                    section("Occupation des zones")
                    self.zonebox=box("zones")
            self.draw_tactics()
            self.event_buttons()

    def draw_tactics(self):
        from types import SimpleNamespace

        from app.graphics import heat_grid, histories
        v=self.view
        frame,history=v.snapshot()
        team=self.map_team.value
        filters={"team":team or None,"player":None}
        enabled={**v.show,"map":True,"heat":False}
        display=SimpleNamespace(roster=v.roster,show=enabled,filters=filters)
        grid=None
        paths=[]
        if self.map_mode.value=="heat":
            if v.session:
                grid=heat_grid(list(v.session.history),filters)
                msg="Densité sur les observations récentes du direct."
            else:
                totals=v.summary.get("heat",{})
                grid=[sum(values) for values in zip(*(g for k,g in totals.items() if not team or int(k)==team))]
                msg="Densité sur l’ensemble des positions calibrées."
            if not any(grid):
                msg="Pas encore de positions calibrées pour cette sélection."
        else:
            msg="Positions à "+clock(v.t,precise=True)
            if frame and enabled["trails"]:
                paths=histories(history,frame,filters)
        self.pitch_note.set_text(msg)
        self.pitch.set_content(pitch_svg(frame,display,v.width,v.height,history,paths,aggregate=grid))
        self.shape.update((frame or {}).get("shape",{}))
        zones=v.summary.get("zones",{})
        if getattr(self,"zone_signature",None)!=(id(self.zonebox),team):
            self.zone_signature=(id(self.zonebox),team)
            self.zonebox.clear()
            with self.zonebox:
                for i in range(12):
                    with box("zone"):
                        for k,z in zones.items():
                            if not team or team==int(k):
                                text(fmt(z[i],0," s"),"number").style("color:"+v.roster["color"+k])
                        if not zones:
                            text("—","muted")

    def event_buttons(self):
        if self.page.signals():
            section("Revoir un tir détecté")
            with box("rowline wrap"):
                for t in self.page.signals():
                    button(clock(t,precise=True),lambda at=t:self.page.replay(at),"replay",style="outline").set_enabled(not self.view.camera)

    def statistics(self):
        v=self.view
        s=v.summary
        with self.open("Statistiques détaillées","stats"):
            if v.session:
                self.performance(v.session.stats.summary())
                note("Les statistiques de la simulation sont consolidées à la fermeture du flux.")
                return
            with box("split"):
                with box("subcard"):
                    section("Couverture vidéo","videocam")
                    pair("Durée",clock(s.get("duration_s")))
                    pair("Analysée",clock(s.get("active_s")))
                    pair("Pistes distinctes",s.get("number_of_tracks","—"))
                    pair("Plans analysés",s.get("main","—"))
                    pair("Images calibrées",s.get("calibrated","—"))
                    pair("Images exclues",s.get("paused","—"))
                with box("subcard"):
                    section("Fiabilité du suivi","analytics")
                    pair("Ballon observé",fmt(s.get("ball_percent_sampled_frames"),1," %"))
                    pair("Absence maximale",fmt(s.get("longest_loss"),1," s"))
                    pair("Longueur médiane",fmt(s.get("median_track_length"),1," obs."))
                    pair("Changements bruts",s.get("raw_team_label_changes","—"))
                    pair("Après consolidation",s.get("team_switches_after_majority_vote","—"))
                    pair("Signaux de tir",len(self.page.signals()))
            if s.get("performance"):
                self.performance(s["performance"])
            poss=s.get("possession")
            if poss:
                teams(v.roster)
                pair("Possession approximative",f"{poss['team1']} % · {poss['team2']} %")
                note("Durée classée · "+fmt(poss["classified_s"],1," s"))
            else:
                note("Possession masquée. La couverture des observations fiables est insuffisante.")
            rows=[]
            for i,entry in enumerate(s.get("timeline",[])):
                for k,data in entry["teams"].items():
                    rows.append(dict(id=f"{i}-{k}",start=clock(entry["start_s"]),
                                     team=v.roster["home" if k=="1" else "away"],
                                     analysed=fmt(entry["active_s"]),valid=fmt(entry["calibrated_s"]),
                                     width=fmt(data.get("block_width_m")),depth=fmt(data.get("block_height_m")),
                                     compact=fmt(data.get("compactness_m")),surface=fmt(data.get("occupied_area_m2"),0)))
            if rows:
                table({"start":"Temps","team":"Équipe","analysed":"Analyse (s)","valid":"Cal. (s)",
                       "width":"Largeur (m)","depth":"Prof. (m)","compact":"Comp. (m)","surface":"Surface (m²)"},rows)
            self.event_buttons()

    def performance(self,stats):
        percentiles=stats.get("latency_percentiles_ms",{})
        section("Mesures du direct","speed")
        with box("split"):
            with box():
                pair("Passages du détecteur",stats.get("analysed",0))
                pair("Cadence moyenne",fmt(stats.get("mean_fps"),2," ips"))
                pair("Suivis intermédiaires",stats.get("tracked",0))
                pair("Écartées avant analyse",stats.get("dropped",0))
                pair("Images manquées au lecteur",stats.get("browser_skipped",0))
            with box():
                pair("Rendus horodatés",stats.get("painted",0))
                pair("Latence médiane",fmt(percentiles.get("50"),0," ms"))
                pair("Latence p95",fmt(percentiles.get("95"),0," ms"))
                pair("Latence maximale",fmt(stats.get("max_latency_ms"),0," ms"))
                pair("Temps écoulé",fmt(stats.get("elapsed_s"),1," s"))
        note("Les images écartées par le détecteur peuvent servir au suivi intermédiaire. La cadence moyenne inclut les pauses de la session.")

    def reports(self):
        v=self.view
        with self.open("Rapports et exports","reports"):
            if v.session:
                self.performance(v.session.stats.summary())
                if v.session.journal:
                    note("Terminez la simulation puis ouvrez son replay pour exporter les observations enregistrées.")
                else:
                    note("Les caméras externes ne sont pas enregistrées. Les exports sont disponibles pour les vidéos de la bibliothèque.")
                return
            if not v.key:
                note("Sélectionnez une analyse pour exporter un rapport.")
                return
            s=v.summary
            section("Vidéo personnalisée","movie")
            note("Le film reprend vos calques, filtres et associations. Le ralenti de révision et la ligne manuelle restent à l’écran.")
            duration=s["duration_s"]
            with box("duo"):
                self.cut_start=number("Début (s)",max(0.,min(v.t,duration-10)),"cut-start",0,duration)
                self.cut_end=number("Fin (s)",min(self.cut_start.value+10,duration),"cut-end",0,duration)
            with box("rowline wrap"):
                button("Générer l’extrait",lambda:self.encode(False),"movie_creation","clip","primary")
                button("Vidéo entière",lambda:self.encode(True),"videocam","full-film","outline")
            self.render_state=note("")
            self.render_bar=progress("render-progress")
            self.render_bar.set_visibility(False)
            self.render_link=box()
            self.compute.origin(v.key)
            section("Fichiers de l’analyse","file_download")
            folder=self.api.job(v.key)
            source=self.api.source(v.key)
            with box("downloads"):
                for filename,label in DOWNLOADS.items():
                    if filename!="rapport.html" and not any((d/filename).is_file() for d in (folder,source)):
                        continue
                    path=f"/api/match/{v.key}/download/{filename}"
                    download(path,label+" · "+filename.rsplit(".",1)[-1].upper(),filename)
            if s.get("source_credit"):
                note(s["source_credit"])
                ui.link("Source · SoccerTrack v2",s["source_url"],new_tab=True)

    async def encode(self, whole):
        v=self.view
        try:
            cfg=self.api.Film(options=v.show,**v.filters,start=0 if whole else self.cut_start.value,
                              end=None if whole else self.cut_end.value)
            if cfg.end is not None and cfg.start>=cfg.end:
                raise ValueError("La fin doit suivre le début de l’extrait.")
            self.render_link.clear()
            state=await self.api.encode(v.key,cfg)
            self.film=(v.key,state["ref"])
            self.film_status()
        except Exception as exc:
            self.render_state.set_text(reason(exc))

    def film_status(self):
        key,ref=self.film
        state=self.api.film_status(key,ref)
        self.render_bar.set_visibility(True)
        self.render_bar.set_value(state.get("progress",0.))
        self.render_state.set_text(state.get("message",""))
        if state["state"] in ("done","error","interrupted"):
            self.film=None
            if state["state"]=="done":
                with self.render_link:
                    download(f"/api/match/{key}/film/{ref}/download","Télécharger le MP4","film.mp4")

    def model(self):
        state=self.api.model_status()
        with self.open("Modèle et performances","model"):
            self.model_label=text(state["message"],"mint strong","model-status")
            receipt=state.get("receipt")
            if receipt:
                test=receipt.get("test",{})
                with box("split"):
                    with box("subcard"):
                        section("Déploiement","memory")
                        pair("Époques",receipt["epoch"])
                        pair("Entrée",str(receipt["size"])+" px")
                        pair("Moteur",receipt.get("backend","ONNX Runtime"))
                        pair("Périphérique",receipt.get("device","CPU"))
                        note(receipt.get("hardware",""))
                    with box("subcard"):
                        section("Images de test","analytics")
                        pair("Joueurs retrouvés par plan",fmt(test.get("mean_matches"),2))
                        pair("Rappel ballon",fmt(test.get("ball_recall"),3))
                        pair("F1 ballon",fmt(test.get("ball_f1"),3))
                        pair("Temps médian",fmt(test.get("median_ms"),1," ms"))
                        pair("Temps p95",fmt(test.get("p95_ms"),1," ms"))
                note("Ces mesures proviennent du jeu d’images de test. La cadence et la latence de la vidéo sont mesurées séparément.")
                if not receipt.get("targets",{}).get("ball_recall_80"):
                    note("L’objectif de 80 % de rappel du ballon reste hors d’atteinte sur ces images.")
            else:
                section("Archive Colab")
                note("Importer football11n.zip pour contrôler les empreintes et comparer les performances avant activation.")
                tag(ui.upload(label="Vérifier et comparer",auto_upload=True,on_upload=self.weights)
                    .props("accept=.zip flat"),"model-upload")
            if self.view.session:
                self.performance(self.view.session.stats.summary())
            elif self.view.summary.get("performance"):
                self.performance(self.view.summary["performance"])
            note("Une probabilité de but exige un mouvement fiable, un terrain calibré et un contexte de tir défendable. Un gardien supposé ou une équipe indéterminée empêchent l’affichage.")

    async def weights(self,event):
        try:
            if event.file.size()!=14121407:
                raise ValueError("Taille de l’archive incorrecte.")
            result=self.api.accept_weights(await event.file.read())
            self.model_label.set_text(result["message"])
        except Exception as exc:
            info(reason(exc),True)

    def update(self):
        now=time.monotonic()
        if self.mode=="study":
            self.review.tick()
        elif self.mode=="tactics" and self.view.playing:
            self.draw_tactics()
        if now-self.read_at<.75:
            return
        self.read_at=now
        self.page.processor.set_text(self.compute.short())
        if self.mode=="reports" and self.film:
            self.film_status()
        if self.mode=="model":
            self.model_label.set_text(self.api.model_status()["message"])
        pending=self.mode=="sources" and self.jobs_pending
        if self.wait_job or pending:
            if self.wait_job:
                state=self.api.status(self.wait_job)
                if state["state"] in ("done","error","interrupted","choice"):
                    info(state.get("message",""),state["state"]!="done")
                    self.wait_job=None
            asyncio.create_task(self.reload_jobs())
