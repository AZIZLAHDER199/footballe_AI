"""Device choice, consent and the Google Colab steps. Nothing is sent by these panels."""
from __future__ import annotations

import asyncio
from pathlib import Path
from uuid import uuid4

from nicegui import ui

from app.device import MODES
from app.playback import clock
from app.report import fmt
from app.widgets import box, button, info, note, pair, reason, section, select, tag, text

NOTEBOOK = "https://colab.research.google.com/github/AZIZLAHDER199/footballe_AI/blob/{commit}/notebooks/Onze_Colab.ipynb"
WARNING = ("Avec Google Colab, la vidéo entière quitte cet ordinateur : vous la déposez vous-même sur votre "
           "Google Drive et Google la traite. Les noms, l’effectif, le nom du fichier et les chemins locaux ne sont "
           "pas inclus. Vérifiez que vous avez le droit de partager ces images.")


class ComputePanels:
    def __init__(self, panels):
        self.panels = panels
        self.api = panels.api

    def say(self, message, error=False):
        """Notify through the page: the button or upload box may be gone after a redraw."""
        with self.panels.page.client:
            info(message, error)

    # Device ---------------------------------------------------------------------

    def device(self):
        with self.panels.open("Appareil de calcul", "device"):
            self.active = text("", "mint strong", "device-status")
            self.detail = note("")
            self.mode = select(MODES, self.api.device_status()["mode"], self.change, "device-mode", "Réglage")
            button("Tester le GPU de nouveau", self.retest, "refresh", "device-test", "outline")
            note("Le GPU est testé à chaque démarrage avec une vraie détection. Le résultat n’est jamais conservé.")
            note("Automatique utilise le GPU s’il fonctionne. Sinon, Onze vous demande où analyser la vidéo. "
                 "Le direct reste toujours sur cet ordinateur.")
            self.refresh()

    def refresh(self):
        state = self.api.device_status()
        self.active.set_text(state["label"])
        gpu = state["gpu"]
        self.detail.set_text("Test en cours…" if gpu is None else gpu["reason"] if not gpu["ok"]
                             else f"Test réussi · {gpu['memory_gb']} Go de mémoire")

    def short(self):
        """A few letters for the side bar, always visible."""
        state = self.api.device_status()
        if state["mode"] in ("cpu", "colab"):
            return {"cpu": "CPU", "colab": "Colab"}[state["mode"]]
        if not state["gpu"]:
            return "Test…"
        return "GPU" if state["gpu"]["ok"] else "CPU" if state["mode"] == "auto" else "GPU ✕"

    def change(self, event):
        self.api.device.set_preference(self.api.OUT, event.value)
        self.refresh()

    async def retest(self):
        self.api.gpu.start()
        self.refresh()
        await asyncio.to_thread(self.api.gpu.result)
        if self.panels.mode == "device":
            self.refresh()

    # Local computer or Colab ----------------------------------------------------

    def choose(self, key):
        job = self.api.status(key)
        with self.panels.open("Où analyser cette vidéo ?", "choice"):
            note(job.get("message", ""), "choice-reason")
            with box("split"):
                with box("subcard"):
                    section("Continuer sur ce PC", "computer")
                    note("La vidéo reste sur cet ordinateur.")
                    self.duration = note("Durée inconnue tant qu’elle n’est pas mesurée.", "estimate")
                    self.measure = button("Estimer la durée", lambda: self.estimate(key), "timer", "estimate-go", "outline")
                    button("Continuer sur ce PC", lambda: self.local(key), "play_arrow", "choose-cpu", "primary")
                with box("subcard"):
                    section("Analyser sur Google Colab", "cloud_queue")
                    note(WARNING, "colab-warning")
                    self.consent = tag(ui.checkbox("J’accepte que cette vidéo quitte mon ordinateur",
                                                   on_change=lambda e: self.go.set_enabled(e.value)), "consent")
                    self.go = button("Analyser sur Google Colab", lambda: self.export(key), "archive",
                                     "choose-colab", "primary")
                    self.go.disable()

    async def estimate(self, key):
        self.measure.disable()
        self.duration.set_text("Mesure de quelques images… Cela peut prendre une minute.")
        try:
            data = await self.api.estimate(key)
            message = (f"Environ {clock(data['seconds'])} de détection pour {clock(data['video_s'])} de vidéo "
                       f"({fmt(data['ms_per_frame'] / 1000)} s par image, {data['measured']} images mesurées). "
                       "La calibration et l’encodage s’ajoutent.")
        except Exception as exc:
            message = reason(exc)
        if self.panels.mode == "choice":
            self.duration.set_text(message)
            self.measure.enable()

    async def local(self, key):
        try:
            await self.api.start(key, self.api.Choice(device="cpu"))
            self.panels.wait_job = key
            self.panels.sources()
            await self.panels.reload_jobs()
        except Exception as exc:
            self.say(reason(exc), True)

    async def export(self, key):
        if not self.consent.value:
            return
        self.go.disable()
        self.go.set_text("Préparation du ZIP…")
        try:
            result = await self.api.colab_export(key, self.api.Consent(consent=True))
        except Exception as exc:
            self.say(reason(exc), True)
            if self.panels.mode == "choice":
                self.go.set_text("Analyser sur Google Colab")
                self.go.enable()
            return
        await self.panels.page.catalogue()
        self.steps(key, result)

    def steps(self, key, result=None):
        path = self.api.OUT / key / "colab" / f"onze-{key}.zip"
        if result is None:
            try:
                manifest = self.api.colab_job.job_summary(path)
                result = dict(self.api.colab_job.revision(), commit=manifest["commit"], models=manifest["models"])
            except (ValueError, OSError) as exc:
                self.say(reason(exc), True)
                self.choose(key)
                return
        with self.panels.open("Analyser sur Google Colab", "colab"):
            if not result["clean"]:
                note("⚠ Des fichiers du programme ont été modifiés sur ce PC. Colab utilisera la dernière version "
                     "enregistrée dans Git, sans ces changements.", "colab-dirty")
            if not result["published"]:
                note("⚠ Cette version du programme n’est pas encore sur GitHub. Le notebook ne pourra pas la "
                     "télécharger tant qu’elle n’est pas publiée.", "colab-unpublished")
            section("1. Téléchargez le travail")
            with box("downloads"):
                self.link(f"/api/match/{key}/colab/job.zip", f"Travail · {path.stat().st_size / 1024**2:.0f} Mo", path.name)
                self.link("/api/colab/notebook", "Notebook Colab", "Onze_Colab.ipynb")
            section("2. Déposez les fichiers sur Google Drive")
            note(f"Dans Mon Drive, créez le dossier Onze, puis Onze/jobs. Déposez-y {path.name}.")
            private = [m["path"] for m in result["models"] if m["path"] not in self.api.colab_job.PUBLIC]
            for name in private:
                note(f"La première fois seulement : créez Onze/models et déposez-y {Path(name).name}. "
                     f"Il se trouve ici : {self.api.ROOT / name}")
            section("3. Lancez le notebook")
            if result["published"]:
                ui.link("Ouvrir le notebook dans Colab", NOTEBOOK.format(commit=result["commit"]),
                        new_tab=True).classes("download")
            else:
                note("Sur colab.research.google.com, choisissez Fichier > Importer le notebook.")
            note("Exécution > Modifier le type d’exécution > GPU, puis Exécution > Tout exécuter. "
                 "Autorisez l’accès à votre Drive et gardez l’onglet ouvert.")
            note("Si Colab se déconnecte, relancez « Tout exécuter ». L’analyse reprend à la dernière sauvegarde.")
            section("4. Importez les résultats")
            note(f"Téléchargez Onze/results/resultats-{key}.zip depuis Drive, puis importez-le ici.")
            self.results_upload()

    @staticmethod
    def link(url, title, name):
        element = ui.link(title, url).classes("download").props("download=" + name)
        return tag(element, "download-" + name.replace(".", "-"))

    # Results --------------------------------------------------------------------

    def results_upload(self):
        tag(ui.upload(label="Importer les résultats Colab", auto_upload=True, on_upload=self.results,
                      on_rejected=lambda: self.say("Choisissez le fichier resultats-….zip.", True))
            .props("accept=.zip flat"), "colab-results").classes("fill")

    def video_upload(self, key):
        with self.panels.open("Ajouter la vidéo analysée", "video"):
            note("Les résultats ont été vérifiés, mais leur vidéo n’est pas sur ce PC. Choisissez le même MP4, "
                 "ou le ZIP de travail onze-….zip créé par le premier PC. Son empreinte sera contrôlée.")
            tag(ui.upload(label="Choisir la vidéo ou le ZIP de travail", auto_upload=True,
                          on_upload=lambda event: self.video(key, event)).props("accept=.mp4,.zip flat"),
                "colab-video").classes("fill")

    async def _receive(self, event, action):
        folder = self.api.OUT / ".incoming"
        folder.mkdir(exist_ok=True)
        tmp = folder / (uuid4().hex + ".upload")
        try:
            await event.file.save(tmp)
            self.say("Fichier reçu. Vérification en cours.")
            return await action(tmp)
        except Exception as exc:
            self.say(reason(exc), True)
        finally:
            tmp.unlink(missing_ok=True)

    async def results(self, event):
        state = await self._receive(event, self.api.import_results)
        if not state:
            return
        await self.panels.page.catalogue()
        if state["state"] == "video":
            self.video_upload(state["key"])
        else:
            self.panels.wait_job = state["key"]
            self.panels.sources()
            self.say("Résultats vérifiés. Calcul des statistiques sur ce PC.")

    async def video(self, key, event):
        state = await self._receive(event, lambda path: self.api.import_video(key, path))
        if state:
            self.panels.wait_job = key
            await self.panels.page.catalogue()
            self.panels.sources()

    def origin(self, key):
        """Say where a finished analysis was computed."""
        data = self.api.read(self.api.job(key) / "colab.json")
        if data:
            section("Calculé sur Google Colab", "cloud_done")
            pair("GPU", data["device"]["name"], "colab-gpu")
            pair("Temps par image", f"{data['performance']['ms_per_frame']:.0f} ms", "colab-ms")
