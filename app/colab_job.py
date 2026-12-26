"""Prepare an analysis for Google Colab, run it there and check what comes back.

Nothing here opens a connection from the studio. The user carries two ZIP files:
a job (video and settings) and its results (detections, calibration, annotated film).
Names, rosters, file names, links and local paths never enter a job.

Google Drive layout, below MyDrive/Onze:
    models/    weights, uploaded once
    jobs/      job archives made by the studio
    progress/  automatic checkpoints, removed when a job is complete
    results/   archives to download and import
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
import errno
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import sqlite3
import stat
import statistics
import subprocess
import time
from uuid import uuid4
import zipfile

from app import assets
from app.analysis import save
from app.checkpoint import digest
from app.device import DeviceFailure, explain, gpu_failure, probe

ROOT = Path(__file__).resolve().parents[1]
FORMAT = 1
FOLDERS = ("models", "jobs", "progress", "results")
KEY = re.compile("[0-9a-f]{12}")
SHA = re.compile("[0-9a-f]{64}")
COMMIT = re.compile("[0-9a-f]{40}")
MODEL = re.compile(r"models/[A-Za-z0-9_.-]{1,80}\.(pt|onnx)")
PITCH = re.compile(r"pitch/\d{1,9}\.json")
MB, GB = 1024**2, 1024**3
RESERVE = 512 * MB
LIMITS = {"results.json": 8 * MB, "stats.json": 512 * MB, "tracks.csv": 2 * GB, "tracker.json": MB,
          "contact_sheet.jpg": 40 * MB, "annotated.mp4": 24 * GB, "detections.sqlite3": 4 * GB}
JOB_LIMITS = {"job.json": MB, "source.mp4": 24 * GB}
PITCH_LIMIT = 256 * 1024
ENTRIES = 20000
CLASSES = {"player", "goalkeeper", "referee", "ball"}
TRACK_FIELDS = ["frame", "time_s", "track_id", "team", "class", "confidence", "x1", "y1", "x2", "y2"]
PUBLIC = {"models/pitch.onnx": assets.PITCH, "models/yolo11n.pt": assets.BASE}


class JobError(ValueError):
    """A problem the user can act on. The message is shown as it is, in French."""


def strict_json(data):
    def refuse(_):
        raise ValueError("Non-finite number")
    return json.loads(data, parse_constant=refuse)


def require(condition, message):
    if not condition:
        raise JobError(message)


def need_space(folder, size, where="ce PC"):
    free = shutil.disk_usage(folder).free
    require(free >= size + RESERVE, f"Espace insuffisant sur {where} : {(size + RESERVE) / GB:.1f} Go "
                                    f"nécessaires, {free / GB:.1f} Go libres.")


# Archives ---------------------------------------------------------------------------

def inspect(archive, limit_of):
    """Refuse a member before anything is written. Return the accepted entries."""
    entries = archive.infolist()
    require(0 < len(entries) <= ENTRIES, "Archive refusée : nombre de fichiers anormal.")
    seen = set()
    for item in entries:
        name = item.orig_filename
        limit = limit_of(name)
        kind = stat.S_IFMT(item.external_attr >> 16)
        # Only exact expected names pass, so "..", drive letters and "\" are all refused here.
        require(limit is not None and name == item.filename and kind in (0, stat.S_IFREG),
                "Archive refusée : fichier inattendu ou chemin interdit.")
        require(name not in seen, "Archive refusée : fichier en double.")
        require(not item.flag_bits & 1, "Archive refusée : fichier chiffré.")
        require(item.file_size <= limit, f"Archive refusée : {name} est trop volumineux.")
        seen.add(name)
    return entries


def extract(archive, entries, folder):
    for item in entries:
        target = folder / item.filename
        target.parent.mkdir(parents=True, exist_ok=True)
        # zipfile stops at the announced size and verifies the CRC at the end.
        with archive.open(item) as src, target.open("wb") as dst:
            shutil.copyfileobj(src, dst, MB)


@contextmanager
def opened(path):
    try:
        with zipfile.ZipFile(path) as archive:
            yield archive
    except (zipfile.BadZipFile, zipfile.LargeZipFile, EOFError, NotImplementedError) as exc:
        raise JobError("Archive endommagée ou incomplète. Téléchargez-la de nouveau.") from exc
    except OSError as exc:
        if exc.errno in (errno.ENOSPC, errno.EDQUOT):
            raise JobError("Le disque est plein.") from exc
        raise


def write_zip(target, files, text):
    """Media are already compressed. Compress only the text files."""
    tmp = target.with_name(target.name + ".part")
    try:
        with zipfile.ZipFile(tmp, "w", allowZip64=True) as archive:
            for name, data in text.items():
                archive.writestr(name, json.dumps(data, ensure_ascii=False, allow_nan=False, indent=1),
                                 zipfile.ZIP_DEFLATED)
            for name, path in files.items():
                packed = path.suffix in (".mp4", ".jpg")
                archive.write(path, name, zipfile.ZIP_STORED if packed else zipfile.ZIP_DEFLATED)
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)
    return target


# Export on the PC -------------------------------------------------------------------

def git(*args):
    result = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=20,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if result.returncode:
        raise JobError("Le numéro de version Git est introuvable. Installez Onze avec « git clone ».")
    return result.stdout.strip()


def revision():
    """The commit Colab must use, and whether this copy can be reproduced from it."""
    try:
        commit = git("rev-parse", "HEAD")
        clean = not git("status", "--porcelain", "--untracked-files=no", "--", "*.py", "models")
        published = bool(git("branch", "-r", "--contains", "HEAD"))
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise JobError("Git est introuvable sur ce PC.") from exc
    return dict(commit=commit, clean=clean, published=published)


def video_facts(path):
    import cv2
    cap = cv2.VideoCapture(str(path))
    try:
        facts = dict(frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), fps=float(cap.get(cv2.CAP_PROP_FPS)),
                     width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                     height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    finally:
        cap.release()
    require(facts["frames"] > 0 and facts["fps"] > 0, "Vidéo illisible.")
    return facts


def portable(spec):
    """Keep the operating point, not the local inference engine or path separators."""
    fields = ("name", "role", "classes", "input_size", "threshold", "ball_threshold")
    config = {k: spec[k] for k in fields if k in spec}
    return dict(config, file=Path(str(spec["file"]).replace("\\", "/")).as_posix(), enabled=True)


def export(folder, spec, mode, target, commit):
    """Write one job. The caller has already obtained the user's consent."""
    source = folder / "source.mp4"
    require(source.is_file(), "La vidéo de cette analyse est absente.")
    config = portable(spec)
    weights = ROOT / config["file"]
    require(MODEL.fullmatch(config["file"]), "Emplacement du modèle non pris en charge.")
    require(weights.is_file(), f"Modèle manquant : {config['file']}. "
                               "Colab doit utiliser exactement le même fichier.")
    models = [dict(path=config["file"], sha256=digest(weights))]
    if mode == "tv":
        models.append(dict(path="models/pitch.onnx", sha256=assets.SHA))
    target.parent.mkdir(parents=True, exist_ok=True)
    need_space(target.parent, source.stat().st_size)
    manifest = dict(kind="onze-job", format=FORMAT, job=folder.name, commit=commit,
                    video=dict(video_facts(source), sha256=digest(source), bytes=source.stat().st_size),
                    settings=dict(mode=mode, sample_fps=5.0), model=config, models=models)
    check_job(manifest)
    write_zip(target, {"source.mp4": source}, {"job.json": manifest})
    return manifest


def check_common(data, kind):
    try:
        require(data["kind"] == kind, "Ce fichier n’est pas une archive Onze du bon type.")
        require(data["format"] == FORMAT, f"Version de format {data['format']!r} non prise en charge "
                                          f"(attendue : {FORMAT}). Mettez Onze à jour.")
        video = data["video"]
        valid = (KEY.fullmatch(data["job"]) and COMMIT.fullmatch(data["commit"])
                 and SHA.fullmatch(video["sha256"]) and isinstance(video["bytes"], int) and 0 < video["frames"] < 10**8
                 and 0 < video["fps"] < 1000 and data["settings"]["mode"] in ("tv", "fixed")
                 and 0 < data["settings"]["sample_fps"] <= 60
                 and all(MODEL.fullmatch(m["path"]) and SHA.fullmatch(m["sha256"]) for m in data["models"]))
    except (KeyError, TypeError, AttributeError) as exc:
        raise JobError("Description de l’archive incomplète.") from exc
    require(valid, "Description de l’archive invalide.")
    return data


def check_job(data):
    check_common(data, "onze-job")
    model = data.get("model")
    require(isinstance(model, dict) and model.get("file") == data["models"][0]["path"],
            "Description du modèle invalide.")
    return data


def read_job(path, folder):
    with opened(path) as archive:
        entries = inspect(archive, JOB_LIMITS.get)
        require({e.filename for e in entries} == set(JOB_LIMITS), "Archive de travail incomplète.")
        data = parse(archive.read("job.json"))
        check_job(data)
        need_space(folder, archive.getinfo("source.mp4").file_size, "le disque de travail")
        extract(archive, [e for e in entries if e.filename == "source.mp4"], folder)
    require(digest(folder / "source.mp4") == data["video"]["sha256"],
            "La vidéo du travail est endommagée. Déposez de nouveau le ZIP sur Google Drive.")
    return data


def job_summary(path):
    """Read the description of a job without extracting its video."""
    with opened(path) as archive:
        inspect(archive, JOB_LIMITS.get)
        return check_job(parse(archive.read("job.json")))


def parse(raw):
    try:
        data = strict_json(raw)
    except (ValueError, RecursionError) as exc:
        raise JobError("Description de l’archive illisible.") from exc
    require(isinstance(data, dict), "Description de l’archive illisible.")
    return data


# Run on Colab -----------------------------------------------------------------------

def put(source, target):
    """Copy to Drive under a temporary name, then verify the bytes that were written."""
    tmp = target.with_name(target.name + ".part")
    try:
        shutil.copyfile(source, tmp)
        if digest(tmp) != digest(source):
            raise JobError(f"Copie incorrecte sur Google Drive : {target.name}. Relancez le notebook.")
        tmp.replace(target)
    except OSError as exc:
        if exc.errno in (errno.ENOSPC, errno.EDQUOT):
            raise JobError("Google Drive est plein. Libérez de l’espace puis relancez : "
                           "la progression déjà enregistrée sera reprise.") from exc
        raise
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def readable_database(path):
    """Accept only the detector cache: one plain table, no trigger or view."""
    try:
        db = sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True)
        try:
            names = [tuple(row) for row in db.execute(
                "SELECT type,name FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'")]
            columns = [row[1] for row in db.execute("PRAGMA table_info(samples)")]
            return (names == [("table", "samples")] and columns == ["run", "frame", "results", "seconds"]
                    and db.execute("PRAGMA quick_check").fetchone()[0] == "ok")
        finally:
            db.close()
    except sqlite3.Error:
        return False


class Progress:
    """Checkpoints on Drive. Detections use SQLite's own backup, never a raw file copy."""
    def __init__(self, out, remote, every=90.):
        self.out, self.remote, self.every = out, remote, every
        self.saved = time.monotonic()
        self.pitch = 0
        remote.mkdir(parents=True, exist_ok=True)

    def restore(self):
        count = 0
        self.out.mkdir(parents=True, exist_ok=True)
        database = self.remote / "detections.sqlite3"
        if database.is_file() and not (self.out / database.name).exists():
            local = self.out / "restore.tmp"
            shutil.copyfile(database, local)
            if readable_database(local):
                local.replace(self.out / database.name)
                count = 1
            else:
                local.unlink()
                print("Sauvegarde illisible ignorée. La détection recommence.", flush=True)
        pitch = self.remote / "pitch.zip"
        if pitch.is_file():
            try:
                with opened(pitch) as archive:
                    extract(archive, inspect(archive, pitch_limit), self.out)
            except JobError:
                print("Sauvegarde de calibration illisible ignorée.", flush=True)
        for part in sorted(self.remote.glob("parts/*")):
            if part.suffix in (".mp4", ".json"):
                (self.out / "parts").mkdir(exist_ok=True)
                # The renderer checks the fingerprint of every restored part.
                shutil.copyfile(part, self.out / "parts" / part.name)
        return count

    def tick(self, *_):
        if time.monotonic() - self.saved >= self.every:
            self.save()

    def save(self):
        database = self.out / "detections.sqlite3"
        if database.is_file():
            local = self.out / "snapshot.tmp"
            local.unlink(missing_ok=True)
            source, copy = sqlite3.connect(database), sqlite3.connect(local)
            try:
                source.backup(copy)
            finally:
                copy.close()
                source.close()
            put(local, self.remote / database.name)
            local.unlink()
        pitch = sorted((self.out / "pitch").glob("*.json"))
        if len(pitch) > self.pitch:
            local = write_zip(self.out / "pitch.zip", {"pitch/" + p.name: p for p in pitch}, {})
            put(local, self.remote / "pitch.zip")
            local.unlink()
            self.pitch = len(pitch)
        for marker in sorted((self.out / "parts").glob("*.json")):
            # A marker is written once its video part is complete.
            film = marker.with_suffix(".mp4")
            target = self.remote / "parts" / film.name
            if film.is_file() and not (target.is_file() and target.stat().st_size == film.stat().st_size):
                target.parent.mkdir(exist_ok=True)
                put(film, target)
                put(marker, target.with_suffix(".json"))
        self.saved = time.monotonic()


def pitch_limit(name):
    return PITCH_LIMIT if PITCH.fullmatch(name) else None


def obtain_model(entry, drive):
    """Models come from Drive, or from their official public link when there is one."""
    local, name = Path(entry["path"]), Path(entry["path"]).name
    if local.is_file() and digest(local) == entry["sha256"]:
        return
    require(not local.exists(), f"Le fichier {local} existe déjà avec un autre contenu.")
    stored = drive / "models" / name
    local.parent.mkdir(parents=True, exist_ok=True)
    if stored.is_file():
        require(digest(stored) == entry["sha256"],
                f"Le modèle {name} sur Google Drive n’est pas celui du PC (SHA-256 différent). Remplacez-le.")
        shutil.copyfile(stored, local)
        return
    require(entry["path"] in PUBLIC,
            f"Modèle manquant : déposez {name} dans Mon Drive/Onze/models, puis relancez le notebook.")
    print("Téléchargement du modèle public", name, flush=True)
    try:
        assets.fetch(PUBLIC[entry["path"]], local, entry["sha256"])
    except RuntimeError as exc:
        raise JobError(f"Téléchargement de {name} impossible. Réessayez plus tard.") from exc
    put(local, stored)


def versions():
    from importlib.metadata import PackageNotFoundError, version
    found = {"python": platform.python_version()}
    for name in ("torch", "ultralytics", "supervision", "opencv-python", "numpy", "onnxruntime-gpu", "onnxruntime"):
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            pass
    return found


def build_pipeline(registry):
    from app.pipeline import Pipeline
    return Pipeline(registry, device="cuda")


def calibrate(video, out, notify, step):
    from app.pitch_cache import generate
    generate(video, out, notify=notify, step=step)


def run(job, drive, work=Path("outputs/colab"), *, gpu=probe, pipeline=build_pipeline, pitch=calibrate):
    """Analyse one job with the studio's own pipeline and leave a results ZIP on Drive."""
    drive, job = Path(drive), Path(job)
    for name in FOLDERS:
        (drive / name).mkdir(parents=True, exist_ok=True)
    require(job.is_file(), "Aucun travail trouvé. Déposez le ZIP du studio dans Mon Drive/Onze/jobs.")
    state = gpu()
    require(state["ok"], f"{state['reason']} Dans Colab : Exécution > Modifier le type d’exécution > GPU, "
                         "puis Tout exécuter.")
    print("GPU", state["name"], flush=True)
    incoming = Path(work) / "incoming"
    incoming.mkdir(parents=True, exist_ok=True)
    data = read_job(job, incoming)
    key, video = data["job"], data["video"]
    try:
        head = git("rev-parse", "HEAD")
    except JobError:
        head = None
    require(head == data["commit"], "La version du code ne correspond pas au travail. Relancez tout le notebook.")
    result = drive / "results" / f"resultats-{key}.zip"
    if result.is_file():
        with opened(result) as archive:
            if parse(archive.read("results.json")).get("video", {}).get("sha256") == video["sha256"]:
                print("Résultats déjà disponibles", result, flush=True)
                return result
    # Checkpoints, the rendered parts and the final film together.
    need_space(drive, 3 * video["bytes"], "Google Drive")
    need_space(Path(work), 4 * video["bytes"], "le disque de travail")
    for entry in data["models"]:
        obtain_model(entry, drive)
    out = Path(work) / key
    out.mkdir(parents=True, exist_ok=True)
    source = out / "source.mp4"
    (incoming / "source.mp4").replace(source)
    checkpoint = Progress(out, drive / "progress" / key)
    print("Reprise de la progression enregistrée" if checkpoint.restore() else "Nouvelle analyse", flush=True)
    registry = out / "registry.yaml"
    save(registry, dict(models=[data["model"]]))
    started = time.monotonic()
    try:
        pipe = pipeline(registry)
        pipe.tv = data["settings"]["mode"] == "tv"
        pipe.progress = checkpoint.tick
        pipe.render_progress = checkpoint.tick
        stats = pipe.run(source, out, sample_fps=data["settings"]["sample_fps"])
        del pipe
        if data["settings"]["mode"] == "tv":
            pitch(source, out, checkpoint.tick, stats["step_frames"])
    except JobError:
        raise
    except Exception as exc:
        if not gpu_failure(exc):
            raise
        checkpoint.save()
        raise JobError(explain(exc) + " La progression est enregistrée. Relancez le notebook.") from exc
    except KeyboardInterrupt:
        checkpoint.save()
        raise
    checkpoint.save()
    stats["input"] = "source.mp4"
    save(out / "stats.json", stats)
    package(out, data, state, round(time.monotonic() - started, 1), out / result.name)
    put(out / result.name, result)
    shutil.rmtree(checkpoint.remote, ignore_errors=True)
    print("Terminé. Téléchargez ce fichier puis importez-le dans Onze :", result, flush=True)
    return result


def detector_times(database):
    db = sqlite3.connect(f"{Path(database).resolve().as_uri()}?mode=ro", uri=True)
    try:
        return [row[0] for row in db.execute("SELECT seconds FROM samples ORDER BY frame")]
    finally:
        db.close()


def package(out, job, gpu, elapsed, target):
    database = out / "detections.export.sqlite3"
    database.unlink(missing_ok=True)
    source, copy = sqlite3.connect(out / "detections.sqlite3"), sqlite3.connect(database)
    try:
        source.backup(copy)
    finally:
        copy.close()
        source.close()
    files = {name: out / name for name in LIMITS if name not in ("results.json", "detections.sqlite3")}
    files["detections.sqlite3"] = database
    files.update({"pitch/" + p.name: p for p in sorted((out / "pitch").glob("*.json"))})
    times = detector_times(database)
    manifest = dict(kind="onze-results", format=FORMAT, job=job["job"], commit=job["commit"], video=job["video"],
                    settings=job["settings"], models=job["models"], model=job["model"],
                    device=dict(name=gpu["name"], memory_gb=gpu.get("memory_gb")),
                    performance=dict(ms_per_frame=round(1000 * statistics.median(times), 1), frames=len(times),
                                     detector_s=round(sum(times), 1), session_s=elapsed),
                    versions=versions(),
                    files={name: dict(sha256=digest(path), bytes=path.stat().st_size)
                           for name, path in files.items()})
    write_zip(target, files, {"results.json": manifest})
    database.unlink()
    return manifest


# Import on the PC -------------------------------------------------------------------

def results_limit(name):
    return LIMITS.get(name) or pitch_limit(name)


def number(value, low, high):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) \
        and low <= value <= high


def check_stats(stats, data):
    video = data["video"]
    rows = stats["detections_per_frame"]
    step = stats["step_frames"]
    require(stats["frames"] == video["frames"] and isinstance(step, int) and step > 0
            and [r["frame"] for r in rows] == list(range(0, video["frames"], step))
            and all(r["shot"] in ("main", "replay_or_closeup") for r in rows)
            and abs(stats["duration_s"] - video["frames"] / video["fps"]) < .01
            and all(number(s["start_s"], 0, 1e6) and number(s["end_s"], 0, 1e6) and isinstance(s["label"], str)
                    for s in stats["replay_segments"])
            and isinstance(stats["model"], str) and len(stats["model"]) <= 80
            and all(number(stats[k], 0, 1e9) for k in ("ball_percent_sampled_frames", "number_of_tracks",
                    "detection_fps", "team_switches_after_majority_vote", "raw_team_label_changes",
                    "inference_and_pipeline_seconds_per_minute"))
            and (stats["median_track_length"] is None or number(stats["median_track_length"], 0, 1e9))
            and all(stats["players_per_main_frame"][k] is None or number(stats["players_per_main_frame"][k], 0, 1000)
                    for k in ("average", "median", "max")),
            "Statistiques incohérentes avec la vidéo.")
    return {r["frame"] for r in rows}


def check_tracks(path, frames):
    previous = -1
    with path.open(encoding="utf8", newline="") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames == TRACK_FIELDS, "Fichier des pistes invalide.")
        for row in reader:
            frame = int(row["frame"])
            values = [float(row[k]) for k in ("time_s", "confidence", "x1", "y1", "x2", "y2")]
            require(frame in frames and frame >= previous and row["class"] in CLASSES
                    and row["team"] in ("", "1", "2") and int(row["track_id"] or 0) >= 0
                    and all(map(math.isfinite, values)), "Fichier des pistes invalide.")
            previous = frame


def check_content(stage, data):
    """Every value the studio reads later is checked while the files are still isolated."""
    from app.runtime import compatible
    try:
        frames = check_stats(parse((stage / "stats.json").read_bytes()), data)
        parse((stage / "tracker.json").read_bytes())
        check_tracks(stage / "tracks.csv", frames)
        for path in (stage / "pitch").glob("*.json"):
            raw = parse(path.read_bytes())
            require(set(raw) == {"confidence", "points"} and number(raw["confidence"], -1e6, 1e6)
                    and len(raw["points"]) == 32 and all(len(p) == 3 and all(number(v, -1e9, 1e9) for v in p)
                                                         for p in raw["points"]), "Calibration invalide.")
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        if isinstance(exc, JobError):
            raise
        raise JobError("Résultats illisibles ou incomplets.") from exc
    require(readable_database(stage / "detections.sqlite3"), "Base des détections invalide.")
    film = stage / "annotated.mp4"
    require(compatible(film) and video_facts(film)["frames"] == data["video"]["frames"],
            "Vidéo annotée invalide ou incomplète.")


def read_results(path, stage):
    """Validate an archive completely inside its own temporary folder."""
    with opened(path) as archive:
        entries = inspect(archive, results_limit)
        names = {e.filename for e in entries}
        require(set(LIMITS) <= names, "Archive incomplète : des fichiers obligatoires manquent.")
        data = check_common(parse(archive.read("results.json")), "onze-results")
        listed = data.get("files")
        require(isinstance(listed, dict) and set(listed) == names - {"results.json"},
                "La liste des fichiers ne correspond pas à l’archive.")
        require(data["settings"]["mode"] != "tv" or any(PITCH.fullmatch(n) for n in names),
                "Archive incomplète : la calibration TV manque.")
        need_space(stage, sum(e.file_size for e in entries))
        extract(archive, entries, stage)
    for name, facts in listed.items():
        require(isinstance(facts, dict) and digest(stage / name) == facts.get("sha256"),
                f"Fichier modifié ou endommagé : {name}.")
    performance = data.get("performance")
    device = data.get("device")
    require(isinstance(performance, dict) and number(performance.get("ms_per_frame"), 0, 1e7)
            and isinstance(device, dict) and isinstance(device.get("name"), str) and len(device["name"]) <= 120,
            "Description du GPU absente.")
    check_content(stage, data)
    return data


def install(stage, folder, data):
    """Swap files into place. Put the previous files back if any move fails."""
    backup = stage.with_name(stage.name + ".old")
    backup.mkdir()
    names = [n for n in LIMITS if n not in ("results.json", "stats.json")]
    names += ["pitch"] * (stage / "pitch").is_dir() + ["stats.json"]  # stats.json marks completion
    moved = []
    try:
        for name in names:
            if (folder / name).exists():
                (folder / name).replace(backup / name)
                moved.append((name, True))
            else:
                moved.append((name, False))
            (stage / name).replace(folder / name)
        save(folder / "colab.json", {k: data[k] for k in
                                     ("job", "commit", "device", "performance", "models", "versions") if k in data})
    except BaseException:
        for name, existed in reversed(moved):
            current = folder / name
            if current.exists() and (not existed or (backup / name).exists()):
                shutil.rmtree(current) if current.is_dir() else current.unlink()
            if existed and (backup / name).exists():
                (backup / name).replace(current)
        raise
    finally:
        shutil.rmtree(backup, ignore_errors=True)
        shutil.rmtree(stage, ignore_errors=True)


def same_video(path, video):
    return path.is_file() and path.stat().st_size == video["bytes"] and digest(path) == video["sha256"]


def link(source, target):
    try:
        os.link(source, target)
    except OSError:
        need_space(target.parent, source.stat().st_size)
        shutil.copyfile(source, target)


def receive(path, store, active=lambda key: False):
    """Import results. Return the analysis key and whether its video is still needed."""
    stage = store / ".incoming" / uuid4().hex
    stage.mkdir(parents=True)
    try:
        data = read_results(path, stage)
        video, folder = data["video"], store / data["job"]
        if (folder / "source.mp4").is_file():
            require(same_video(folder / "source.mp4", video),
                    "Ces résultats ont été calculés avec une autre vidéo. Rien n’a été modifié.")
            if not (folder / "summary.json").exists() and not active(folder.name):
                install(stage, folder, data)
                return folder.name, False
            origin = folder
        else:
            origin = next((d for d in store.iterdir() if KEY.fullmatch(d.name)
                           and same_video(d / "source.mp4", video)), None)
        # Never touch a finished analysis. Results get an entry of their own.
        key = data["job"] if not folder.exists() else uuid4().hex[:12]
        config = {}
        if origin:
            try:
                config = json.loads((origin / "config.json").read_text(encoding="utf8"))
            except (OSError, ValueError):
                pass
        target = store / key
        target.mkdir()
        try:
            name = str(config.get("label", "Analyse"))[:70] + " · Colab"
            save(target / "config.json", dict(label=name, mode=data["settings"]["mode"], fast=False))
            if origin:
                link(origin / "source.mp4", target / "source.mp4")
                install(stage, target, data)
                return key, False
            save(stage / "results.json", data)
            stage.replace(target / "colab-pending")
            return key, True
        except BaseException:
            shutil.rmtree(target, ignore_errors=True)
            raise
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def attach_video(folder, path):
    """Complete an import with the matching MP4, or with the job ZIP that contains it."""
    pending = folder / "colab-pending"
    require(pending.is_dir(), "Aucun résultat Colab n’attend de vidéo.")
    data = check_common(parse((pending / "results.json").read_bytes()), "onze-results")
    tmp = folder / "source.part"
    try:
        if zipfile.is_zipfile(path):
            with opened(path) as archive:
                entries = inspect(archive, JOB_LIMITS.get)
                item = next((e for e in entries if e.filename == "source.mp4"), None)
                require(item is not None, "Cette archive ne contient pas de vidéo.")
                need_space(folder, item.file_size)
                with archive.open(item) as src, tmp.open("wb") as dst:
                    shutil.copyfileobj(src, dst, MB)
        else:
            need_space(folder, Path(path).stat().st_size)
            shutil.copyfile(path, tmp)
        require(same_video(tmp, data["video"]), "Ce n’est pas la vidéo analysée. Choisissez le MP4 d’origine "
                                                "ou le ZIP de travail créé par le premier PC.")
        tmp.replace(folder / "source.mp4")
    finally:
        tmp.unlink(missing_ok=True)
    install(pending, folder, data)


# Compare two runs -------------------------------------------------------------------

def detections(folder):
    db = sqlite3.connect(f"{(Path(folder) / 'detections.sqlite3').resolve().as_uri()}?mode=ro", uri=True)
    try:
        return {frame: (json.loads(row), seconds) for frame, row, seconds in
                db.execute("SELECT frame,results,seconds FROM samples ORDER BY frame")}
    finally:
        db.close()


def compare(first, second):
    """Match boxes of the same class on the same frames, at IoU 0.50."""
    from app.evaluate import iou
    a, b = detections(first), detections(second)
    shared = sorted(a.keys() & b.keys())
    require(shared, "Aucune image commune.")
    overlaps, drift = [], []
    totals = [0, 0]
    for frame in shared:
        left, right = a[frame][0], list(b[frame][0])
        totals[0] += len(left)
        totals[1] += len(right)
        for item in left:
            best = max((o for o in right if o["class"] == item["class"]),
                       key=lambda o: iou(item["bbox"], o["bbox"]), default=None)
            if best and iou(item["bbox"], best["bbox"]) >= .5:
                right.remove(best)
                overlaps.append(iou(item["bbox"], best["bbox"]))
                drift.append(abs(item["confidence"] - best["confidence"]))
    report = dict(frames=len(shared), only_first=len(a.keys() - b.keys()), only_second=len(b.keys() - a.keys()),
                  boxes=totals, matched=len(overlaps),
                  mean_iou=round(statistics.fmean(overlaps), 5) if overlaps else None,
                  max_confidence_difference=round(max(drift), 5) if drift else None, runs=[])
    fields = ("ball_percent_sampled_frames", "number_of_tracks", "median_track_length", "raw_team_label_changes",
              "team_switches_after_majority_vote", "device")
    for folder, rows in ((first, a), (second, b)):
        stats = json.loads((Path(folder) / "stats.json").read_text(encoding="utf8"))
        report["runs"].append(dict({k: stats.get(k) for k in fields},
                                   players=stats["players_per_main_frame"]["average"],
                                   ms_per_frame=round(1000 * statistics.median(s for _, s in rows.values()), 1)))
    return report


def main():
    parser = argparse.ArgumentParser(description="Onze jobs on Google Colab")
    actions = parser.add_subparsers(dest="action", required=True)
    runner = actions.add_parser("run", help="Analyse a job. Requires a CUDA GPU")
    runner.add_argument("job", type=Path)
    runner.add_argument("--drive", type=Path, default=Path("/content/drive/MyDrive/Onze"))
    both = actions.add_parser("compare", help="Compare two analysis folders")
    both.add_argument("first", type=Path)
    both.add_argument("second", type=Path)
    args = parser.parse_args()
    try:
        if args.action == "run":
            run(args.job, args.drive)
        else:
            print(json.dumps(compare(args.first, args.second), indent=2))
    except (JobError, DeviceFailure) as exc:
        raise SystemExit("ARRÊT : " + str(exc))


if __name__ == "__main__":
    main()
