"""Device choice, job export, the Colab runner and checked imports. No GPU or network is used."""
import errno
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import zipfile

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import assets, colab_job, device, studio
from app.analysis import save
from app.checkpoint import digest
from app.colab_job import JobError
from app.pipeline import Pipeline

COMMIT = "a" * 40
KEY = "0123456789ab"
READY = dict(ok=True, name="Test GPU", reason="", memory_gb=15.)
ABSENT = dict(ok=False, name=None, reason="Aucun GPU NVIDIA détecté.")
BOX = {"class": "player", "confidence": .95, "bbox": [10, 12, 25, 40]}


def film(path, frames=20, shade=120):
    raw = np.full((frames, 96, 128, 3), (12, shade, 20), np.uint8)
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "bgr24",
                    "-video_size", "128x96", "-framerate", "10", "-i", "pipe:0", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", str(path)], input=raw.tobytes(), check=True)
    return path


class Bench:
    """One PC store, one Drive and one Colab work folder below a temporary directory."""
    def __init__(self, root, monkeypatch, mode="fixed"):
        self.root, self.mode = root, mode
        self.store, self.drive, self.colab = root/"pc", root/"drive", root/"colab"
        for folder in (self.store/KEY, self.drive/"models", self.colab, root/"models"):
            folder.mkdir(parents=True)
        (root/"models/best.pt").write_bytes(b"weights")
        shutil.copy(root/"models/best.pt", self.drive/"models")
        (self.drive/"models/pitch.onnx").write_bytes(b"pitch")
        monkeypatch.setattr(assets, "SHA", digest(self.drive/"models/pitch.onnx"))
        monkeypatch.setattr(colab_job, "ROOT", root)
        monkeypatch.setattr(colab_job, "git", lambda *a: COMMIT)
        monkeypatch.setattr(colab_job, "RESERVE", 0)
        monkeypatch.chdir(self.colab)
        self.folder = self.store/KEY
        film(self.folder/"source.mp4")
        save(self.folder/"config.json", dict(label="Zidane contre Ronaldo.mp4", mode=mode, fast=False))
        save(self.folder/"roster.json", dict(home="Secret FC", away="Autre FC", players={}))
        self.job = self.drive/"jobs"/f"onze-{KEY}.zip"
        self.calls = 0

    def export(self):
        spec = dict(name="best-yolo", role="player", file="models\\best.pt", input_size=96, threshold=.25,
                    classes=["ball", "goalkeeper", "player", "referee"], backend="openvino", device="GPU")
        return colab_job.export(self.folder, spec, self.mode, self.job, COMMIT)

    def pipeline(self, registry, stop=None, error=None):
        pipe = Pipeline.__new__(Pipeline)
        pipe.device = 0
        pipe.model_config = json.loads(Path(registry).read_text())["models"][0]

        def infer(_):
            self.calls += 1
            if stop and self.calls > stop:
                raise error
            return [dict(BOX), dict(BOX, **{"class": "ball"}, bbox=[60, 50, 64, 54])]
        pipe._infer = infer
        return pipe

    @staticmethod
    def pitch(video, out, notify, step):
        (out/"pitch").mkdir(exist_ok=True)
        for second in range(2):
            save(out/"pitch"/f"{second*10}.json", dict(confidence=.1, points=[[1., 2., .1]]*32))
            notify(second)

    def run(self, **options):
        options = dict(dict(gpu=lambda: READY, pipeline=self.pipeline, pitch=self.pitch), **options)
        return colab_job.run(self.job, self.drive, self.colab/"work", **options)


@pytest.fixture
def bench(tmp_path, monkeypatch):
    return Bench(tmp_path, monkeypatch)


@pytest.fixture
def results(bench):
    bench.export()
    return bench.run()


def rewrite(source, target, change=None, extra=None, drop=(), raw=None):
    """Copy an archive while altering some members."""
    with zipfile.ZipFile(source) as a, zipfile.ZipFile(target, "w") as b:
        for item in a.infolist():
            if item.filename in drop:
                continue
            data = a.read(item)
            if change and item.filename in change:
                data = change[item.filename](data)
            b.writestr(item.filename, data)
        for name, data in (extra or {}).items():
            b.writestr(name, data)
    return target


def contents(folder):
    return {p.relative_to(folder).as_posix(): digest(p) for p in Path(folder).rglob("*") if p.is_file()}


# Device ------------------------------------------------------------------------------

@pytest.fixture
def server(tmp_path, monkeypatch):
    store = tmp_path/"store"
    (store/KEY).mkdir(parents=True)
    save(store/KEY/"config.json", dict(label="Match", mode="fixed", fast=False))
    monkeypatch.setattr(studio, "OUT", store)
    started = []

    def launch(key, processor="cpu"):
        started.append((key, processor))
        studio.progress(studio.job(key), "queued", 0, "En attente")
        return studio.status(key)
    monkeypatch.setattr(studio, "launch", launch)

    def use(answer):
        monkeypatch.setattr(studio, "gpu", device.Monitor(lambda: answer))
    use(ABSENT)
    client = TestClient(studio.api)
    client.store, client.started, client.gpu = store, started, use
    return client


def test_working_gpu_is_used_without_question(server):
    server.gpu(READY)
    server.post(f"/api/match/{KEY}/resume")
    assert server.started == [(KEY, "cuda")]
    assert server.get("/api/device").json()["label"] == "GPU · Test GPU"


def test_missing_gpu_asks_and_cpu_choice_is_remembered(server):
    state = server.post(f"/api/match/{KEY}/resume").json()
    assert state["state"] == "choice" and not server.started
    assert server.get("/api/library").json()["jobs"][0]["state"] == "choice"
    assert server.post(f"/api/match/{KEY}/start", json=dict(device="cuda")).status_code == 409
    assert server.post(f"/api/match/{KEY}/start", json=dict(device="cpu")).status_code == 200
    server.post(f"/api/match/{KEY}/resume")
    assert server.started == [(KEY, "cpu")] * 2


def test_colab_can_be_selected_on_a_pc_with_a_gpu(server):
    server.gpu(READY)
    assert server.put("/api/device", json=dict(mode="colab")).json()["label"] == "Google Colab"
    assert server.post(f"/api/match/{KEY}/resume").json()["state"] == "choice"
    assert not server.started


def test_gpu_result_is_never_saved(server):
    server.gpu(READY)
    server.post("/api/device/test")
    server.put("/api/device", json=dict(mode="cuda"))
    assert json.loads((server.store/"preferences.json").read_text()) == {"device": "cuda"}
    assert server.put("/api/device", json=dict(mode="tpu")).status_code == 422
    (server.store/"preferences.json").write_text("broken")
    assert device.preference(server.store) == "auto"


def test_probe_reports_a_driver_that_only_claims_to_work(monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: "Broken GPU")

    class Net:
        def __init__(self, *_, **__): pass
        def predict(self, *_, **__): raise RuntimeError("CUDA error: no kernel image is available")
    import ultralytics
    monkeypatch.setattr(ultralytics, "YOLO", Net)
    answer = device.probe()
    assert not answer["ok"] and answer["name"] == "Broken GPU"


def test_gpu_failure_keeps_detections_for_another_device(bench, tmp_path):
    registry = tmp_path/"registry.json"
    save(registry, dict(models=[dict(name="x", file=str(tmp_path/"models/best.pt"), input_size=96, threshold=.2)]))
    out = tmp_path/"local"
    pipe = bench.pipeline(registry, 4, RuntimeError("CUDA out of memory. Tried to allocate"))
    with pytest.raises(device.DeviceFailure, match="Mémoire"):
        pipe.run(bench.folder/"source.mp4", out)
    pipe = bench.pipeline(registry)
    pipe.device = "cpu"
    assert pipe.run(bench.folder/"source.mp4", out)["cache_hits"] == 4


def test_ordinary_errors_are_not_blamed_on_the_gpu():
    assert not device.gpu_failure(FileNotFoundError("gpu.pt"))
    assert not device.gpu_failure(RuntimeError("Lecture incomplète du fichier vidéo"))


def test_worker_offers_a_choice_after_a_gpu_failure(bench, monkeypatch):
    class Failing:
        def __init__(self, *_, **__): raise device.DeviceFailure("GPU indisponible.")
    monkeypatch.setattr(studio, "OUT", bench.store)
    monkeypatch.setattr("app.pipeline.Pipeline", Failing)
    monkeypatch.setenv("ONZE_DEVICE", "cuda")
    with pytest.raises(device.DeviceFailure):
        studio.worker(KEY)
    state = studio.status(KEY)
    assert state["state"] == "choice" and "conservée" in state["message"]


# Export ------------------------------------------------------------------------------

def test_refusal_creates_nothing(server):
    before = contents(server.store)
    for body in ({}, {"consent": False}):
        assert server.post(f"/api/match/{KEY}/colab", json=body).status_code == 422
    assert contents(server.store) == before
    assert server.get(f"/api/match/{KEY}/colab/job.zip").status_code == 404


def test_job_holds_only_what_colab_needs(bench):
    bench.export()
    with zipfile.ZipFile(bench.job) as archive:
        assert set(archive.namelist()) == {"job.json", "source.mp4"}
        raw = archive.read("job.json").decode()
    data = json.loads(raw)
    assert data["video"]["sha256"] == digest(bench.folder/"source.mp4") and data["commit"] == COMMIT
    assert data["model"]["file"] == "models/best.pt" and "backend" not in data["model"]
    for private in ("Zidane", "Secret", "label", str(bench.root), bench.root.as_posix(), "\\\\"):
        assert private not in raw


def test_export_needs_the_same_weights(bench):
    (bench.root/"models/best.pt").unlink()
    with pytest.raises(JobError, match="Modèle manquant"):
        bench.export()
    assert not bench.job.exists()


# Colab -------------------------------------------------------------------------------

def test_runner_stops_without_gpu_or_model(bench):
    bench.export()
    with pytest.raises(JobError, match="GPU"):
        bench.run(gpu=lambda: ABSENT)
    (bench.drive/"models/best.pt").write_bytes(b"other weights")
    with pytest.raises(JobError, match="SHA-256"):
        bench.run()
    (bench.drive/"models/best.pt").unlink()
    with pytest.raises(JobError, match="Onze/models"):
        bench.run()
    assert not bench.calls


def test_runner_requires_the_exported_commit(bench, monkeypatch):
    bench.export()
    monkeypatch.setattr(colab_job, "git", lambda *a: "b" * 40)
    with pytest.raises(JobError, match="version du code"):
        bench.run()


def test_disconnected_job_resumes_on_a_new_machine(bench, monkeypatch):
    monkeypatch.setattr(colab_job.Progress, "tick", lambda self, *_: self.save())
    bench.export()
    with pytest.raises(ConnectionError):
        bench.run(pipeline=lambda r: bench.pipeline(r, 7, ConnectionError()))
    assert colab_job.readable_database(bench.drive/"progress"/KEY/"detections.sqlite3")
    shutil.rmtree(bench.colab/"work")
    bench.calls = 0
    result = bench.run()
    assert 0 < bench.calls < 10
    with zipfile.ZipFile(result) as archive:
        data = json.loads(archive.read("results.json"))
        assert json.loads(archive.read("stats.json"))["input"] == "source.mp4"
    assert data["device"]["name"] == "Test GPU" and data["performance"]["frames"] == 10
    assert not (bench.drive/"progress"/KEY).exists()
    assert bench.run() == result  # nothing is calculated twice


def test_gpu_memory_error_saves_progress(bench):
    bench.export()
    with pytest.raises(JobError, match="progression est enregistrée"):
        bench.run(pipeline=lambda r: bench.pipeline(r, 5, RuntimeError("CUDA out of memory")))
    db = sqlite3.connect(bench.drive/"progress"/KEY/"detections.sqlite3")
    assert db.execute("SELECT COUNT(*) FROM samples").fetchone()[0] == 5
    db.close()


def test_full_drive_has_a_clear_message(bench, monkeypatch):
    bench.export()

    def full(*_):
        raise OSError(errno.ENOSPC, "No space left on device")
    with monkeypatch.context() as patch:
        patch.setattr(colab_job.shutil, "copyfile", full)
        with pytest.raises(JobError, match="Google Drive est plein"):
            colab_job.put(bench.job, bench.drive/"results/x.zip")
    monkeypatch.setattr(colab_job, "RESERVE", 10**18)
    with pytest.raises(JobError, match="Espace insuffisant"):
        bench.run()


# Import ------------------------------------------------------------------------------

def test_import_and_local_statistics(bench, results, monkeypatch):
    assert colab_job.receive(results, bench.store) == (KEY, False)
    assert json.loads((bench.folder/"config.json").read_text(encoding="utf8"))["label"].startswith("Zidane")
    monkeypatch.setattr(studio, "OUT", bench.store)
    monkeypatch.setattr("app.pipeline.Pipeline", None)  # a detection would fail here
    monkeypatch.setenv("ONZE_DEVICE", "cpu")
    studio.worker(KEY)
    client = TestClient(studio.api)
    data = client.get(f"/api/match/{KEY}").json()
    assert data["state"] == "done" and data["summary"]["ball_percent_sampled_frames"] == 100
    for name in ("rapport.html", "annotated.mp4", "raw.csv", "tracks.csv", "colab.json"):
        assert client.get(f"/api/match/{KEY}/download/{name}").status_code == 200


def test_tv_job_brings_its_calibration(tmp_path, monkeypatch):
    bench = Bench(tmp_path, monkeypatch, "tv")
    bench.export()
    result = bench.run()
    colab_job.receive(result, bench.store)
    assert {p.name for p in (bench.folder/"pitch").iterdir()} == {"0.json", "10.json"}
    partial = rewrite(result, tmp_path/"partial.zip", drop=("pitch/0.json", "pitch/10.json"))
    with pytest.raises(JobError):
        colab_job.receive(partial, bench.store)


def test_import_on_another_machine_needs_the_right_video(bench, results, tmp_path):
    other = tmp_path/"other-pc"
    other.mkdir()
    key, missing = colab_job.receive(results, other)
    assert key == KEY and missing and not (other/KEY/"stats.json").exists()
    with pytest.raises(JobError, match="pas la vidéo"):
        colab_job.attach_video(other/KEY, film(tmp_path/"wrong.mp4", shade=90))
    assert not (other/KEY/"source.mp4").exists() and (other/KEY/"colab-pending").is_dir()
    colab_job.attach_video(other/KEY, bench.job)  # the job ZIP contains the video
    assert digest(other/KEY/"source.mp4") == digest(bench.folder/"source.mp4")
    assert (other/KEY/"stats.json").exists() and not (other/KEY/"colab-pending").exists()


def test_other_video_under_the_same_key_is_refused(bench, results):
    film(bench.folder/"source.mp4", shade=100)
    before = contents(bench.store)
    with pytest.raises(JobError, match="autre vidéo"):
        colab_job.receive(results, bench.store)
    assert contents(bench.store) == before


def test_finished_analysis_is_never_replaced(bench, results):
    save(bench.folder/"summary.json", dict(done=True))
    before = contents(bench.folder)
    key, missing = colab_job.receive(results, bench.store)
    assert key != KEY and not missing and contents(bench.folder) == before
    assert (bench.store/key/"stats.json").exists()


def test_failed_swap_restores_previous_files(bench, results, monkeypatch):
    (bench.folder/"tracks.csv").write_text("previous")
    before = contents(bench.store)

    def fail(path, _):
        raise OSError("disk removed")
    monkeypatch.setattr(colab_job, "save", fail)
    with pytest.raises(OSError):
        colab_job.receive(results, bench.store)
    assert contents(bench.store) == before


def replaced(name, value):
    def change(raw):
        return json.dumps({**json.loads(raw), name: value}).encode()
    return change


@pytest.mark.parametrize("extra", ["../evil.py", "/etc/evil", "C:/evil", "pitch\\1.json", "pitch/../stats.json",
                                   "model.pkl", "weights.pt", "source.mp4", "pitch/a.json", "folder/"])
def test_unsafe_or_unexpected_members_are_refused(bench, results, tmp_path, extra):
    # zipfile cleans a backslash when writing on Windows. Put it back in the raw bytes.
    safe = extra.replace("\\", "#")
    bad = rewrite(results, tmp_path/"bad.zip", extra={safe: b"x"})
    bad.write_bytes(bad.read_bytes().replace(safe.encode(), extra.encode()))
    before = contents(bench.root)
    with pytest.raises(JobError, match="refusée"):
        colab_job.receive(bad, bench.store)
    assert contents(bench.root) == before


@pytest.mark.parametrize("change,message", [
    ({"results.json": replaced("format", 99)}, "Version de format"),
    ({"results.json": replaced("kind", "other")}, "bon type"),
    ({"results.json": replaced("job", "../../up")}, "invalide"),
    ({"results.json": lambda raw: b"{broken"}, "illisible"),
    ({"tracks.csv": lambda raw: raw + b" "}, "modifié ou endommagé"),
])
def test_altered_results_are_refused(bench, results, tmp_path, change, message):
    before = contents(bench.store)
    with pytest.raises(JobError, match=message):
        colab_job.receive(rewrite(results, tmp_path/"bad.zip", change), bench.store)
    assert contents(bench.store) == before


def signed(results, target, name, change):
    """Alter one file and update its listed fingerprint, as a hostile author would."""
    import hashlib
    with zipfile.ZipFile(results) as archive:
        data = change(archive.read(name))
        manifest = json.loads(archive.read("results.json"))
    manifest["files"][name]["sha256"] = hashlib.sha256(data).hexdigest()
    return rewrite(results, target, {name: lambda _: data, "results.json": lambda _: json.dumps(manifest).encode()})


@pytest.mark.parametrize("name,change", [
    ("stats.json", lambda raw: raw.replace(b'"frames": 20', b'"frames": 21')),
    ("stats.json", lambda raw: raw.replace(b'"duration_s": 2.0', b'"duration_s": NaN')),
    ("tracks.csv", lambda raw: raw.replace(b"player", b"<b>")),
    ("detections.sqlite3", lambda raw: b"not a database"),
    ("annotated.mp4", lambda raw: raw[:200]),
])
def test_consistent_fingerprints_do_not_hide_bad_content(bench, results, tmp_path, name, change):
    bad = signed(results, tmp_path/"bad.zip", name, change)
    with pytest.raises(ValueError):
        colab_job.receive(bad, bench.store)
    assert not (bench.folder/"stats.json").exists()


def test_damaged_missing_and_oversized_archives(bench, results, tmp_path, monkeypatch):
    broken = tmp_path/"broken.zip"
    broken.write_bytes(results.read_bytes()[:-400])
    with pytest.raises(JobError, match="endommagée"):
        colab_job.receive(broken, bench.store)
    raw = bytearray(results.read_bytes())
    with zipfile.ZipFile(results) as archive:
        item = archive.getinfo("annotated.mp4")
        raw[item.header_offset + 60 + len(item.filename)] ^= 255
    broken.write_bytes(raw)
    with pytest.raises(JobError, match="endommagée"):
        colab_job.receive(broken, bench.store)
    with pytest.raises(JobError, match="incomplète"):
        colab_job.receive(rewrite(results, broken, drop=("stats.json",)), bench.store)
    monkeypatch.setitem(colab_job.LIMITS, "annotated.mp4", 100)
    with pytest.raises(JobError, match="volumineux"):
        colab_job.receive(results, bench.store)
    assert not (bench.folder/"stats.json").exists()


def test_api_import_reports_errors_and_missing_video(bench, results, server):
    assert server.post("/api/colab/results", files={"file": ("x.zip", b"nothing")}).status_code == 422
    with results.open("rb") as f:
        shutil.rmtree(server.store/KEY)
        state = server.post("/api/colab/results", files={"file": ("r.zip", f)}).json()
    assert state["state"] == "video" and not server.started
    with bench.job.open("rb") as f:
        assert server.post(f"/api/match/{KEY}/colab/video", files={"file": ("j.zip", f)}).status_code == 200
    assert server.started == [(KEY, "cpu")]
    assert not list((server.store/".incoming").iterdir())


def test_comparison_of_identical_runs(bench, results):
    colab_job.receive(results, bench.store)
    report = colab_job.compare(bench.folder, bench.folder)
    assert report["boxes"] == [20, 20] and report["matched"] == 20 and report["mean_iou"] == 1


def test_notebook_is_thin_and_has_no_outputs():
    book = json.loads((studio.ROOT/"notebooks/Onze_Colab.ipynb").read_text(encoding="utf8"))
    code = [cell for cell in book["cells"] if cell["cell_type"] == "code"]
    assert len(code) <= 3 and all(not c["outputs"] and c["execution_count"] is None for c in code)
    for cell in code:
        compile("".join(line for line in cell["source"] if line[0] not in "%!"), "notebook", "exec")
