"""Local Football AI studio. Start with python -m app.studio."""
import asyncio
import json
import os
from pathlib import Path
from typing import Literal
import re
import shutil
import subprocess
import sys
import time
import uuid
from urllib.parse import urlparse

import cv2
from fastapi import FastAPI,HTTPException,Request,UploadFile,WebSocket
from fastapi.responses import FileResponse,HTMLResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware
from pydantic import BaseModel,Field

from app.analysis import build,save
from app.report import report
from app.runtime import prepare_media,busy,lease,serve
from app.calibration import LANDMARKS,manual
from app.inputs import youtube_id
from app.live import lightweight,stream
from app.deployment import settings,active_model

ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
OUT=Path(os.environ.get("ONZE_STORE",str(ROOT/"outputs/studio"))).resolve()
if not OUT.is_relative_to((ROOT/"outputs").resolve()):
    raise ValueError("Invalid local analysis store")
OUT.mkdir(parents=True,exist_ok=True)
DEMOS={"clean":("Plan large","sample/sample_30s.mp4"),"tv":("Résumé TV","sample/tv_botola_0-30.mp4")}
DEMO_MEDIA=ROOT/"sample/demo_10min.mp4"
api=FastAPI(title="Onze • Football AI",docs_url=None,redoc_url=None)
api.add_middleware(TrustedHostMiddleware,allowed_hosts=["127.0.0.1","localhost","testserver"])
running={}
lock=asyncio.Lock()
live_lock=asyncio.Lock()

def allowed(req):
    origin=req.headers.get("origin")
    return not origin or (urlparse(origin).netloc==req.headers.get("host") and urlparse(origin).scheme in ("http","https"))

@api.middleware("http")
async def local(request:Request,call_next):
    if request.method!="GET" and not allowed(request):
        return HTMLResponse("Origine interdite",status_code=403)
    return await call_next(request)


def read(p,default=None):
    if not p.exists(): return default
    return json.loads(p.read_text(encoding="utf8"))


def job(key):
    if key not in DEMOS and not re.fullmatch("[0-9a-f]{12}",key):
        raise HTTPException(404)
    dest=OUT/key
    if not dest.is_dir(): raise HTTPException(404)
    return dest


def source(key):
    return ROOT/"outputs"/key if key in DEMOS else job(key)


def video(key):
    if key in DEMOS:
        return ROOT/DEMOS[key][1]
    d=job(key)
    if read(d/"config.json",{}).get("kind")=="simulation":
        return DEMO_MEDIA
    return d/"source.mp4"


@api.get("/api/demo.mp4")
def simulation_video():
    if not DEMO_MEDIA.is_file():
        raise HTTPException(404,"Extrait de démonstration indisponible")
    return FileResponse(DEMO_MEDIA, media_type="video/mp4")


def status(key):
    folder=job(key)
    data=read(folder/"status.json",{})
    label=DEMOS[key][0] if key in DEMOS else read(folder/"config.json",{}).get("label","Analyse")
    if key in running or (data.get("state")=="running" and busy(folder)):
        state=data.get("state","queued")
    elif (folder/"summary.json").exists():
        state="done"
    else:
        state="error" if data.get("state")=="error" else "interrupted"
    return {**data,"key":key,"label":label,"state":state,"demo":key in DEMOS}


class Person(BaseModel):
    segment:int|None=Field(default=None,ge=1)
    name:str=Field(default="",max_length=45)
    number:str=Field(default="",max_length=4)

class Roster(BaseModel):
    home:str=Field(default="Équipe A",max_length=45)
    away:str=Field(default="Équipe B",max_length=45)
    color1:str=Field(default="#68beff",pattern="^#[0-9a-fA-F]{6}$")
    color2:str=Field(default="#ffa66a",pattern="^#[0-9a-fA-F]{6}$")
    players:dict[int,Person]=Field(default_factory=dict,max_length=2000)

class Link(BaseModel):
    url:str
    start:float=Field(default=0,ge=0,le=86400)
    duration:float=Field(default=120,ge=1,le=14400)
    mode:Literal["tv","fixed"]="tv"
    fast:bool=False

@api.get("/api/health")
def health():
    return dict(service="Onze Football AI",version=3)

@api.get("/api/library")
def library():
    keys=[k for k in DEMOS if (OUT/k).is_dir()]
    keys.extend(d.name for d in sorted(OUT.iterdir(),key=lambda f:-f.stat().st_mtime) if re.fullmatch("[0-9a-f]{12}",d.name) and (d/"config.json").is_file())
    return dict(replays=(ROOT/"outputs/validation/shots/replays.json").is_file(),
                deployment=model_status(),jobs=[status(k) for k in keys],landmarks=LANDMARKS.tolist(),light=Path(lightweight()).name)

@api.get("/api/shots")
def examples():
    path=ROOT/"outputs/validation/shots/replays.json"
    if not path.is_file():raise HTTPException(404)
    return FileResponse(path,media_type="application/json")


@api.get("/api/match/{key}")
def info(key:str):
    d=job(key)
    return dict(**status(key),summary=read(d/"summary.json"),roster=read(d/"roster.json",Roster().model_dump()))

@api.get("/api/match/{key}/frames/{chunk}")
def frames(key:str,chunk:int):
    p=job(key)/f"sample-{chunk}.json"
    if not p.exists(): raise HTTPException(404)
    return FileResponse(p,media_type="application/json",headers={"Cache-Control":"no-store"})

@api.put("/api/match/{key}/roster")
def roster(key:str,data:Roster):
    dest=job(key)
    save(dest/"roster.json",data.model_dump())
    save(dest/"names.json",{str(k):p.name for k,p in data.players.items() if p.name})
    return data

@api.get("/api/match/{key}/media")
def media(key:str):
    path=video(key)
    if not path.is_file(): raise HTTPException(404)
    return FileResponse(path,media_type="video/mp4")

@api.get("/api/match/{key}/download/{name}")
def download(key:str,name:str):
    dest=job(key)
    if name in {"annotated.mp4","tracks.csv","stats.json","contact_sheet.jpg","tracker.json"}:
        p=source(key)/name
    elif name in {"summary.json","raw.csv","positions.csv","roster.json","names.json",
                   "observations.csv","performance.json"}:
        p=dest/name
    elif name=="rapport.html":
        s=read(dest/"summary.json")
        if not s: raise HTTPException(404)
        ro=read(dest/"roster.json",Roster().model_dump())
        page=report(s,ro)
        return HTMLResponse(page,headers={"Content-Disposition":'attachment; filename="rapport.html"'})
    else: raise HTTPException(404)
    if not p.is_file(): raise HTTPException(404)
    return FileResponse(p,filename=p.name)


def progress(d,state,value,text,eta_s=None):
    save(d/"status.json",dict(state=state,progress=round(value,3),message=text,eta_s=eta_s))


def worker(key):
    d=job(key)
    cv2.setNumThreads(1)
    try:
        cfg=read(d/"config.json")
        if key in DEMOS:
            cfg={"mode":"tv"}
        elif cfg.get("kind")=="simulation":
            from app.journal import archive
            archive(d)
            return
        else:
            if cfg.get("url") and not video(key).exists() and not (d/"original.mp4").is_file():
                from app.inputs import youtube
                progress(d,"running",.01,"Import YouTube")
                youtube(cfg["url"],video(key),cfg["start"],cfg["duration"])
            prepare_media(d,lambda msg:progress(d,"running",.02,msg))
            if not (d/"stats.json").is_file():
                progress(d,"running",.03,"Chargement du modèle")
                from app.pipeline import Pipeline
                registry=ROOT/"models/registry.yaml"
                if cfg.get("fast"):
                    spec=settings()
                    spec.pop("generic")
                    spec.update(name=Path(spec["file"]).stem,role="player",enabled=True)
                    registry=d/"registry.yaml"
                    save(registry,dict(models=[spec]))
                pipe=Pipeline(registry)
                pipe.tv=cfg["mode"]=="tv"
                started=time.monotonic()
                pipe.progress=lambda v: progress(d,"running",.05+.5*v,"Détection et suivi",
                     round((time.monotonic()-started)*(1-v)/v) if .005<v<1 else None)
                pipe.render_progress=lambda v:progress(d,"running",.55+.12*v,"Encodage du film annoté")
                pipe.run(video(key),d)
                del pipe
        if cfg["mode"]=="tv" and (ROOT/"models/pitch.onnx").exists():
            from app.pitch_cache import generate
            progress(d,"running",.68,"Repérage du terrain")
            generate(video(key),d,notify=lambda v:progress(d,"running",.68+.22*v,"Calibration TV"),
                     step=read(source(key)/"stats.json")["step_frames"])
        progress(d,"running",.91,"Calcul tactique")
        previous=read(d/"summary.json",{})
        build(video(key),source(key),d,previous.get("manual"),tv=cfg["mode"]=="tv" and not previous.get("manual"))
        progress(d,"done",1,"Analyse disponible")
    except Exception as exc:
        progress(d,"error",0,str(exc)[:240])
        raise


async def run_job(key):
    async with lock:
        d=job(key)
        with (d/"worker.log").open("ab") as f:
            proc=subprocess.Popen([sys.executable,"-u","-m","app.studio","--worker",key],
                        env=dict(os.environ,ONZE_STORE=str(OUT),PYTHONUTF8="1",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1"),
                        stdout=f,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            await asyncio.to_thread(proc.wait)


def launch(key):
    if key in running or busy(job(key)): return status(key)
    progress(job(key),"queued",0,"En attente")
    task=asyncio.create_task(run_job(key))
    running[key]=task
    task.add_done_callback(lambda t:running.pop(key,None))
    return status(key)


@api.post("/api/match/{key}/resume")
async def resume(key:str):
    return launch(key)


@api.post("/api/import")
async def upload(file:UploadFile, mode:Literal["tv","fixed"]="tv", fast:bool=False):
    if not (file.filename or "").lower().endswith(".mp4"): raise HTTPException(400,"Choisissez un fichier MP4")
    key=uuid.uuid4().hex[:12]
    d=OUT/key
    d.mkdir()
    with (d/"source.mp4").open("wb") as out:
        while block:=await file.read(1024**2): out.write(block)
    save(d/"config.json",dict(label=file.filename[:80],mode=mode,fast=fast))
    return launch(key)


@api.post("/api/youtube")
async def link(body:Link):
    try: ident=youtube_id(body.url)
    except ValueError as e: raise HTTPException(400,str(e))
    key=uuid.uuid4().hex[:12]
    d=OUT/key
    d.mkdir()
    save(d/"config.json",dict(label="YouTube · "+ident,**body.model_dump()))
    return launch(key)


@api.post("/api/match/{key}/calibrate")
async def calibrate(key:str,points:list[dict[str,float]]):
    d=job(key)
    s=read(d/"summary.json")
    if not s or key in running or busy(d): raise HTTPException(409,"Analyse en cours")
    if s.get("mode")=="simulation":
        raise HTTPException(409,"Le panorama dispose de sa propre calibration.")
    if points:
        if not 5<=len(points)<=40 or any(set(p)!={"u","v","x","y"} for p in points):
            raise HTTPException(422,"Cinq points distincts minimum")
        cal=manual(points,(s['height'],s['width']))
        if not cal.valid: raise HTTPException(422,cal.reason)
    async with lock:
        cfg=read(d/"config.json",{"mode":"tv"})
        await asyncio.to_thread(build,video(key),source(key),d,points,not points and cfg["mode"]=="tv")
    return info(key)


model_task=None
MODEL_DIR=ROOT/"outputs/training/football11n"


@api.get("/api/model")
def model_status():
    state=read(MODEL_DIR/"status.json",{})
    deployed=active_model()
    if deployed:return dict(state="active",message=f"Football11n validé · {deployed['size']} px",receipt=deployed)
    if model_task and not model_task.done():
        evidence=read(MODEL_DIR/"comparison.json",{})
        return dict(state="busy",message=f"Évaluation locale · {len(evidence.get('val',{}))} / 6 tailles")
    if state.get("state")=="busy":
        return dict(state="interrupted",message="Évaluation interrompue. Réimportez la même archive pour reprendre.")
    return state or dict(state="missing",message="Le modèle spécialisé n’est pas encore installé.")


async def evaluate_bundle(archive):
    async with lock:
        d=MODEL_DIR
        try:
            with (d/"validation.log").open("ab") as f:
                proc=subprocess.Popen([sys.executable,"-u","-m","app.compare",str(archive),"--deploy"],
                        env=dict(os.environ,PYTHONUTF8="1",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1"),
                        stdout=f,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
                code=await asyncio.to_thread(proc.wait)
            if code:raise ValueError("Évaluation interrompue. Consultez validation.log.")
            if active_model():progress(d,"active",1.,"Modèle validé pour la prochaine session.")
            else:progress(d,"rejected",1.,"Les contrôles ont échoué. Détecteur actuel conservé.")
        except Exception as exc:progress(d,"error",0.,str(exc)[:140])


@api.post("/api/model")
async def model_import(file:UploadFile):
    if active_model() or (model_task and not model_task.done()):return model_status()
    if file.size!=14121407:raise HTTPException(422,"Taille différente de l’archive Colab attendue.")
    return accept_weights(await file.read(14121408))


def accept_weights(data):
    import hashlib
    from app.compare import BUNDLE
    global model_task
    if active_model() or (model_task and not model_task.done()):return model_status()
    if hashlib.sha256(data).hexdigest()!=BUNDLE:raise HTTPException(422,"Empreinte SHA-256 incorrecte.")
    if model_task and not model_task.done():return model_status()
    MODEL_DIR.mkdir(parents=True,exist_ok=True)
    archive=MODEL_DIR/"football11n.zip"
    tmp=archive.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(archive)
    progress(MODEL_DIR,"busy",0.,"Vérification des poids")
    model_task=asyncio.create_task(evaluate_bundle(archive))
    return model_status()



class Film(BaseModel):
    options:dict[str,bool]=Field(max_length=16)
    team:int|None=Field(default=None,ge=1,le=2)
    player:int|None=Field(default=None,ge=1)
    start:float=Field(default=0,ge=0,allow_inf_nan=False)
    end:float|None=Field(default=None,gt=0,allow_inf_nan=False)


exports={}


def film_dir(key,ref):
    if not re.fullmatch("[0-9a-f]{20}",ref):raise HTTPException(404)
    return job(key)/"exports"/ref


def film_status(key,ref):
    path=film_dir(key,ref)
    data=read(path/"status.json")
    if not data:raise HTTPException(404)
    if data["state"] in ("running","queued") and (key,ref) not in exports:
        data.update(state="interrupted",message="Export interrompu. Relancez les mêmes réglages pour reprendre.")
    return {**data,"ref":ref}


async def film_task(key,ref,config):
    from app.export import render
    d=film_dir(key,ref)
    def notify(v):
        progress(d,"running",v,"Encodage")
    try:
        async with lock:
            notify(0.)
            count=await asyncio.to_thread(render,video(key),job(key),d,config,notify)
            progress(d,"done",1.,f"{count} images")
    except Exception as e:
        progress(d,"error",0.,str(e)[:180])
    finally:exports.pop((key,ref),None)


@api.post("/api/match/{key}/film")
async def encode(key:str,params:Film):
    from app.export import plan
    d=job(key)
    if status(key)["state"]!="done":raise HTTPException(409,"Analyse indisponible")
    roster=read(d/"roster.json",Roster().model_dump())
    ref,config=plan(d,roster,params.model_dump())
    path=film_dir(key,ref)
    if not (path/"film.mp4").exists() and (key,ref) not in exports:
        path.mkdir(parents=True,exist_ok=True)
        save(path/"settings.json",config)
        progress(path,"queued",0,"En attente")
        exports[key,ref]=asyncio.create_task(film_task(key,ref,config))
    return film_status(key,ref)


@api.get("/api/match/{key}/film/{ref}")
def film_progress(key:str,ref:str):
    return film_status(key,ref)


@api.get("/api/match/{key}/film/{ref}/download")
def film_download(key:str,ref:str):
    p=film_dir(key,ref)/"film.mp4"
    if not p.is_file():raise HTTPException(404)
    return FileResponse(p,filename="Onze-"+key+".mp4",media_type="video/mp4")



class Geometry(BaseModel):
    width:int=Field(ge=1,le=16384)
    height:int=Field(ge=1,le=16384)
    points:list[dict[str,float]]=Field(min_length=5,max_length=40)

@api.post("/api/geometry")
def geometry(data:Geometry):
    if any(set(p)!={"u","v","x","y"} for p in data.points):
        raise HTTPException(422,"Repères invalides")
    cal=manual(data.points,(data.height,data.width))
    if not cal.valid: raise HTTPException(422,cal.reason)
    return cal.as_dict()


@api.websocket("/live")
async def live(ws:WebSocket):
    if not allowed(ws) or live_lock.locked():
        await ws.close(code=1008)
        return
    async with live_lock: await stream(ws)


if "--worker" not in sys.argv:
    from app.studio_ui import install
    install(sys.modules[__name__])

if __name__=="__main__":
    if "--worker" in sys.argv:
        task_key=sys.argv[-1]
        with lease(job(task_key)) as acquired:
            if acquired:worker(task_key)
    else:
        serve(api,"--open" in sys.argv)
