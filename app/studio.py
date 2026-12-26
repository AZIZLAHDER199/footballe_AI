"""Local Football AI studio. Start with python -m app.studio."""
import asyncio
import base64
import binascii
import hashlib
import hmac
import json
import os
from http.cookies import CookieError,SimpleCookie
from pathlib import Path
from typing import Literal
import re
import secrets
import shutil
import subprocess
import sys
import time
import uuid
from urllib.parse import urlparse

import cv2
from fastapi import FastAPI,HTTPException,Request,UploadFile,WebSocket
from fastapi.responses import FileResponse,HTMLResponse,PlainTextResponse,RedirectResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware
from pydantic import BaseModel,Field

from app.analysis import build,save
from app.report import report
from app.runtime import prepare_media,busy,lease,serve
from app.calibration import LANDMARKS,manual
from app.inputs import youtube_id
from app.live import lightweight,stream
from app.deployment import settings,active_model
from app import colab_job,device

ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
OUT=Path(os.environ.get("ONZE_STORE",str(ROOT/"outputs/studio"))).resolve()
if not OUT.is_relative_to((ROOT/"outputs").resolve()):
    raise ValueError("Invalid local analysis store")
OUT.mkdir(parents=True,exist_ok=True)
DEMOS={"clean":("Plan large","sample/sample_30s.mp4"),"tv":("Résumé TV","sample/tv_botola_0-30.mp4")}
DEMO_MEDIA=ROOT/"sample/demo_10min.mp4"
PUBLIC_HOST=os.environ.get("ONZE_PUBLIC_HOST","").strip().lower()
PUBLIC_USER=os.environ.get("ONZE_PUBLIC_USER","")
PUBLIC_PASSWORD=os.environ.get("ONZE_PUBLIC_PASSWORD","")
if PUBLIC_HOST and not re.fullmatch(r"(?=.{1,253}$)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}",PUBLIC_HOST):
    raise ValueError("ONZE_PUBLIC_HOST must be a hostname without a scheme or port")
if PUBLIC_HOST and (not PUBLIC_USER or not PUBLIC_PASSWORD):
    raise ValueError("ONZE_PUBLIC_USER and ONZE_PUBLIC_PASSWORD are required for public access")
SESSION_COOKIE="onze_session"
SESSION_MAX_AGE=43200
api=FastAPI(title="Onze • Football AI",docs_url=None,redoc_url=None)
api.add_middleware(TrustedHostMiddleware,allowed_hosts=["127.0.0.1","localhost","testserver"]+([PUBLIC_HOST] if PUBLIC_HOST else []))

def credentials_match(username,password):
    return (secrets.compare_digest(username.encode("utf-8"),PUBLIC_USER.encode("utf-8"))
            & secrets.compare_digest(password.encode("utf-8"),PUBLIC_PASSWORD.encode("utf-8")))

def session_signature(expires):
    message=f"{PUBLIC_USER}:{expires}".encode("utf-8")
    return hmac.new(PUBLIC_PASSWORD.encode("utf-8"),message,hashlib.sha256).hexdigest()

def session_token():
    expires=str(int(time.time())+SESSION_MAX_AGE)
    return expires+"."+session_signature(expires)

def session_authenticated(value):
    cookies=SimpleCookie()
    try:
        cookies.load(value)
    except CookieError:
        return False
    cookie=cookies.get(SESSION_COOKIE)
    if not cookie:
        return False
    expires,separator,signature=cookie.value.partition(".")
    if not separator or not expires.isdigit() or int(expires)<=int(time.time()):
        return False
    return secrets.compare_digest(signature,session_signature(expires))

def authenticated(value,cookie=""):
    scheme,separator,encoded=value.partition(" ")
    if separator and scheme.lower()=="basic":
        try:
            username,password=base64.b64decode(encoded,validate=True).decode("utf-8").split(":",1)
        except (binascii.Error,UnicodeDecodeError,ValueError):
            pass
        else:
            if credentials_match(username,password):
                return True
    return session_authenticated(cookie)

class PublicAuthMiddleware:
    def __init__(self,app):
        self.app=app

    async def __call__(self,scope,receive,send):
        if PUBLIC_HOST and scope["type"] in ("http","websocket"):
            headers=dict(scope["headers"])
            authorization=headers.get(b"authorization",b"").decode("latin1")
            cookie=headers.get(b"cookie",b"").decode("latin1")
            if not authenticated(authorization,cookie):
                if scope["type"]=="http":
                    if scope.get("path")=="/login" and scope.get("method") in ("GET","POST"):
                        await self.app(scope,receive,send)
                        return
                    if scope.get("path")=="/" and scope.get("method")=="GET":
                        response=RedirectResponse("/login",status_code=303,headers={"Cache-Control":"no-store"})
                        await response(scope,receive,send)
                        return
                    response=PlainTextResponse("Authentification requise",status_code=401,
                                               headers={"WWW-Authenticate":'Basic realm="ONZE Studio"'})
                    await response(scope,receive,send)
                else:
                    await send({"type":"websocket.close","code":1008})
                return
        await self.app(scope,receive,send)

api.add_middleware(PublicAuthMiddleware)
running={}
gpu=device.Monitor()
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

def login_page(error=False):
    message='<p class="error">Identifiants invalides.</p>' if error else ""
    page=f"""<!doctype html>
<html lang="fr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Connexion · ONZE Studio</title>
<style>
body{{margin:0;min-height:100vh;display:grid;place-items:center;background:#141a21;color:#eef4f3;
font:16px system-ui,sans-serif}}main{{box-sizing:border-box;width:min(380px,calc(100% - 32px));padding:30px;
background:#202831;border:1px solid #39444e;border-radius:14px}}h1{{margin:0 0 8px;font-size:24px}}
p{{color:#b6c2c9}}label{{display:block;margin-top:18px}}input{{box-sizing:border-box;width:100%;margin-top:7px;
padding:12px;border:1px solid #52616c;border-radius:7px;background:#141a21;color:inherit;font:inherit}}
button{{width:100%;margin-top:24px;padding:12px;border:0;border-radius:7px;background:#1bd59c;
color:#141a21;font:700 16px system-ui;cursor:pointer}}.error{{color:#ff929d}}
</style><main><h1>ONZE Studio</h1><p>Connectez-vous pour continuer.</p>{message}
<form method="post" action="/login"><label for="username">Identifiant</label>
<input id="username" name="username" autocomplete="username" required>
<label for="password">Mot de passe</label><input id="password" name="password" type="password"
autocomplete="current-password" required><button type="submit">Se connecter</button></form></main></html>"""
    return HTMLResponse(page,status_code=401 if error else 200,headers={"Cache-Control":"no-store"})

@api.get("/login")
def login():
    if not PUBLIC_HOST:
        return RedirectResponse("/",status_code=303)
    return login_page()

@api.post("/login")
async def login_submit(request:Request):
    if not PUBLIC_HOST:
        raise HTTPException(404)
    form=await request.form()
    username,password=form.get("username"),form.get("password")
    if not isinstance(username,str) or not isinstance(password,str) or not credentials_match(username,password):
        return login_page(error=True)
    response=RedirectResponse("/",status_code=303,headers={"Cache-Control":"no-store"})
    response.set_cookie(SESSION_COOKIE,session_token(),max_age=SESSION_MAX_AGE,path="/",secure=True,
                        httponly=True,samesite="strict")
    return response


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
    elif data.get("state") in ("choice","colab","video"):
        state=data["state"]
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
                   "observations.csv","performance.json","colab.json"}:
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


def obtain(key,d,cfg):
    """Make the exact video that will be analysed available on this computer."""
    if cfg.get("url") and not video(key).exists() and not (d/"original.mp4").is_file():
        from app.inputs import youtube
        progress(d,"running",.01,"Import YouTube")
        youtube(cfg["url"],video(key),cfg["start"],cfg["duration"])
    prepare_media(d,lambda msg:progress(d,"running",.02,msg))


def model_spec(cfg):
    if cfg.get("fast"):
        spec=settings()
        spec.pop("generic")
        spec.update(name=Path(spec["file"]).stem,role="player",enabled=True)
        return spec
    from app.model_registry import enabled_model,load_registry
    return enabled_model(load_registry(ROOT/"models/registry.yaml"))


def registry_path(d,cfg):
    if not cfg.get("fast"):return ROOT/"models/registry.yaml"
    save(d/"registry.yaml",dict(models=[model_spec(cfg)]))
    return d/"registry.yaml"


def worker(key):
    d=job(key)
    processor=os.environ.get("ONZE_DEVICE") or None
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
            obtain(key,d,cfg)
            if not (d/"stats.json").is_file():
                progress(d,"running",.03,"Chargement du modèle")
                from app.pipeline import Pipeline
                pipe=Pipeline(registry_path(d,cfg),device=processor)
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
                     step=read(source(key)/"stats.json")["step_frames"],cuda=processor!="cpu")
        progress(d,"running",.91,"Calcul tactique")
        previous=read(d/"summary.json",{})
        build(video(key),source(key),d,previous.get("manual"),tv=cfg["mode"]=="tv" and not previous.get("manual"))
        progress(d,"done",1,"Analyse disponible")
    except Exception as exc:
        if processor!="cpu" and device.gpu_failure(exc):
            reason=device.explain(exc)
            progress(d,"choice",0,reason+" La progression est conservée. Choisissez Google Colab ou le CPU.")
            save(d/"gpu-failure.json",dict(reason=reason))
        else:
            progress(d,"error",0,str(exc)[:240])
        raise


async def run_job(key,processor):
    async with lock:
        d=job(key)
        with (d/"worker.log").open("ab") as f:
            proc=subprocess.Popen([sys.executable,"-u","-m","app.studio","--worker",key],
                        env=dict(os.environ,ONZE_STORE=str(OUT),PYTHONUTF8="1",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
                                 ONZE_DEVICE=processor),
                        stdout=f,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            await asyncio.to_thread(proc.wait)
        failure=read(d/"gpu-failure.json")
        if failure:
            (d/"gpu-failure.json").unlink()
            gpu.failed(failure["reason"])


def launch(key,processor="cpu"):
    d=job(key)
    if key in running or busy(d): return status(key)
    progress(d,"queued",0,"En attente")
    task=asyncio.create_task(run_job(key,processor))
    running[key]=task
    task.add_done_callback(lambda t:running.pop(key,None))
    return status(key)


async def begin(key):
    """Follow the saved preference. Stop and ask when no local GPU can do the work."""
    d=job(key)
    if key in running or busy(d): return status(key)
    choice=read(d/"config.json",{}).get("device") or device.preference(OUT)
    if key in DEMOS or (d/"stats.json").is_file():
        # Detection is finished. Only the pitch model could still use a GPU.
        return launch(key,"cuda" if choice!="cpu" and (gpu.snapshot() or {}).get("ok") else "cpu")
    if choice=="cpu":return launch(key,"cpu")
    if choice=="colab":
        progress(d,"choice",0,"Google Colab est sélectionné. Votre accord est nécessaire avant l’export.")
        return status(key)
    found=await asyncio.to_thread(gpu.result)
    if found["ok"]:return launch(key,"cuda")
    if key not in running:progress(d,"choice",0,found["reason"]+" Choisissez où analyser cette vidéo.")
    return status(key)


@api.post("/api/match/{key}/resume")
async def resume(key:str):
    return await begin(key)


class Choice(BaseModel):
    device:Literal["cuda","cpu"]

@api.post("/api/match/{key}/start")
async def start(key:str,body:Choice):
    """Run on this computer. A CPU choice is remembered for this analysis only."""
    d=job(key)
    if key in DEMOS or key in running or busy(d):raise HTTPException(409,"Analyse en cours")
    if body.device=="cuda" and not (await asyncio.to_thread(gpu.result))["ok"]:
        raise HTTPException(409,"Le GPU n’est pas utilisable.")
    if body.device=="cpu":save(d/"config.json",{**read(d/"config.json",{}),"device":"cpu"})
    return launch(key,body.device)


def device_status():
    mode=device.preference(OUT)
    found=gpu.snapshot()
    return dict(mode=mode,modes=device.MODES,gpu=found,label=device.label(mode,found))

@api.get("/api/device")
def device_info():
    return device_status()

class Preference(BaseModel):
    mode:Literal["auto","cuda","cpu","colab"]

@api.put("/api/device")
def device_choice(body:Preference):
    device.set_preference(OUT,body.mode)
    return device_status()

@api.post("/api/device/test")
async def device_test():
    gpu.start()
    await asyncio.to_thread(gpu.result)
    return device_status()


@api.post("/api/match/{key}/estimate")
async def estimate(key:str):
    """Measure a few frames on this CPU. They are kept for the analysis."""
    d=job(key)
    if key in DEMOS or key in running or busy(d) or (d/"stats.json").exists():raise HTTPException(409,"Analyse en cours")
    before=read(d/"status.json",{})
    async with lock:
        try:
            cfg=read(d/"config.json",{})
            await asyncio.to_thread(obtain,key,d,cfg)
            return await asyncio.to_thread(device.child,"estimate",d,"--registry",registry_path(d,cfg),timeout=600)
        except (RuntimeError,ValueError,OSError,subprocess.SubprocessError) as exc:
            raise HTTPException(422,"Estimation impossible. "+str(exc)[:160])
        finally:
            if key not in running:save(d/"status.json",before)


class Consent(BaseModel):
    consent:bool=False

@api.post("/api/match/{key}/colab")
async def colab_export(key:str,body:Consent):
    """Create a local ZIP. The studio itself never sends it anywhere."""
    d=job(key)
    if not body.consent:raise HTTPException(422,"Votre accord est nécessaire : la vidéo quittera cet ordinateur.")
    cfg=read(d/"config.json",{})
    if key in DEMOS or cfg.get("kind")=="simulation":raise HTTPException(409,"Cette analyse ne peut pas être exportée.")
    if key in running or busy(d):raise HTTPException(409,"Analyse en cours")
    before=read(d/"status.json",{})
    try:
        async with lock:
            version=await asyncio.to_thread(colab_job.revision)
            await asyncio.to_thread(obtain,key,d,cfg)
            manifest=await asyncio.to_thread(colab_job.export,d,model_spec(cfg),cfg["mode"],
                                             d/"colab"/f"onze-{key}.zip",version["commit"])
    except (RuntimeError,ValueError,OSError,subprocess.SubprocessError) as exc:
        save(d/"status.json",before)
        raise HTTPException(422,str(exc)[:240])
    if (d/"summary.json").exists():save(d/"status.json",before)
    else:progress(d,"colab",0,"Travail prêt. En attente des résultats Colab.")
    return dict(key=key,models=manifest["models"],**version)

@api.get("/api/match/{key}/colab/job.zip")
def colab_download(key:str):
    path=job(key)/"colab"/f"onze-{key}.zip"
    if not path.is_file():raise HTTPException(404)
    return FileResponse(path,filename=path.name,media_type="application/zip")

@api.get("/api/colab/notebook")
def colab_notebook():
    return FileResponse(ROOT/"notebooks/Onze_Colab.ipynb",filename="Onze_Colab.ipynb",media_type="application/json")


async def import_results(path):
    """Check a results archive, then let the usual worker skip the detection."""
    async with lock:
        key,missing=await asyncio.to_thread(colab_job.receive,path,OUT,lambda k:k in running or busy(job(k)))
    if missing:
        progress(job(key),"video",0,"Résultats vérifiés. Ajoutez la vidéo analysée pour terminer.")
        return status(key)
    shutil.rmtree(job(key)/"colab",ignore_errors=True)
    return launch(key,"cpu")

async def import_video(key,path):
    async with lock:
        await asyncio.to_thread(colab_job.attach_video,job(key),path)
    return launch(key,"cpu")

async def received(file,action):
    folder=OUT/".incoming"
    folder.mkdir(exist_ok=True)
    tmp=folder/(uuid.uuid4().hex+".upload")
    try:
        with tmp.open("wb") as out:
            while block:=await file.read(1024**2):out.write(block)
        return await action(tmp)
    except (ValueError,OSError) as exc:
        raise HTTPException(422,str(exc)[:240])
    finally:tmp.unlink(missing_ok=True)

@api.post("/api/colab/results")
async def colab_results(file:UploadFile):
    return await received(file,import_results)

@api.post("/api/match/{key}/colab/video")
async def colab_video(key:str,file:UploadFile):
    job(key)
    return await received(file,lambda path:import_video(key,path))


@api.post("/api/import")
async def upload(file:UploadFile, mode:Literal["tv","fixed"]="tv", fast:bool=False):
    if not (file.filename or "").lower().endswith(".mp4"): raise HTTPException(400,"Choisissez un fichier MP4")
    key=uuid.uuid4().hex[:12]
    d=OUT/key
    d.mkdir()
    with (d/"source.mp4").open("wb") as out:
        while block:=await file.read(1024**2): out.write(block)
    save(d/"config.json",dict(label=file.filename[:80],mode=mode,fast=fast))
    return await begin(key)


@api.post("/api/youtube")
async def link(body:Link):
    try: ident=youtube_id(body.url)
    except ValueError as e: raise HTTPException(400,str(e))
    key=uuid.uuid4().hex[:12]
    d=OUT/key
    d.mkdir()
    save(d/"config.json",dict(label="YouTube · "+ident,**body.model_dump()))
    return await begin(key)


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
        gpu.start()
        serve(api,"--open" in sys.argv)
