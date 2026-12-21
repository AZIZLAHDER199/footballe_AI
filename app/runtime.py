"""Studio startup, recovery and media checks. No background scheduler is needed."""
import json
import os
from pathlib import Path
import subprocess
import sys
from contextlib import contextmanager
from urllib.request import urlopen
import webbrowser


def compatible(path):
    result=subprocess.run(["ffprobe","-v","error","-select_streams","v:0",
                           "-show_entries","stream=codec_name,width,height,pix_fmt,r_frame_rate,avg_frame_rate",
                           "-of","json",str(path)],capture_output=True,timeout=35)
    if result.returncode:raise ValueError("Vidéo MP4 invalide ou illisible")
    tracks=json.loads(result.stdout).get("streams",[])
    if not tracks or not tracks[0].get('width'): raise ValueError("Aucune piste vidéo lisible")
    track=tracks[0]
    return (track.get('codec_name')=='h264' and track.get('pix_fmt') in ('yuv420p','yuvj420p')
            and track['width']%2==0 and track['height']%2==0
            and track.get('avg_frame_rate')==track.get('r_frame_rate'))


def prepare_media(folder,callback):
    """Keep the source bytes until the browser-compatible copy is complete."""
    source=folder/"source.mp4"
    backup=folder/"original.mp4"
    if source.exists() and compatible(source):
        return
    if source.exists() and not backup.exists():
        source.replace(backup)
    if not backup.exists(): raise ValueError("Source vidéo indisponible")
    tmp=folder/"compatible.tmp.mp4"
    callback("Conversion de la vidéo en H.264")
    cmd=["ffmpeg","-nostdin","-y","-loglevel","error","-threads","2","-i",str(backup),
         "-map","0:v:0","-an","-vf","pad=ceil(iw/2)*2:ceil(ih/2)*2","-fps_mode","cfr",
         "-c:v","libx264","-preset","veryfast","-pix_fmt","yuv420p","-threads","2",
         "-movflags","+faststart",str(tmp)]
    subprocess.run(cmd,check=True)
    if not compatible(tmp):raise ValueError("Échec de conversion vidéo")
    tmp.replace(source)


@contextmanager
def lease(folder):
    """An OS advisory lock is released automatically if the worker dies."""
    marker=folder/"worker.lock"
    with marker.open("a+b") as f:
        if not marker.stat().st_size:
            f.write(b"1")
            f.flush()
        f.seek(0)
        try:
            if os.name=="nt":
                import msvcrt
                msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError:
            yield False
            return
        try: yield True
        finally:
            f.seek(0)
            if os.name=="nt":msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(f,fcntl.LOCK_UN)


def busy(folder):
    if not (folder/"worker.lock").exists():return False
    with lease(folder) as available:return not available


def serve(api,open_browser=False):
    import asyncio
    import uvicorn
    import threading
    import time
    port=int(os.getenv("ONZE_PORT","8765"))
    base=f"http://127.0.0.1:{port}"
    def ready():
        try:
            with urlopen(base+"/api/health",timeout=.8) as response:
                return json.load(response).get("service")=="Onze Football AI"
        except (OSError,ValueError,AttributeError):
            return False
    def show():
        for _ in range(40):
            if ready():
                webbrowser.open_new_tab(base+"/")
                return
            time.sleep(.25)
    if sys.platform=="win32":asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    print("ONZE · "+base+"  |  Ctrl+C pour fermer le serveur",flush=True)
    if open_browser:
        if ready():
            webbrowser.open_new_tab(base+"/")
            return
        threading.Thread(target=show,daemon=True).start()
    uvicorn.run(api,host="127.0.0.1",port=port,log_level="warning",ws_max_size=2600000)
