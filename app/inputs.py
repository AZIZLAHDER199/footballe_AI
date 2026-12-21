"""Explicit local media and public YouTube segment handling."""
import argparse
import math
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import parse_qs, urlparse

YOUTUBE={"www.youtube.com","youtube.com","youtu.be","m.youtube.com","www.youtube-nocookie.com"}


def youtube_id(url):
    p=urlparse(url)
    if p.scheme not in {"https","http"} or p.hostname not in YOUTUBE or p.username or p.password:
        raise ValueError("Lien YouTube non reconnu")
    parts=p.path.strip("/").split("/")
    if p.hostname=="youtu.be":
        video=parts[0]
    elif p.path=="/watch":
        video=parse_qs(p.query).get("v",[""])[0]
    elif len(parts)==2 and parts[0] in {"shorts","live","embed"}:
        video=parts[1]
    else:
        video=""
    if not re.fullmatch(r"[a-zA-Z0-9_-]{11}",video):
        raise ValueError("Utilisez le lien d'une vidéo YouTube publique")
    return video


def youtube(url,output=None,start=0.,duration=120.,live=False):
    """Request only the given segment. No accounts, cookies or paid formats."""
    video=youtube_id(url)
    if not math.isfinite(start+duration) or start<0 or not 1<=duration<=14400:
        raise ValueError("Intervalle vidéo invalide")
    args=[sys.executable,"-m","yt_dlp","--ignore-config","--no-cache-dir","--no-playlist",
          "--socket-timeout","25","--retries","3","--js-runtimes","node","--quiet",
          "-f","bv[height<=720][vcodec^=avc1]/b[height<=720][ext=mp4]/bv[height<=720]/b[height<=720]"]
    url="https://www.youtube.com/watch?v="+video
    if live:
        result=subprocess.run(args+["--print","%(live_status)s","--print","%(url)s",url],
                              timeout=100,capture_output=True,text=True)
        lines=result.stdout.strip().splitlines()
        if result.returncode or len(lines)!=2 or lines[0]!="is_live" or not lines[1].startswith("https://"):
            raise RuntimeError("Direct YouTube indisponible. Vérifiez que la chaîne diffuse en ce moment.")
        return lines[1]
    target=Path(output)
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    tmp=target.with_name(target.stem+".extract.mp4")
    result=subprocess.run(args+["--download-sections",f"*{start:.3f}-{start+duration:.3f}",
                         "--no-playlist","--force-keyframes-at-cuts","--downloader-args","ffmpeg_o:-threads 2 -preset veryfast","--remux-video","mp4",
                         "-o",str(tmp),url],timeout=max(360,int(duration*6)),capture_output=True)
    if result.returncode or not tmp.is_file() or tmp.stat().st_size<1024:
        # Only emit the failure category. Downloader output can contain signed media URLs.
        errors=result.stderr.decode(errors="replace")
        cause=next((label for needle,label in [
            ("403","HTTP 403"),("429","HTTP 429"),("Sign in","accès restreint"),
            ("format is not available","format incompatible"),("timed out","délai dépassé"),
            ("ffmpeg","découpage impossible")] if needle in errors),"extraction impossible")
        raise RuntimeError(f"YouTube indisponible ({cause}). Importez le fichier local autorisé.")
    tmp.replace(target)
    return target


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("url")
    cli.add_argument("file")
    cli.add_argument("--start",type=float,default=0)
    cli.add_argument("--duration",type=float,default=120)
    a=cli.parse_args()
    print(youtube(a.url,a.file,a.start,a.duration))
