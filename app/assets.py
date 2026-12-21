"""Fetch public evaluation and calibration assets. Never send footage to a server."""
import argparse
import hashlib
import time
from pathlib import Path
import requests

PITCH = ("https://huggingface.co/SzymonKulpinski/football-pitch-detection-onnx/"
         "resolve/43bbb4cae8fd525e4dbdc91f456262c7c67dbe45/football-pitch-detection.onnx")
SHA = "49a3363bd132752d4b96751ab4b69eadcd5135f65fae0cc43d81ed2537b44484"


def sha256(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(url, path, expected=None):
    path = Path(path)
    if path.exists() and (not expected or sha256(path)==expected):
        print('OK',path,flush=True)
        return path
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix(path.suffix+".part")
    for attempt in range(8):
        start=tmp.stat().st_size if tmp.exists() else 0
        try:
            print("Fetch",path,start,flush=True)
            headers = {"Range":f"bytes={start}-"} if start else {}
            with requests.get(url,headers=headers,timeout=(20,120),stream=True) as r:
                r.raise_for_status()
                if r.status_code == 206 and not r.headers.get('Content-Range','').startswith(f'bytes {start}-'):
                    raise ValueError("Range mismatch")
                if r.headers.get('Content-Type','').startswith("text/html"):
                    raise ValueError("HTML response")
                with tmp.open('ab' if r.status_code==206 else 'wb') as h:
                    for chunk in r.iter_content(262144):
                        h.write(chunk)
            digest=sha256(tmp)
            if expected and expected!=digest:
                tmp.unlink()
                raise ValueError("Invalid SHA-256")
            tmp.replace(path)
            print("Saved",path,path.stat().st_size,digest,flush=True)
            return path
        except (ValueError,requests.RequestException) as e:
            if attempt==7:
                raise RuntimeError(str(path)+" failed") from e
            print(type(e).__name__,flush=True)
            time.sleep(min(3*(attempt+1),20))


def get_metrica():
    base = "https://raw.githubusercontent.com/metrica-sports/sample-data/master/data/"
    for game in (1,2):
        for kind in ('RawEventsData','RawTrackingData_Home_Team','RawTrackingData_Away_Team'):
            name=f"Sample_Game_{game}"
            filename=f"{name}_{kind}.csv"
            fetch(base+name+"/"+filename,Path("datasets/metrica")/filename)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('assets',nargs='+',choices=['pitch','metrica','base'])
    for action in parser.parse_args().assets:
        if action=='pitch':
            fetch(PITCH,'models/pitch.onnx',SHA)
        if action=='metrica':
            get_metrica()
        if action=='base':
            fetch("https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt",
                  "models/yolo11n.pt")
