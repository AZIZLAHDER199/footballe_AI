"""Install only files from a trusted project training run, without unpickling a model."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile


def install(archive, name="football11n", expected=None, root=Path(".")):
    data=Path(archive).read_bytes()
    sha=hashlib.sha256(data).hexdigest()
    if expected and expected.lower()!=sha:
        raise ValueError("Archive hash mismatch")
    report=root/"outputs"/"training"/name
    models=root/"models"
    report.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as fp:
        required={name+".pt",name+".onnx","experiment.json","complete.json","results.csv"}
        hashes=json.loads(fp.read("sha256.json"))
        if not required <= set(fp.namelist()) or required!=set(hashes):
            raise ValueError("Unexpected archive")
        for key in required:
            if fp.getinfo(key).file_size>200*1024**2 or hashlib.sha256(fp.read(key)).hexdigest()!=hashes[key]:
                raise ValueError("Invalid model package")
        for key in sorted(required):
            dest=(models if key.startswith(name+".") else report)/key
            if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest()!=hashes[key]:
                raise FileExistsError(f"Protecting existing file {dest}")
        for key in sorted(required):
            dest=(models if key.startswith(name+".") else report)/key
            tmp=dest.with_suffix(dest.suffix+".tmp")
            tmp.write_bytes(fp.read(key))
            tmp.replace(dest)
        (report/"sha256.json").write_text(json.dumps(dict(bundle=sha,**hashes),indent=2))
    print(json.dumps(dict(bundle=sha,**hashes),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("archive")
    p.add_argument("--sha256")
    p.add_argument("--name",choices=("football11n","ball11n","pitch11n"),default="football11n")
    args=p.parse_args()
    install(args.archive,args.name,args.sha256)
