"""Public keypoint evaluation partition, kept out of player training."""
from pathlib import Path
import requests
from app.assets import fetch

REPO="martinjolif/football-pitch-detection"
REV="73488ede6158cbfe05aa7a8e471fc5041eceba8b"


def main():
    response=requests.get(f"https://huggingface.co/api/datasets/{REPO}/revision/{REV}",timeout=30)
    response.raise_for_status()
    root=Path("datasets/pitch")
    for entry in response.json()["siblings"]:
        name=entry["rfilename"]
        if not (name.startswith("data/test/") or name in ("data/data.yaml","data/README.dataset.txt")):
            continue
        if not (root/name).resolve().is_relative_to(root.resolve()):
            raise ValueError("Invalid filename")
        fetch(f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{name}",root/name)


if __name__=="__main__":
    main()
