"""Download only the public YOLO data and attribution, verify image/label pairs."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import requests
from PIL import Image

REPO = "martinjolif/football-player-detection"
REVISION = "e8b8cea002692efd74c945fcdad63e729adc5671"
ROOT = Path("datasets/public")


def download(item):
    revision, name = item
    path = ROOT / name
    path.parent.mkdir(exist_ok=True, parents=True)
    for attempt in range(4):
        try:
            if not path.exists():
                url = f"https://huggingface.co/datasets/{REPO}/resolve/{revision}/{name}"
                r = requests.get(url, timeout=35)
                r.raise_for_status()
                tmp = path.with_suffix(".part")
                tmp.write_bytes(r.content)
                tmp.replace(path)
            if path.suffix == ".jpg":
                with Image.open(path) as image:
                    image.verify()
            elif "labels" in path.parts:
                for line in path.read_text().splitlines():
                    label, *coords = line.split()
                    if int(label) not in range(4) or len(coords) != 4 or not all(
                            0 <= float(c) <= 1 for c in coords):
                        raise ValueError(f"Invalid box in {name}")
            return path
        except (OSError, ValueError) as exc:
            if attempt == 3:
                print(name, type(exc).__name__, flush=True)
                return None
            time.sleep(2 ** attempt)


def main():
    listing = requests.get(f"https://huggingface.co/api/datasets/{REPO}/revision/{REVISION}", timeout=30)
    listing.raise_for_status()
    repo = listing.json()
    names = [x["rfilename"] for x in repo["siblings"] if x["rfilename"].startswith("data/")
             and x["rfilename"].endswith((".jpg", ".txt", ".yaml"))]
    if not names or any(not (ROOT / n).resolve().is_relative_to(ROOT.resolve()) for n in names):
        raise ValueError("Invalid manifest")
    with ThreadPoolExecutor(5) as pool:
        files = set(pool.map(download, ((repo["sha"], n) for n in names)))
    if None in files:
        raise RuntimeError("Incomplete download. Run again to retry.")
    images = [p for p in files if p.suffix == ".jpg"]
    for image in images:
        label = image.parents[1] / "labels" / (image.stem + ".txt")
        if label not in files or not label.stat().st_size:
            raise ValueError(f"Missing label for {image}")
    print(repo["sha"], len(images), "verified pairs")


if __name__ == "__main__":
    main()
