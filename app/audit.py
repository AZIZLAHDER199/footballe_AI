"""Validate grouped YOLO frames and generate stable data fingerprints."""
import collections
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def audit(directory="datasets/grouped", save="outputs/validation/data.json"):
    ids, names, images, patches = {}, {}, {}, []
    errors = []
    result = {"splits": {}, "errors": errors}
    manifest = hashlib.sha256()
    for split in ("train", "val", "test"):
        paths = [Path(x) for x in (Path(directory) / (split+".txt")).read_text(encoding="utf8").splitlines()]
        counts = collections.Counter()
        groups = set()
        for p in paths:
            group = p.name.split("_")[0]
            groups.add(group)
            key = p.name.split(".rf.")[0]
            imhash = hashlib.sha256(p.read_bytes()).hexdigest()
            for table, name in ((ids, group), (names, key), (images, imhash)):
                if table.setdefault(name, split) != split:
                    errors.append(f"Leak {split}: {name}")
            im = cv2.imread(str(p))
            if im is None:
                errors.append(f"Decode {p.name}")
                continue
            patch = cv2.resize(im, (32,18), interpolation=cv2.INTER_AREA)
            patches.append((split, p.name, patch))
            labels = p.parents[1] / "labels" / (p.stem + ".txt")
            manifest.update((split + p.name + imhash).encode()+labels.read_bytes())
            records = set()
            for row in labels.read_text().splitlines():
                cls, *rect = row.split()
                x,y,w,h = map(float, rect)
                if (cls not in ("0","1","2","3") or w <= 0 or h <= 0 or
                    not (-.001 <= x-w/2 < x+w/2 <= 1.001 and -.001 <= y-h/2 < y+h/2 <= 1.001)):
                    errors.append(f"{p.name}: invalid {row}")
                if tuple(row.split()) in records:
                    errors.append(f"{p.name}: duplicate box")
                records.add(tuple(row.split()))
                counts[cls] += 1
        result["splits"][split] = dict(images=len(paths), classes=dict(counts), sources=sorted(groups))
    result["sha256"] = manifest.hexdigest()
    result["unique_images"] = len(images)
    nearest = (float('inf'), "", "")
    for i,(a,k,x) in enumerate(patches):
        for b,l,y in patches[:i]:
            if a != b:
                nearest = min(nearest,(round(float(cv2.norm(x,y,cv2.NORM_L1)/x.size),3),k,l))
    result["closest_cross_split_thumbnail_mae"] = nearest
    Path(save).parent.mkdir(parents=True,exist_ok=True)
    Path(save).write_text(json.dumps(result,indent=2))
    return result


if __name__ == "__main__":
    print(json.dumps(audit(),indent=2))
