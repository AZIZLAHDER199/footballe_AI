"""Reproduce the jersey-colour experiment on one or more cropped players.

The original exploratory notebook used two RGB clusters in the upper half of
a crop and classified the predominant corner label as background. This module
keeps the procedure usable in a headless environment, with a contact sheet and
CSV results so a reviewer can spot ambiguous crops. It does not change the
production tracker's calibrated Lab classifier.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parents[1]


def jersey(rgb: np.ndarray):
    if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 4:
        raise ValueError("Il faut une image couleur d’au moins 4 × 4 pixels.")
    torso = rgb[:len(rgb)//2]
    pixels = torso.reshape(-1,3)
    if np.all(pixels == pixels[0]):
        raise ValueError("Image uniforme, aucune séparation possible.")
    model = KMeans(n_clusters=2, random_state=0, n_init=1).fit(pixels)
    labels = model.labels_.reshape(torso.shape[:2])
    corners = labels[[0,0,-1,-1],[0,-1,0,-1]]
    counts = np.bincount(corners,minlength=2)
    background = int(counts.argmax())
    foreground = 1-background
    return torso, labels == foreground, model.cluster_centers_[foreground], int(counts.max())


def analyse(path: Path, destination: Path):
    frame = cv2.imread(str(path))
    if frame is None:
        raise ValueError(f"Image illisible · {path}")
    torso, mask, colour, votes = jersey(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
    rgb = np.clip(np.rint(colour),0,255).astype(np.uint8)
    swatch = np.full_like(torso,rgb)
    segmented = np.where(mask[:,:,None],torso,0)
    strip = np.hstack((torso,segmented,swatch))
    if not cv2.imwrite(str(destination),cv2.cvtColor(strip,cv2.COLOR_RGB2BGR)):
        raise OSError(f"Échec de l’écriture de {destination}")
    return [path.name, *rgb.tolist(), "#"+rgb.tobytes().hex(), votes, round(float(mask.mean()),4)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images",nargs="*",type=Path,default=[ROOT/"output_videos/cropped_image.jpg"])
    parser.add_argument("--out",type=Path,default=ROOT/"outputs/colours")
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/"colours.csv").open("w",newline="",encoding="utf8") as target:
        writer = csv.writer(target)
        writer.writerow(["crop","red","green","blue","kit","corner_votes","foreground_fraction"])
        for index,path in enumerate(args.images):
            row = analyse(path,args.out/f"{index+1:03d}-{path.stem}.png")
            writer.writerow(row)
            print(row[0],row[4],"·",row[5],"/ 4 coins de fond",flush=True)


if __name__=="__main__":
    main()
