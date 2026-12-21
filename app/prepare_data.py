"""Create non-overlapping YOLO splits grouped by source video prefix."""
from collections import Counter
from pathlib import Path

import yaml


def prepare(root="datasets/public/data", destination="datasets/grouped",
            test="08fd33", validation=("40cd38", "42ba34")):
    images = sorted(Path(root).resolve().glob("*/images/*.jpg"))
    groups = {p.name.split("_")[0] for p in images}
    if test in validation or not {test, *validation} <= groups:
        raise ValueError("Select distinct, existing test and validation groups")
    output = Path(destination).resolve()
    output.mkdir(exist_ok=True, parents=True)
    splits = {"train": [], "val": [], "test": []}
    counts = Counter()
    for image in images:
        label = image.parents[1] / "labels" / (image.stem + ".txt")
        if not label.is_file():
            raise ValueError(f"Missing label {label}")
        group = image.name.split("_")[0]
        split = "test" if group == test else "val" if group in validation else "train"
        splits[split].append(str(image))
        counts[split] += 1
    if len(counts) != 3:
        raise ValueError("Need three populated splits")
    config = dict(path=str(output), names=["ball","goalkeeper","player","referee"])
    for split, files in splits.items():
        path = output / (split + ".txt")
        path.write_text("\n".join(files) + "\n", encoding="utf8")
        config[split] = str(path)
    data = output / "data.yaml"
    data.write_text(yaml.safe_dump(config), encoding="utf8")
    print("Provisional source groups. Verify match IDs before reporting scores.", counts)
    return data


if __name__ == "__main__":
    print(prepare())
