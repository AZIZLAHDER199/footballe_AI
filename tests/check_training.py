"""CPU smoke test using four public images, without reporting model accuracy."""
import tempfile
from pathlib import Path

import torch
import yaml

from app.train import train


def stop(epoch):
    raise InterruptedError(f"Interrupted after epoch {epoch}")


def main():
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(dir="outputs") as tmp:
        root = Path(tmp).resolve()
        imgs = sorted(Path("datasets/public/data/test/images").resolve().glob("*.jpg"))[:4]
        assert len(imgs) == 4
        for name, images in [("train", imgs[:2]), ("val", imgs[2:])]:
            (root / f"{name}.txt").write_text("\n".join(map(str, images)))
        data = root / "data.yaml"
        data.write_text(yaml.safe_dump(dict(path=str(root), train="train.txt", val="val.txt",
                                             names=["ball","goalkeeper","player","referee"])))
        args = (data, root / "run", 2, "yolo11n.yaml", 96, 2)
        try:
            train(*args, after_save=stop)
        except InterruptedError as exc:
            print(exc)
        else:
            raise AssertionError("Expected an interruption")
        def check_epoch():
            saved = torch.load(root / "run/resume.pt", weights_only=False, map_location="cpu")
            assert saved["optimizer"]
            return saved["epoch"]
        assert check_epoch() == 0
        assert train(*args).is_file()
        assert check_epoch() == 1
        print("PASS resume trained second epoch")


if __name__ == "__main__":
    main()
