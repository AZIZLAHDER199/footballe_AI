"""Install a verified Drive bundle, validate on grouped frames and record deployment evidence."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2

from app.analysis import save
from app.evaluate import evaluate
from app.deployment import decision,select_size,RECEIPT
from app.checkpoint import digest
from app.install_model import install

MODEL=Path("models/football11n.onnx")
BUNDLE="7e7404d978ff6719c78e003f0e68ed2e4fd27f5b3fc9f0a987f1b71c0e1babff"
DATASET="3689e4c7bf4579dba3c48e5a4a2b25a9cc856c3211f54e56b50c29168ca15db4"
RESULT=Path("outputs/evaluation")


def compact(item):
    people=item["metrics"]["players+keepers"]
    ball=item["metrics"]["ball"]
    return dict(median_ms=item["median_ms"],p95_ms=item["p95_ms"],
                mean_matches=people["wide_at_least_20_labels"]["mean_matched"],
                recall=people["recall"],precision=people["precision"],
                ball_recall=ball["recall"],ball_precision=ball["precision"],
                ball_f1=ball["f1"],ball_matched=ball["matched"],ball_labels=ball["labels"])


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('archive',nargs='?',type=Path)
    cli.add_argument('--sha256',default=BUNDLE)
    cli.add_argument('--test-size',type=int)
    cli.add_argument('--deploy',action='store_true',help='Select on validation and compare before promoting live only')
    args=cli.parse_args()
    if args.deploy and (args.test_size or args.sha256!=BUNDLE):
        cli.error('Deployment uses the verified run and chooses a size from validation only')
    if args.deploy and not args.archive and not MODEL.is_file():
        names=list(Path.home().joinpath("Downloads").glob("football11n*.zip"))
        args.archive=next((p for p in names if p.stat().st_size==14121407 and digest(p)==BUNDLE),None)
        if not args.archive:
            cli.error("The signed-off football11n.zip is missing or does not match the recorded SHA-256 in Downloads.")
    cv2.setNumThreads(1)
    if args.archive:
        install(args.archive,expected=args.sha256)
    report=Path("outputs/training/football11n")
    data=json.loads((report/"experiment.json").read_text())
    complete=json.loads((report/"complete.json").read_text())
    hashes=json.loads((report/"sha256.json").read_text())
    if data["dataset"]!=DATASET or complete["epoch"]<1 or any(
        hashlib.sha256(p.read_bytes()).hexdigest()!=hashes[p.name] for p in [MODEL,MODEL.with_suffix('.pt')]):
        raise ValueError("Invalid experiment, completion or model fingerprint")
    if args.deploy and (hashes["bundle"]!=BUNDLE or complete["epoch"]!=65):
        raise ValueError("Only the recorded 65-epoch bundle qualifies")
    summary={"experiment":data,"complete":complete,"hashes":hashes,"val":{}}
    for size in [416,512,640,768,960,1152]:
        res=evaluate(str(MODEL),size,"val",2,.23,.16,RESULT)
        summary["val"][str(size)]=compact(res)
        save(report/"comparison.json",summary)
    if args.deploy:
        args.test_size=select_size(summary["val"])
    if args.test_size:
        for s in sorted({args.test_size,960}):
            row=evaluate(str(MODEL),s,"test",2,.23,.16,RESULT)
            summary.setdefault("test",{})[str(s)]=compact(row)
            save(report/"comparison.json",summary)
        original=RESULT/"best_pt_1280_4_test"/"summary.json"
        if original.is_file():
            ref=json.loads(original.read_text())
            if ref["sha256"]!=digest(Path("models/best.pt")):
                raise ValueError("Original model does not match reference evidence")
        else:
            ref=evaluate('models/best.pt',1280,'test',4,.25,.25,RESULT)
        summary["baseline"]=compact(ref)
        if args.deploy:
            generic=evaluate('models/yolo11n.onnx',640,'test',2,.23,.16,RESULT)
            summary['generic']=compact(generic)
            candidate=summary["test"][str(args.test_size)]
            base=RESULT/f"best_pt_1280_4_test"
            other=RESULT/f"football11n_onnx_{args.test_size}_2_test"
            for index in range(ref["images"]):
                old=json.loads((base/f"{index:03}.json").read_text())
                new=json.loads((other/f"{index:03}.json").read_text())
                if old["source"]!=new["source"] or old["labels"]!=new["labels"]:
                    raise ValueError("Holdout images differ between runs")
            gates=decision(candidate,summary['generic'],summary["baseline"])
            summary["promotion"]=dict(**gates,epoch=complete["epoch"],size=args.test_size,
                                      sha256=hashes[MODEL.name],baseline_retained=True)
            save(RECEIPT,summary["promotion"])
        save(report/"comparison.json",summary)
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
