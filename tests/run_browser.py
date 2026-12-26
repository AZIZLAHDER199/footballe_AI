"""Run the local app with a temporary, isolated roster for browser acceptance testing."""
import asyncio
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import uvicorn
from fastapi.responses import StreamingResponse

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from app import studio


def mjpeg(tv=False):
    # No video buffering. Replay the original input through a real paced HTTP socket.
    cap=cv2.VideoCapture(str(studio.video('tv' if tv else 'clean')))
    fps=cap.get(cv2.CAP_PROP_FPS)
    if fps<=0: raise ValueError("Sample missing")
    try:
        k=n=0
        started=time.perf_counter()
        while True:
            target=round(n*fps/12)
            while k<target:
                if not cap.grab():
                    cap.set(cv2.CAP_PROP_POS_FRAMES,0)
                    continue
                k+=1
            ok,image=cap.read()
            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES,0)
                continue
            k+=1
            time.sleep(max(0.,started+n/12-time.perf_counter()))
            stamp=time.time()*1000
            frame=cv2.resize(image,(960,540))
            jpeg=cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,87])[1].tobytes()
            hdr=f"--onze\r\nContent-Type: image/jpeg\r\nX-Onze-Time: {stamp}\r\nContent-Length: {len(jpeg)}\r\n\r\n".encode()
            yield hdr+jpeg+b"\r\n"
            n=max(n+1,int(12*(time.perf_counter()-started)))
    finally:
        cap.release()


class PaintLog:
    """Timestamp results acknowledged by Chrome, excluding projected redraws."""
    def __init__(self, root):
        self.root = root
        self.first = self.last = None
        self.counter = self.inferred = 0
        self.file = (root/"paint.ndjson").open("w",encoding="utf8",buffering=1)

    def __call__(self, view, row, delay):
        session = view.session
        elapsed = time.monotonic()
        if self.first is None:
            self.first = self.last = elapsed
        self.counter += 1
        self.inferred += int(row["inferred"])
        people = row["people"]
        stats = session.stats.counters()
        ball = row.get("ball")
        observation = dict(elapsed=round(elapsed-self.first,4), pts=row["t"], current=view.t,
            stamp=row["stamp"], latency_ms=round(delay,2), inference_ms=row["inference_ms"],
            model=row["model"], device=row.get("provider"), serial=row["serial"],
            source=view.source, epoch=row["epoch"], paused=row["pause"], inferred=row["inferred"],
            calibrated=row["cal"]["valid"], people=len(people),
            players=sum(p["class"]=="player" for p in people),
            referees=sum(p["class"]=="referee" for p in people),
            keepers=sum(p["class"]=="goalkeeper" for p in people),
            linked=sum(bool(p.get("safe")) for p in people),
            measured_ball=bool(ball and not ball.get("predicted")),
            ball=bool(ball), observed=len(row.get("observations",[])), shot=bool(row.get("event")),
            dropped=stats["dropped"],presented=view.presented,skipped=view.skipped,
            waiting=session.pending.qsize(), received=stats["received"], analysed=stats["analysed"])
        self.file.write(json.dumps(observation,ensure_ascii=False)+"\n")
        if elapsed-self.last>=30 or self.counter==1:
            self.last = elapsed
            data = {"painted":self.counter, "source":view.source, "pts":row["t"],
                    "shots":len(session.shots), **stats}
            (self.root/"progress.json").write_text(json.dumps(data,indent=2),encoding="utf8")
            print("LIVE",data,flush=True)


async def serve(args):
    cv2.setNumThreads(1)
    base = ROOT/"outputs/hackathon"
    name = datetime.now().strftime("browser-%Y%m%d-%H%M%S")
    root = Path(os.environ.get("ONZE_EVIDENCE",base/name)).resolve()
    if not root.is_relative_to((ROOT/"outputs").resolve()):
        raise ValueError("Use an isolated folder under outputs for browser evidence")
    if root.exists() and any(root.iterdir()):
        root = root/name
    root.mkdir(exist_ok=True,parents=True)
    print("EVIDENCE",root,flush=True)
    os.environ["ONZE_EVIDENCE"] = str(root)
    if args.pilot:
        studio.DEMO_MEDIA = base/"pilot.mp4"
    if args.soak:
        from fastapi.routing import APIRoute
        def fixture():
            return StreamingResponse(mjpeg(args.tv),media_type="multipart/x-mixed-replace; boundary=onze")
        studio.api.router.routes.insert(0,APIRoute("/fixture.mjpg",endpoint=fixture,methods=["GET"]))
    src = studio.OUT
    dest = root/"store"
    dest.mkdir()
    for key in studio.DEMOS:
        if not (src/key).is_dir():
            continue
        (dest/key).mkdir()
        for path in (src/key).iterdir():
            if path.suffix in (".csv",".json") and path.name not in ("roster.json","names.json"):
                shutil.copy(path,dest/key/path.name)
    studio.OUT = dest
    log = studio.on_paint = PaintLog(root)
    port = int(os.environ.get("ONZE_TEST_PORT",18765))
    os.environ["ONZE_PORT"] = str(port)
    server = uvicorn.Server(uvicorn.Config(studio.api,host="127.0.0.1",port=port,
                                          log_level="warning",ws_max_size=2600000))
    task = asyncio.create_task(server.serve())
    try:
        while not server.started:
            if task.done():
                await task
                raise RuntimeError("Le serveur de test ne démarre pas")
            await asyncio.sleep(.1)
        command=[sys.executable,"-u",str(ROOT/"tests/check_browser.py"),*sys.argv[1:]]
        result=await asyncio.to_thread(subprocess.run,command,cwd=ROOT)
        return result.returncode
    finally:
        server.should_exit=True
        await task
        log.file.close()


if __name__=="__main__":
    from check_browser import arguments
    if sys.platform=="win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    sys.exit(asyncio.run(serve(arguments())))
