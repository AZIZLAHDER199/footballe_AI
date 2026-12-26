"""Upload and independently verify the two-minute video on the real studio worker."""
from pathlib import Path
import json
import os
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from fastapi.testclient import TestClient
from app import studio
from app.verify import verify
from app.checkpoint import digest

SRC=ROOT/"sample/broadcast_120s.mp4"
RECORD=Path(os.environ.get("ONZE_BROADCAST_RECORD",ROOT/"outputs/validation/broadcast.json"))


def check():
    assert digest(SRC)=="107790b6b55363ae697ac7648616facabd781a69b3bb7bf8beaf52a61d3d489f"
    with TestClient(studio.api) as client:
        if RECORD.exists():
            data=studio.read(RECORD)
            key=data['key']
            assert digest(studio.video(key))==digest(SRC)
            if studio.status(key)['state'] in ('interrupted','error'):
                client.post('/api/match/'+key+'/resume').raise_for_status()
        else:
            with SRC.open('rb') as f:
                response=client.post('/api/import?mode=tv&fast=false',files={"file":("Match TV - 2 min.mp4",f,"video/mp4")})
            response.raise_for_status()
            key=response.json()["key"]
            if response.json()["state"]=="choice":  # no usable GPU, this run stays local
                client.post('/api/match/'+key+'/start',json={"device":"cpu"}).raise_for_status()
            data=dict(key=key,started=time.time(),source_sha256=digest(SRC),sample="WmpjORoKSjA 60–180 s")
            studio.save(RECORD,data)
        print("Analysis",key,flush=True)
        path="/api/match/"+key
        before=None
        while True:
            r=client.get(path)
            r.raise_for_status()
            job=r.json()
            state=job["state"]
            token=(state,job.get("message"),round(100*job.get("progress",0)))
            if token!=before:
                print(token,flush=True)
                before=token
            if state=="done":break
            if state not in ("running","queued"):raise RuntimeError(job.get("message"))
            time.sleep(15)
        summary=job["summary"]
        assert summary["frames"]==3000 and summary["chunk_count"]==12
        assert summary["main"]+summary["paused"]==600
        assert digest(studio.video(key))==digest(SRC)
        for i in range(12):
            assert client.get(path+"/frames/"+str(i)).json()
        proof=verify(studio.job(key))
        assert proof["passed"],proof
        for name in ["rapport.html","raw.csv","positions.csv","contact_sheet.jpg","tracks.csv","annotated.mp4"]:
            res=client.get(path+"/download/"+name,headers={"Range":"bytes=0-4095"})
            assert res.is_success and len(res.content)>100
            if name=="rapport.html":(studio.job(key)/"rapport.html").write_bytes(res.content)
        data.update(finished=data.get("finished",time.time()),passed=True,proof=proof)
        studio.save(RECORD,data)
        print(json.dumps(proof),flush=True)


if __name__=="__main__":check()
