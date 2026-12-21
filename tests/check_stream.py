"""Acceptance measurements for browser-paced inference and MJPEG loopback."""
from __future__ import annotations

import json
import time

import numpy as np
from playwright.sync_api import expect


def describe(values):
    if not values:
        return {}
    nums=np.array(values,dtype=float)
    return {"count":len(values),"min":round(float(nums.min()),2),"max":round(float(nums.max()),2),
            **{name:round(float(np.percentile(nums,rank)),2) for rank,name in
               ((50,"median"),(95,"p95"),(99,"p99"))}}


def measure(records):
    a,b=records[0],records[-1]
    seconds=b["elapsed"]-a["elapsed"]
    assert seconds>.1
    return dict(source=b["source"],model=b["model"],runtime=b["device"],
                duration_s=round(seconds,3),count=len(records),
                first_pts=a["pts"],last_pts=b["pts"],epochs=sorted({r["epoch"] for r in records}),
                paint_hz=round((len(records)-1)/seconds,3),
                inference_hz=round((b["analysed"]-a["analysed"])/seconds,3),
                input_fps=round((b["received"]-a["received"])/seconds,3),
                paused=sum(r["paused"] for r in records),calibrated=sum(r["calibrated"] for r in records),
                observed_balls=sum(r["measured_ball"] for r in records),
                ball_observations=sum(r["observed"] for r in records),
                tracked_ball=sum(r["ball"] for r in records),
                visible_shot_events=sum(r["shot"] for r in records),
                detected_people=describe([r["people"] for r in records]),
                linked_players=describe([r["linked"] for r in records]),
                frame_roles={name:sum(r[name] for r in records) for name in ("players","keepers","referees")},
                ms_processing=describe([r["inference_ms"] for r in records]),
                ms_capture_to_paint=describe([r["latency_ms"] for r in records]),
                first_minute_ms=describe([r["latency_ms"] for r in records if r["elapsed"]-a["elapsed"]<60]),
                last_minute_ms=describe([r["latency_ms"] for r in records if b["elapsed"]-r["elapsed"]<60]),
                ms_media_lag=describe([1000*(r["current"]-r["pts"]) for r in records]),
                ms_paint_gaps=describe([1000*(v["elapsed"]-u["elapsed"]) for u,v in zip(records,records[1:])]),
                dropped_server=b["dropped"],dropped_browser=b["skipped"],
                max_pending=max(r["waiting"] for r in records))


def monitor(client):
    page,args,out=client.page,client.args,client.out
    from check_browser import read, wait_until, write
    network=bool(args.soak)
    seconds=args.soak or (10 if args.pilot else 600)
    source="network" if network else "simulation"
    if network:
        client.click("nav-sources")
        client.choose("source","Caméra IP")
        if args.tv:
            client.choose("source-mode","Diffusion TV")
        client.get("feed").fill(client.url+"/fixture.mjpg")
        client.click("start-live")
    else:
        client.click("simulate")
    client.get("source-chip").wait_for(timeout=90000)
    started=time.monotonic()
    expect(client.get("source-chip")).to_contain_text("Direct" if network else "Simulation Live")
    wait_until(page,lambda:"ms" in client.get("latency").inner_text(),seconds=60,what="first painted result")
    client.shot("live-first")
    if not network:
        assert abs(client.video.evaluate("v=>v.duration")-seconds)<.03
        assert client.video.evaluate("v=>v.playbackRate===1")
    next_time=30
    last=0.
    samples=[]
    while True:
        elapsed=time.monotonic()-started
        if elapsed>seconds+75:
            raise AssertionError("Live playback did not reach the end of the excerpt")
        if network and elapsed>=seconds+1:
            client.shot("live-last")
            client.click("simulate")
            break
        if not client.get("source-chip").is_visible():
            break
        t=client.current()
        samples.append(dict(wall=round(elapsed,3),t=round(t,3),fps=client.get("fps").inner_text(),
                            latency=client.get("latency").inner_text(),dropped=client.get("dropped").inner_text()))
        if t>=next_time:
            write(out/"playback.json",samples)
            next_time+=30
        if not network:
            if 0<t<last-.04:
                raise AssertionError("Unexpected backwards jump")
            assert client.video.evaluate("v=>v.playbackRate===1")
            if last<seconds/2<=t:
                client.shot("live-middle")
            if last<seconds-1.8<=t:
                client.shot("live-last")
        last=t
        page.wait_for_timeout(250 if seconds<=20 else 650)
    write(out/"playback.json",samples)
    client.get("session-result").wait_for(timeout=100000)
    expect(client.get("simulate")).to_contain_text("Simulation Live")
    with (out/"paint.ndjson").open(encoding="utf8") as file:
        records=[r for line in file if (r:=json.loads(line))["source"]==source]
    assert len(records)>2
    data=measure(records)
    if not network:
        folders=[p.parent for p in (out/"store").glob("*/performance.json")]
        assert len(folders)==1,folders
        key=folders[0].name
        stats=data["session"]=read(folders[0]/"performance.json")
        assert not stats.get("error"),stats
        summary=read(folders[0]/"summary.json")
        data.update(key=key,shot_times=summary["shot_times"],duration=summary["duration_s"],
                    active=summary["active_s"],number_of_tracks=summary["number_of_tracks"],
                    observations=summary["observations"],switches=summary["team_switches_after_majority_vote"])
        assert summary["duration_s"]==seconds
        assert stats["first_pts"]<1 and stats["last_pts"]>seconds-1.25,stats
        assert data["epochs"]==[0],data["epochs"]
        assert stats["elapsed_s"]>=seconds-1
        assert stats["analysed"]>=len(records)*.95
        expect(client.get("library")).to_contain_text("Campus")
        client.shot("live-complete")
        client.click("export")
        for file in ("positions.csv","observations.csv","tracks.csv","performance.json","summary.json","rapport.html"):
            link=page.locator(f"a[download='{file}']")
            link.wait_for()
            response=page.request.get(client.url+link.get_attribute("href"),headers={"Range":"bytes=0-4095"})
            assert response.ok and len(response.body())>40
            if file=="rapport.html":
                (out/"simulation-report.html").write_bytes(response.body())
        client.close()
        if data["shot_times"]:
            client.seek(data["shot_times"][0]+.24)
            client.get("overlay").locator("[data-direction]").first.wait_for()
            client.shot("shot-on-replay")
            client.get("signals").locator("button").first.click()
            wait_until(page,lambda:not client.paused())
            client.click("play")
    write(out/"summary.json",data)
    print("STREAM",json.dumps(data,ensure_ascii=False),flush=True)
    assert data["duration_s"]>=seconds-2, data["duration_s"]
    assert data["inference_hz"]>0 and data["detected_people"]["max"]>0
    if args.tv and seconds>30:
        assert 0<data["paused"]<len(records)
    assert data["max_pending"]<=1
    assert data["ms_capture_to_paint"]["p95"]<5000
    client.ok(f"Real {source} inference over {seconds} s, latency from browser presentation to paint")
