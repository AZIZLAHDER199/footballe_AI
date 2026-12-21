"""Exercise the actual NiceGUI studio through a new, isolated Chromium context."""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
from playwright.sync_api import expect, sync_playwright

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from app.playback import LAYER_LABELS


def arguments():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--soak",type=int,help="Seconds to receive a real HTTP-MJPEG loopback feed")
    parser.add_argument("--tv",action="store_true",help="Use a broadcast fixture for the MJPEG check")
    parser.add_argument("--simulation",action="store_true",help="Run the entire demonstration at 1x")
    parser.add_argument("--pilot",action="store_true",help="Use only the separate 10-second development clip")
    parser.add_argument("--upload",action="store_true",help="Process an isolated short MP4 through the UI")
    parser.add_argument("--export",action="store_true",default=os.environ.get("ONZE_EXPORT")=="1")
    return parser.parse_args()


def wait_until(page,predicate,seconds=15,what="condition"):
    deadline=time.monotonic()+seconds
    while time.monotonic()<deadline:
        if predicate():
            return
        page.wait_for_timeout(90)
    raise AssertionError("Timed out waiting for "+what)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding="utf8")


def verify_clip(file):
    cap=cv2.VideoCapture(str(file))
    try:
        fps=cap.get(cv2.CAP_PROP_FPS)
        n=0
        while cap.grab():
            n+=1
    finally:
        cap.release()
    assert fps>0 and n==round(fps*10),(fps,n)
    return {"fps":fps,"decoded":n,"bytes":file.stat().st_size}


class Browser:
    def __init__(self, page, out, args):
        self.args=args
        self.out=out
        self.page=page
        self.url="http://127.0.0.1:"+os.environ.get("ONZE_PORT","18765")
        self.checks=[]
        self.errors=[]
        self.page.set_default_timeout(14000)
        self.page.on("pageerror",lambda exc:self.errors.append(str(exc)))
        self.page.on("response",self.response)
        self.page.on("console",self.console)
        self.get=page.get_by_test_id
        self.video=self.get("video")
        self.people=page.locator(".tracking [data-player]")

    def response(self,res):
        if res.status>=400:
            print("HTTP",res.status,res.url,flush=True)
            self.errors.append(f"{res.status} {res.url}")

    def console(self,msg):
        if msg.type=="error":
            print("Console",msg.text[:280],flush=True)
            self.errors.append(msg.text[:280])

    def shot(self,name):
        self.page.screenshot(path=str(self.out/(name+".png")),full_page=True)

    def ok(self,message):
        self.checks.append(message)
        print("PASS",message,flush=True)
        write(self.out/"checks.json",{"checks":self.checks,"errors":self.errors})

    def click(self,key):
        self.get(key).click()

    def choose(self,key,option):
        self.click(key)
        menu=self.page.locator(".q-menu").last
        item=menu.locator(".q-item").filter(has_text=option)
        item.first.click()
        menu.wait_for(state="hidden")

    def close(self):
        self.click("close")
        self.get("panel-title").wait_for(state="hidden")

    def current(self):
        return self.video.evaluate("v=>v.currentTime")

    def paused(self):
        return self.video.evaluate("v=>v.paused")

    def seek(self,t):
        self.video.evaluate("(v,t)=>{v.currentTime=t}",t)
        wait_until(self.page,lambda:abs(self.current()-t)<.12 and self.video.evaluate("v=>!v.seeking"),what="seek")
        self.page.wait_for_timeout(300)

    def ready(self):
        self.page.goto(self.url,wait_until="domcontentloaded")
        self.people.first.wait_for(state="attached",timeout=50000)
        expect(self.get("library")).to_contain_text("Plan large")
        self.get("pitch").locator("svg").wait_for()
        assert self.video.evaluate("v=>v.readyState>=2")
        assert self.people.count()>=10
        self.shot("wide")
        self.ok("Local player, initial tracks and pitch")

    def navigation(self):
        self.click("play")
        wait_until(self.page,lambda:self.current()>.65,what="play")
        self.click("play")
        wait_until(self.page,self.paused,what="pause")
        self.choose("speed","1,5×")
        wait_until(self.page,lambda:self.video.evaluate("v=>v.playbackRate===1.5"))
        t=self.current()
        self.click("next")
        wait_until(self.page,lambda:self.current()>t+4.65,what="forward 5 s")
        self.click("back")
        wait_until(self.page,lambda:abs(self.current()-t)<.44,what="back 5 s")
        self.choose("speed","1×")
        self.get("seek").click(position={"x":int(self.get("seek").bounding_box()["width"]*.4),"y":10})
        wait_until(self.page,lambda:11.5<self.current()<12.5,what="timeline slider")
        self.seek(4.2)
        self.page.locator(".tracking [data-safe='1']").first.wait_for(state="attached")
        self.ok("Playback, pause, speed and timeline navigation")

    def switches(self,live=False):
        expect(self.get("layers").locator("button")).to_have_count(11)
        before=self.current()
        for key,(title,_) in LAYER_LABELS.items():
            btn=self.get("layer-"+key)
            expect(btn).to_have_text(re.compile(re.escape(title)))
            prior=btn.get_attribute("aria-pressed")
            assert prior in ("true","false")
            btn.click()
            expect(btn).to_have_attribute("aria-pressed","false" if prior=="true" else "true")
            if not live:
                overlay=self.get("overlay")
                if key=="boxes":
                    overlay.locator("[data-player] rect").first.wait_for()
                elif key=="ids":
                    expect(overlay.locator("[data-player] text")).to_have_count(0)
                elif key=="colors":
                    expect(overlay.locator("ellipse")).to_have_count(0)
                elif key=="map":
                    expect(self.get("pitch")).to_be_hidden()
                elif key=="heat":
                    self.get("pitch").locator("[data-heat]").first.wait_for()
                elif key=="trails":
                    overlay.locator("polyline").first.wait_for()
            btn.click()
            expect(btn).to_have_attribute("aria-pressed",prior)
        if live:
            assert self.current()>before
            expect(self.get("source-chip")).to_be_visible()
        else:
            assert abs(self.current()-before)<.01
        self.ok("Eleven independent layers during "+("real inference" if live else "paused playback"))

    def study(self):
        if not self.get("shots").is_visible():
            raise RuntimeError("Missing independent shot evidence")
        self.click("shots")
        evidence=self.get("evidence")
        expect(evidence).to_contain_text("%")
        expect(self.get("shot-score")).to_contain_text("13 tirs retrouvés sur 24")
        self.shot("shots")
        self.click("show-chance")
        expect(evidence).not_to_contain_text("%")
        pitch=self.get("shot-pitch")
        expect(pitch.locator("[data-direction]")).to_have_count(1)
        self.click("show-arrow")
        expect(pitch.locator("[data-direction]")).to_have_count(0)
        self.click("show-chance")
        expect(pitch).to_contain_text("%")
        self.click("shot-replay")
        wait_until(self.page,lambda:int(self.get("shot-seek").get_attribute("aria-valuenow"))<15)
        self.click("shot-freeze")
        expect(self.get("shot-seek")).to_have_attribute("aria-valuenow","15")
        self.click("show-arrow")
        self.choose("event-choice","Fausse alerte")
        expect(self.get("shot-verdict")).to_contain_text("Fausse alerte")
        self.choose("event-choice","Tir manqué")
        expect(self.get("evidence")).not_to_contain_text("%")
        expect(pitch.locator("[data-direction]")).to_have_count(0)
        self.close()
        self.ok("Labelled reference shots, misses, false alarms, independent arrows and gated bands")

    def assignment(self):
        self.seek(4.2)
        p=self.page.locator(".tracking [data-role=player][data-safe='1']").first
        number=p.get_attribute("data-player")
        self.click("tab-team")
        self.choose("track",re.compile(r"^#"+number+r" ·"))
        expect(self.get("link-state")).to_contain_text("segment")
        self.get("name").fill("Essai technique")
        self.get("number").fill("11")
        self.get("home").fill("Collectif 1")
        self.get("away").fill("Collectif 2")
        self.get("kit1").fill("#86bbff")
        self.click("assign")
        overlay=self.get("overlay")
        expect(overlay).to_contain_text("Essai technique")
        elem=overlay.locator(f"[data-player='{number}']")
        assert elem.locator("ellipse").get_attribute("stroke") in ("#86bbff","#ffa66a")
        overlay.locator("ellipse[stroke='#86bbff']").first.wait_for()
        expect(elem).to_contain_text("11")
        self.shot("roster")
        self.click("layer-names")
        expect(overlay).not_to_contain_text("Essai technique")
        expect(elem).to_contain_text("11")
        self.click("layer-numbers")
        expect(elem).to_have_text("#"+number)
        self.click("layer-names")
        self.click("layer-numbers")
        roster=self.page.request.get(self.url+"/api/match/clean").json()["roster"]
        assert roster["players"][number]["number"]=="11" and roster["color1"]=="#86bbff"
        self.seek(0)
        expect(overlay).not_to_contain_text("Essai technique")
        self.seek(4.2)
        expect(overlay).to_contain_text("Essai technique")
        self.click("nav-squad")
        self.choose("scope","Nommées")
        expect(self.page.locator("tbody")).to_contain_text("Essai technique")
        self.close()
        self.click("tab-tactics")
        self.choose("filter-player",re.compile(r"^#"+number+r" ·"))
        expect(self.people).to_have_count(1)
        self.choose("filter-player","Tous les joueurs")
        self.choose("filter-team","Collectif 1")
        wait_until(self.page,lambda:2<self.people.count()<17)
        self.choose("filter-team","Deux équipes")
        self.ok("Roster and shirts, segment privacy, team colours, persistence and filters")

    def panels(self):
        self.click("layer-heat")
        self.click("layer-trails")
        self.shot("tactics")
        self.click("nav-tactics")
        self.get("tactical-pitch").locator("[data-heat]").first.wait_for()
        self.choose("map-mode","Positions instantanées")
        self.choose("map-team","Collectif 2")
        expect(self.get("tactical-pitch").locator("[data-heat]")).to_have_count(0)
        self.shot("heat")
        self.close()
        self.click("nav-model")
        expect(self.get("model-status")).to_contain_text("Football11n validé")
        self.shot("model")
        self.close()
        self.click("details")
        expect(self.get("panel-title")).to_have_text("Statistiques détaillées")
        self.close()
        self.click("calibrate")
        pitch=self.get("landmarks")
        pitch.wait_for()
        dims=pitch.bounding_box()
        pitch.click(position={"x":dims["width"]/2,"y":dims["height"]*20/448})
        expect(self.get("geometry-hint")).to_contain_text("vidéo")
        self.video.click(position={"x":90,"y":95})
        expect(self.get("geometry-hint")).to_contain_text("1 point")
        self.click("undo-point")
        expect(self.get("geometry-hint")).to_contain_text("0 point")
        self.click("cancel-geometry")
        self.ok("Tactical dashboard, model receipt, statistics and manual calibration interaction")

    def exports(self):
        self.click("export")
        for file in ["rapport.html","tracks.csv","positions.csv","raw.csv","stats.json","contact_sheet.jpg",
                     "summary.json","annotated.mp4","roster.json","names.json"]:
            link=self.page.locator(f"a[download='{file}']")
            link.wait_for()
            href=link.get_attribute("href")
            res=self.page.request.get(self.url+href,headers={"Range":"bytes=0-4095"})
            assert res.ok and res.body(),(file,res.status)
            if file=="names.json":
                assert "Essai technique" in res.json().values()
            elif file=="roster.json":
                assert res.json()["home"]=="Collectif 1"
            elif file.endswith(".csv"):
                header=next(csv.reader([res.body().splitlines()[0].decode("utf8")]))
                assert len(header)>=6,header
            elif file.endswith(".mp4"):
                assert b"ftyp" in res.body()[:30]
            elif file.endswith(".jpg"):
                assert res.body().startswith(bytes.fromhex("ffd8"))
            elif file.endswith(".json"):
                assert res.body().lstrip().startswith(b"{")
            if file=="rapport.html":
                assert "Essai technique" in res.text()
                (self.out/file).write_bytes(res.body())
        if self.args.export:
            self.click("clip")
            link=self.get("download-film-mp4")
            link.wait_for(timeout=200000)
            with self.page.expect_download() as promise:
                link.click()
            path=self.out/"verified-clip.mp4"
            promise.value.save_as(path)
            write(self.out/"export.json",verify_clip(path))
            self.ok("Custom ten-second H.264 export downloaded and decoded")
        self.close()
        self.ok("Report, source video, JPEG, roster, CSV and JSON exports")

    def broadcast(self):
        self.choose("library","Résumé TV")
        expect(self.get("pause-label")).to_contain_text("Plan exclu")
        self.shot("broadcast")
        self.seek(12)
        self.people.first.wait_for(state="attached")
        self.click("review")
        wait_until(self.page,lambda:self.video.evaluate("v=>v.playbackRate===.5&&!v.paused"))
        self.click("ruler")
        wait_until(self.page,self.paused)
        self.video.click(position={"x":350,"y":210})
        self.click("review")
        wait_until(self.page,lambda:self.video.evaluate("v=>v.playbackRate===1&&v.paused"))
        self.choose("library","Plan large")
        self.people.first.wait_for(state="attached")
        self.ok("Broadcast pauses, slow motion, review line and return to the library")

    def responsive(self):
        for w,h in [(390,844),(1024,768),(1366,768)]:
            self.page.set_viewport_size({"width":w,"height":h})
            self.page.wait_for_timeout(350)
            self.shot("mobile" if w==390 else "studio-"+str(w))
            assert self.page.evaluate("document.body.scrollWidth<=innerWidth"),w
            box=self.get("simulate").bounding_box()
            assert box["x"]>=0 and box["x"]+box["width"]<=w+.5 and box["width"]>112,(w,box)
        self.ok("Responsive phone, tablet and laptop layouts")

    def file_live(self):
        self.click("nav-sources")
        self.choose("source","Vidéo actuelle")
        self.click("start-live")
        self.get("source-chip").wait_for(timeout=90000)
        wait_until(self.page,lambda:"ms" in self.get("latency").inner_text() and self.people.count()>5,
                   seconds=65,what="genuine video inference")
        self.shot("file-inference")
        self.switches(live=True)
        self.click("play")
        wait_until(self.page,self.paused)
        self.seek(8.)
        self.people.first.wait_for(state="attached")
        self.click("play")
        wait_until(self.page,lambda:self.current()>8.3)
        self.click("simulate")
        expect(self.get("simulate")).to_contain_text("Simulation Live",timeout=35000)
        self.people.first.wait_for(state="attached")
        self.ok("Real inference, toggles, seek and return to the offline player")

    def upload(self):
        clip=self.out/"controle.mp4"
        subprocess.run(["ffmpeg","-nostdin","-v","error","-y","-i",str(ROOT/"sample/sample_30s.mp4"),
                        "-map","0:v:0","-t","3","-c","copy",str(clip)],check=True)
        self.click("import")
        self.choose("import-mode","Caméra fixe")
        self.get("upload").locator('input[type=file]').first.set_input_files(str(clip))
        job=self.get("jobs").locator(".job").filter(has_text="controle.mp4")
        job.wait_for(timeout=20000)
        job.get_by_text("Ouvrir").wait_for(timeout=230000)
        job.get_by_text("Ouvrir").click()
        expect(self.get("library")).to_contain_text("controle.mp4")
        self.people.first.wait_for(state="attached",timeout=20000)
        self.shot("upload")
        self.choose("library","Plan large")
        self.ok("Local MP4 upload through the full worker, saved library and replay")

    def run(self):
        self.ready()
        if self.args.soak or self.args.simulation:
            from check_stream import monitor
            monitor(self)
        else:
            self.navigation()
            self.switches()
            self.study()
            self.assignment()
            self.panels()
            self.exports()
            self.broadcast()
            self.responsive()
            self.file_live()
            if self.args.upload:
                self.upload()
            if self.args.pilot:
                from check_stream import monitor
                monitor(self)
        assert not self.errors,self.errors
        self.ok("No unhandled browser errors or HTTP failures")
        write(self.out/"passed.json",dict(date=datetime.now(timezone.utc).isoformat(),checks=self.checks,errors=self.errors))


def main():
    args=arguments()
    out=Path(os.environ["ONZE_EVIDENCE"])
    with sync_playwright() as playwright:
        binary=os.environ.get("CHROME",r"C:\Program Files\Google\Chrome\Application\chrome.exe")
        browser=playwright.chromium.launch(executable_path=binary if Path(binary).is_file() else None,
                    headless=True,args=["--disable-background-networking","--autoplay-policy=no-user-gesture-required",
                    "--disable-background-timer-throttling","--disable-renderer-backgrounding",
                    "--disable-backgrounding-occluded-windows"])
        page=browser.new_page(viewport={"width":1440,"height":980},locale="fr-FR",accept_downloads=True)
        client=Browser(page,out,args)
        try:
            client.run()
        except BaseException as exc:
            write(out/"failure.json",dict(reason=str(exc),errors=client.errors,checks=client.checks))
            if not page.is_closed():
                client.shot("failure")
                print("Page:",page.locator("body").inner_text()[-700:],flush=True)
            raise
        finally:
            browser.close()


if __name__=="__main__":
    main()
