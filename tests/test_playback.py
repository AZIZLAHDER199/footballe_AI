"""Shared interpolation, graphics, recording and session privacy checks."""
from __future__ import annotations

import csv
import json
from io import BytesIO
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from app.analysis import save
from app.calibration import Calibration
from app.export import Samples, colors
from app.graphics import histories, pitch_svg, video_svg
from app.journal import LiveJournal, recover, scan
from app.playback import (
    DEFAULT_LAYERS,
    Recording,
    assignment,
    band_label,
    clock,
    interpolate,
    name,
    player_at,
    recent_event,
    review_line,
)
from app.sessions import camera_url

ROSTER={"home":"Atlas","away":"Rif","color1":"#77ccff","color2":"#ffaa88",
        "players":{"4":{"name":"Éva <&>","number":"12","segment":3}}}
BASE={"duration_s":30.,"width":1050,"height":680,"frames":750,"fps":25.,"chunk_count":3,
      "mode":"simulation"}


def frame(t=1., x=400., segment=3, epoch=0, safe=True):
    cal=Calibration(np.diag([.1,.1,1]),.93,"test",12,.3,"")
    person={"id":4,"bbox":[x-10,305,x+10,340],"team":1,"class":"player","world":[x/10,34],
            "safe":safe,"confidence":.92,"segment":segment,"speed":2.4}
    return dict(t=t,epoch=epoch,cal=cal.as_dict(),people=[person],pause=False,shape={},model="test",
                provider="test",inferred=True,ball=None,observations=[],reason="main")


def view(**changes):
    opts={**DEFAULT_LAYERS,**changes}
    return SimpleNamespace(show=opts,filters=dict(player=None,team=None),roster=ROSTER,
                          marks=[],manual_line=[],review=None,review_x=None)


def shot(t=1.):
    return dict(t=t,xy=[814,344],source="YOLO",confidence=.71,world=[81.4,34.4],
                shot=dict(start=[810,344],end=[1020,341],color="green",release_s=t-.12,
                          probability=dict(low=11,high=22,support=200)))


def test_sample_pages_and_seek_into_unmeasured_intervals(tmp_path):
    save(tmp_path/"sample-0.json",[frame(9.8)])
    save(tmp_path/"sample-1.json",[frame(10,410),frame(12.,480)])
    source=Recording(tmp_path,BASE)
    assert source.snapshot(5)[0]["pause"]
    assert source.snapshot(29.9)[0]["pause"]
    assert source.snapshot(10.8)[0]["pause"]
    row,history=source.snapshot(9.9)
    assert [r["t"] for r in history]==[9.8]
    assert row["people"][0]["world"][0]==pytest.approx(40.5)
    assert source.at(9.8)[0]["people"][0]["world"][0]==40.
    assert source.snapshot(12)[0]["t"]==12.


@pytest.mark.parametrize("args",[{"segment":4},{"safe":False},{"epoch":2}])
def test_no_interpolation_across_discontinuity(args):
    a,b=frame(),frame(1.2,550,**args)
    assert interpolate(a,b,1.1)["people"]==a["people"]
    assert not histories([a,b],b,{})


def test_linked_names_and_svg_are_escaped():
    row=frame()
    p=row["people"][0]
    assert player_at([p],400,323)==4
    assert player_at([p],900,300) is None
    art=video_svg(row,view(),1050,680,[],None)
    assert "Éva &lt;&amp;&gt;" in art
    assert ET.fromstring(art).find(".//{*}text").text=="12  Éva <&>  #4"
    assert name(p,ROSTER,{"names":True})=="Éva <&>"
    assert not assignment(dict(p,segment=4),ROSTER)
    assert not assignment(dict(p,safe=False),ROSTER)
    assert "Éva" not in video_svg(frame(safe=False),view(),1050,680,[],None)
    assert "Éva" not in video_svg(row,view(names=False),1050,680,[],None)


def test_shot_band_is_optional_independent_and_expires():
    first=frame()
    first["event"]=shot()
    event=recent_event([first],first,1.15)
    assert event["t"]==1.
    assert recent_event([first],first,2.20) is None
    assert recent_event([first],frame(epoch=1),1.08) is None
    art=video_svg(first,view(arrows=False,probability=True),1050,680,[],event)
    assert 'data-direction' not in art and '11–22 %' in art
    art=video_svg(first,view(arrows=True,probability=False),1050,680,[],event)
    assert 'data-direction="green"' in art and '%' not in ''.join(ET.fromstring(art).itertext())
    art=video_svg(first,view(probability=True),1050,680,[],dict(event,probability=None))
    assert '%' not in ''.join(ET.fromstring(art).itertext())
    assert '%' not in band_label(dict(low=0,high=99,support=0))


def test_compensate_camera_pan_for_arrow_and_review_line():
    a=frame()
    a["event"]=shot()
    b=frame(1.15)
    b["cal"]["H"][0][2]=2.
    arrow=recent_event([a,b],b,1.15)
    np.testing.assert_allclose(arrow["start"],[790,344])
    np.testing.assert_allclose(arrow["end"],[1000,341])
    np.testing.assert_allclose(review_line(b,4,None,[]),[[380,0],[380,680]])
    b["cal"]=Calibration().as_dict()
    manual=[(2,2),(7,59)]
    assert review_line(b,None,None,manual)==manual


def test_export_and_player_share_controls(tmp_path):
    a=frame()
    a["event"]=shot()
    save(tmp_path/"sample-0.json",[a,frame(1.2,403)])
    player=Samples(tmp_path,BASE)
    palette=colors(ROSTER)
    def draw(**options):
        canvas=np.zeros((680,1050,3),np.uint8)
        cfg={"roster":ROSTER,"params":{"options":options}}
        player.paint(canvas,1.10,cfg,palette)
        return canvas
    assert not draw().any()
    probability=draw(probability=True)
    arrows=draw(arrows=True)
    assert probability[:322].any() and not probability[330:].any()
    assert arrows[330:].any() and not arrows[:322].any()
    assert draw(names=True)[250:308,300:500].any()


def test_heatmap_even_when_pins_hidden():
    r=frame()
    v=view(heat=True,map=False)
    pitch=pitch_svg(r,v,1050,680,[r],[])
    assert 'data-heat="' in pitch and ROSTER["color1"] not in pitch
    r["cal"]=Calibration().as_dict()
    assert "sans échelle" in pitch_svg(r,v,1050,680,[r],[])


def test_monotonic_time_and_external_url_policy():
    assert clock(3599.99,precise=True)=="59:59,99"
    assert clock(3601.6)=="1:00:01"
    assert camera_url("http://localhost/fixture.mjpg")=="http://localhost/fixture.mjpg"
    for bad in ("file:///C:/","http://user:key@localhost/","","/a.mjpg","javascript:alert(1)"):
        with pytest.raises(ValueError):
            camera_url(bad)


def test_latest_seek_replaces_only_revisited_positions():
    frames=[frame(t) for t in [0.,.2,.4,.6,1.]]
    frames.extend(frame(t,epoch=1) for t in [.2,.6])
    log=BytesIO(b"".join(json.dumps(v).encode()+b"\n" for v in frames)+b'{"t":')
    offsets=scan(log,25,750)
    assert list(sorted(offsets))==[0,5,15,25]
    assert offsets[5][1]==1 and offsets[25][1]==0


def test_finish_journal_and_use_new_recording(tmp_path):
    journal=LiveJournal(tmp_path,BASE,ROSTER)
    a=frame()
    b=frame(1.2,405)
    b["event"]=shot(1.16)
    b["observations"]=[b["event"]]
    for row in (a,b,frame(11.4,455,epoch=1)):
        journal.append(row)
    summary=journal.finish(dict(elapsed_s=.66,mean_fps=4.55))
    assert summary["shot_times"]==[1.16]
    assert summary["players"][4]["metres"]==.5
    assert summary["players"][4]["valid_s"]==.2
    assert summary["active_s"]==.6 and summary["observations"]=={"YOLO":1}
    assert summary["ball_percent_sampled_frames"]==0.
    assert recover(journal.folder)["shot_times"]==[1.16]
    with (journal.folder/"observations.csv").open(encoding="utf8") as file:
        obs,=list(csv.DictReader(file))
        assert obs["time_s"]=="1.16" and obs["shot_signal"]=="1"
    recorded=Recording(journal.folder,summary)
    assert recorded.snapshot(1.18)[0]["ball"]["source"]=="YOLO"
    assert recorded.snapshot(1.08)[0]["ball"] is None
    assert recorded.snapshot(21)[0]["pause"]


def test_recover_interrupted_journal_avoids_live_writer(tmp_path):
    journal=LiveJournal(tmp_path,BASE,ROSTER)
    try:
        journal.append(frame())
        with pytest.raises(RuntimeError):
            recover(journal.folder)
    finally:
        journal.release()
    with (journal.folder/"live.ndjson").open("ab") as file:
        file.write(b'{"t":12,')
    result=recover(journal.folder)
    assert result["main"]==1
    assert result["performance"]["error"]=="Session interrompue"
    assert (journal.folder/"sample-2.json").is_file()
