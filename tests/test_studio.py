import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import studio
from app.analysis import Ball,save
from app.calibration import manual,project
from app.deployment import active_model,decision,select_size
from app.export import name
from app.goal import estimate,features
from app.inputs import youtube_id
from app.report import report
from app.runtime import busy,lease
from app.tactics import Timeline,control
from app.validate_shots import ideal,observed,score


def points():
    return [dict(u=x/105,v=y/68,x=x,y=y) for x,y in
            [(0,0),(105,0),(105,68),(0,68),(52.5,0),(52.5,68),(11,34),(94,34)]]


def test_geometry_requires_redundancy_and_inlier_spread():
    assert not manual(points()[:4],(680,1050)).valid
    c=manual(points(),(680,1050))
    assert c.valid and c.point([525,340])==[52.5,34]
    assert np.allclose(project(np.linalg.inv(c.H),[[52.5,34]]),[[525,340]])
    bad=points()
    bad[-1]["u"]=.03
    assert not manual(bad,(680,1050)).valid
    c.age=2
    assert c.point([525,340]) is None


def test_no_estimate_on_bad_or_missing_evidence():
    cal=ideal()
    tracker=Ball()
    assert tracker.update(1,[],cal,[],1050) is None
    tracker.update(1.2,observed([80,34]),cal,[],1050)
    tracker.update(1.4,observed([80.5,34]),cal,[],1050)
    out=tracker.update(1.6,observed([85,34]),cal,[],1050)
    assert out['shot']['color']=='green' and out['shot']['probability'] is None
    assert tracker.update(1.8,[],cal,[],1050)['predicted']
    assert tracker.update(2.,[],cal,[],1050) is None
    tracker=Ball()
    cal.score=.5
    for t,p in enumerate(([80,34],[80.5,34],[85,34])):
        assert 'shot' not in tracker.update(t*.2,observed(p),cal,[],1050)


@pytest.mark.parametrize("y,kind",[ (34,"green"),(37.7,"yellow"),(41,"red") ])
def test_trajectory_colors(y,kind):
    ball=Ball()
    for i,x in enumerate([80,80.5,85]):
        obj=ball.update(i*.2,observed([x,y]),ideal(),[],1050)
    assert obj['shot']['color']==kind
    assert obj['shot']['end'][0]>obj["xy"][0]


def test_no_trajectory_from_cross_or_noise():
    ball=Ball()
    for i,point in enumerate(([75,12],[75.2,12],[79,15])):
        obj=ball.update(i*.2,observed(point),ideal(),[],1050)
    assert "shot" not in obj
    for i,point in enumerate(([80,34],[80.5,34],[85,34])):
        box=observed(point)
        box[0]['confidence']=.28
        assert "shot" not in ball.update(2+i*.2,box,ideal(),[],1050)


def test_one_to_one_event_scoring():
    results=score([dict(time=t,color='green') for t in (3.,3.1,8.)],[dict(time=3.,on_target=True,outcome="ON TARGET")])
    assert results["matched"]==1 and results["false_alarms"]==2
    assert results["precision"]==pytest.approx(1/3)


def test_goal_features_symmetric_and_guarded():
    a=features([83,32],105,[103,34],[[88,32]])
    b=features([22,32],0,[2,34],[[17,32]])
    assert np.allclose(a,b)
    assert estimate([83,32],105,[],ideal(),20,[18,0]) is None
    assert estimate([83,32],105,[],ideal(),3,[3,0]) is None


def test_approximate_possession_coverage_and_duels():
    group=[{'world':[30+i*4,30],'safe':True,'class':'player','id':i,'team':1+i%2} for i in range(10)]
    ball=dict(world=[30.3,30],confidence=.75)
    cal=ideal()
    assert control(group,ball,cal)==1
    assert control(group,dict(**ball,predicted=True),cal) is None
    group[1]['world']=[30.6,30]
    assert control(group,ball,cal) is None
    group[1]['world']=[34,30]
    timeline=Timeline()
    for t in range(20):timeline.add(t,1,cal,group,ball,{})
    data={'ball_percent_sampled_frames':60,'team_switches_after_majority_vote':0}
    assert timeline.finish(data)['possession'] is None
    data['ball_percent_sampled_frames']=90
    assert timeline.finish(data)['possession']['team1']==100


def test_unknown_segment_hides_name_and_shirt():
    p=dict(segment=2,id=4,safe=True)
    roster={'players':{'4':dict(segment=1,name='Test',number='7')}}
    options=dict(names=True,numbers=True,ids=True)
    assert name(p,roster,options)=='#4'
    p['segment']=1
    assert name(p,roster,options)=='7  Test  #4'
    p['safe']=False
    assert name(p,roster,options)=='#4'


def test_validation_does_not_promote_tampered_weights(tmp_path):
    path=tmp_path/'candidate.onnx'
    path.write_bytes(b'candidate data')
    receipt=tmp_path/'deployment.json'
    save(receipt,dict(live_accepted=True,epoch=65,size=640,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    assert active_model(path,receipt)
    path.write_bytes(b'wrong')
    assert not active_model(path,receipt)
    item=dict(mean_matches=18,precision=.9,median_ms=170,p95_ms=220,ball_f1=.2,ball_recall=.15)
    generic={**item,"mean_matches":11,"ball_f1":.04}
    other={**item,"median_ms":3000}
    assert decision(item,generic,other)['live_accepted']
    assert not decision(generic,item,other)['live_accepted']
    assert select_size({'512':item,'640':other})==512


def test_worker_lease_released_after_exit(tmp_path):
    with lease(tmp_path) as available:
        assert available and busy(tmp_path)
    assert not busy(tmp_path)


def test_input_validation():
    assert youtube_id("https://youtu.be/abcdefghijk?x=4")=="abcdefghijk"
    assert youtube_id("https://www.youtube.com/live/abcdefghijk")=="abcdefghijk"
    for url in ["https://youtube.com.example/video","https://example.com","file:///home","https://youtube.com/watch?v=hello"]:
        with pytest.raises(ValueError):youtube_id(url)


def test_api_roster_origin_and_artifacts(tmp_path,monkeypatch):
    monkeypatch.setattr(studio,"OUT",tmp_path)
    folder=tmp_path/'clean'
    folder.mkdir()
    save(folder/'summary.json',dict(duration_s=1.2))
    c=TestClient(studio.api)
    assert c.get('/api/health').json()['service']=='Onze Football AI'
    assert c.get('/api/match/not-a-real-job').status_code==404
    assert c.get('/api/match/clean/download/config.json').status_code==404
    assert c.post('/api/geometry',json=dict(points=points(),width=1050,height=680)).json()['valid']
    assert c.post('/api/geometry',json=dict(points=points()[:4],width=1050,height=680)).status_code==422
    target='/api/match/clean/roster'
    payload=dict(players={'7':dict(name='Temp',number='23',segment=2)})
    assert c.put(target,json=payload,headers={'origin':'https://example.com'}).status_code==403
    assert c.put(target,json=payload).status_code==200
    assert c.get('/api/match/clean').json()['roster']['players']['7']['segment']==2
    assert c.get('/api/match/clean/download/names.json').json()=={'7':'Temp'}
    assert c.put(target,json=dict(color1='red; display:none')).status_code==422
    assert c.post('/api/model',files={"file":("bad.zip",b"broken")}).status_code in (200,422)

def test_public_basic_authentication(monkeypatch):
    monkeypatch.setattr(studio,"PUBLIC_USER","onze")
    monkeypatch.setattr(studio,"PUBLIC_PASSWORD","secret")
    import base64
    valid=base64.b64encode(b"onze:secret").decode()
    wrong=base64.b64encode(b"onze:incorrect").decode()
    assert studio.authenticated("Basic "+valid)
    assert not studio.authenticated("Basic "+wrong)
    assert not studio.authenticated("Bearer "+valid)
    assert not studio.authenticated("Basic invalid")

def test_public_login_session_protects_api_video_and_websocket(tmp_path,monkeypatch):
    monkeypatch.setattr(studio,"OUT",tmp_path)
    monkeypatch.setattr(studio,"PUBLIC_HOST","onze.trycloudflare.com")
    monkeypatch.setattr(studio,"PUBLIC_USER","onze")
    monkeypatch.setattr(studio,"PUBLIC_PASSWORD","secret")
    folder=tmp_path/"abcdef123456"
    folder.mkdir()
    (folder/"source.mp4").write_bytes(b"video")
    client=TestClient(studio.api,base_url="https://testserver")
    response=client.get("/",follow_redirects=False)
    assert response.status_code==303 and response.headers["location"]=="/login"
    assert "name=\"password\"" in client.get("/login").text
    bad=client.post("/login",data={"username":"onze","password":"wrong"},
                    headers={"origin":"https://testserver"},follow_redirects=False)
    assert bad.status_code==401 and "Identifiants invalides" in bad.text
    login=client.post("/login",data={"username":"onze","password":"secret"},
                      headers={"origin":"https://testserver"},follow_redirects=False)
    assert login.status_code==303 and "HttpOnly" in login.headers["set-cookie"]
    assert client.get("/api/health").status_code==200
    assert client.get("/api/library").status_code==200
    assert client.get("/api/model").status_code==200
    media=client.get("/api/match/abcdef123456/media")
    assert media.status_code==200 and media.content==b"video"
    cookie=login.cookies.get(studio.SESSION_COOKIE)
    with client.websocket_connect("/live",headers={"origin":"https://testserver",
                                                   "cookie":f"{studio.SESSION_COOKIE}={cookie}"}):
        pass
    client.cookies.clear()
    assert client.get("/api/health").status_code==401

def test_report_escapes_private_roster():
    s=dict(active_s=0,main=0,calibrated=0,players={},players_per_main_frame={"average":None},
           duration_s=4.,number_of_tracks=0,model='test',longest_loss=0.,median_track_length=None,
           ball_percent_sampled_frames=0.,shot_times=[],raw_team_label_changes=0,team_switches_after_majority_vote=0)
    content=report(s,{"home":"<script>alert(0)</script>","away":"Test","players":{}})
    assert "<script>" not in content
    assert "Possession masquée" in content and "Aucun signal" in content

def test_pan_seed_avoids_cross_cut_identity():
    from app.identity import IdentityTracker
    from app.motion import pan_seed
    tracker=IdentityTracker()
    frame=np.zeros((360,640,3),np.uint8)
    def people(dx):
        return [dict(bbox=[x+dx,100+i*10,x+dx+15,140+i*10],shirt=[30,i*12,32],confidence=.88,
                     **{"class":"player"}) for i,x in enumerate([31,125,172,280,351,466])]
    first=people(0)
    tracker.update(frame,first)
    other=people(90)
    np.testing.assert_allclose(pan_seed(list(tracker.states.values()),other,640),[90.,0.])
    tracker.update(frame,other)
    assert [p["track_id"] for p in other]==[p["track_id"] for p in first]
    tracker.cut()
    fresh=people(90)
    tracker.update(frame,fresh)
    assert not {p["track_id"] for p in other}&{p["track_id"] for p in fresh}


def test_field_filter_preserves_raw_ball_and_full_bodies():
    from app.identity import IdentityTracker
    frame=np.full((360,640,3),(46,149,62),np.uint8)
    full=[{"class":"player","bbox":[x,176,x+20,220]} for x in range(5,600,60)]
    partial={"class":"player","bbox":[70,190,80,200]}
    ball={"class":"ball","bbox":[30,100,34,104]}
    assert IdentityTracker().on_field(frame,full+[partial,ball])==full+[ball]
