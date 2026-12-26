"""Re-render selected overlays from cached samples, with resumable H.264 segments."""
from collections import deque
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont

from app.analysis import save
from app.checkpoint import digest
from app.report import kit
from app.playback import Recording, selected, name, recent_event, band_label

VERSION=2


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def plan(folder,roster,params):
    config=dict(version=VERSION,roster=roster,params=params,source=digest(folder/"summary.json"))
    token=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()[:20]
    return token,config


@lru_cache(maxsize=1024)
def badge(text,color,size):
    for font in ("segoeuib.ttf","DejaVuSans-Bold.ttf","arial.ttf"):
        try:
            face=ImageFont.truetype(font,size)
            break
        except OSError:pass
    else:face=ImageFont.load_default(size=size)
    l,t,r,b=face.getbbox(text)
    im=Image.new("RGBA",(r-l+10,b-t+8),(0,0,0,0))
    draw=ImageDraw.Draw(im)
    draw.rounded_rectangle((0,0,im.width-1,im.height-1),radius=4,fill=(*color[::-1],255))
    ink=(15,23,28) if sum(color)>320 else (250,250,250)
    draw.text((5-l,4-t),text,font=face,fill=ink)
    data=np.asarray(im)
    return data[:,:,2::-1],data[:,:,3]>0


def tag(frame,text,xy,color,size):
    data,mask=badge(text,tuple(color),size)
    h,w=mask.shape
    if w>frame.shape[1] or h>frame.shape[0]:return
    x=max(0,min(frame.shape[1]-w,int(xy[0])-w//2))
    y=max(0,min(frame.shape[0]-h,int(xy[1])-h))
    region=frame[y:y+h,x:x+w]
    region[mask]=data[mask]


def colors(roster):
    return {**{n:tuple(bytes.fromhex(kit(roster,n)[1:])[::-1]) for n in [1,2]},
            0:(247,243,235),-1:(66,223,250)}


def mapping(r,w,h):
    if r["cal"]["valid"]:
        return lambda p: (int(10+p[0]*w/105),int(10+p[1]*h/68)) if p else None


def minimap(im,frame,pts,trail,show,pal):
    h,w=im.shape[:2]
    mw=max(126,round(w*.235));mh=round(mw*68/105)
    if h<mh+32 or w<mw+32:return
    x=12;y=h-mh-30
    target=im[y:y+mh+20,x:x+mw+20]
    view=np.zeros_like(target)
    project=mapping(frame,mw,mh)
    view[:]=(49,64,60) if not project else (49,70,21)
    edge=(174,211,192)
    if project:
        cv2.rectangle(view,(10,10),(mw+10,mh+10),edge,1)
        cv2.line(view,(mw//2+10,10),(mw//2+10,mh+10),edge,1)
        cv2.circle(view,(mw//2+10,mh//2+10),int(.087*mw),edge,1)
        for left in (True,False):
            a=10 if left else mw+10
            b=int(.157*mw) * (1 if left else -1)
            cv2.rectangle(view,(a,int(mh*.203)+10),(a+b,int(mh*.797)+10),edge,1)
        if show.get("heat"):
            layer=np.zeros(view.shape[:2],np.float32)
            for t,positions in trail:
                for _,pos,_ in positions:
                    if pos:
                        a,b=project(pos)
                        layer[b,a]+=1
            layer=cv2.GaussianBlur(layer,(0,0),5)
            if layer.max()>0:
                alpha=(layer/layer.max()*.75)[:,:,None]
                view[:]=view*(1-alpha)+np.asarray([45,140,250])*alpha
        if show.get("trails"):
            prev={}
            for t,positions in trail:
                if frame['t']-t>3:continue
                for p,pos,col in positions:
                    if not pos:continue
                    key=(p['id'],p.get('segment'))
                    if p["safe"] and key in prev:cv2.line(view,prev[key],project(pos),col,1,cv2.LINE_AA)
                    prev[key]=project(pos)
    for p,box,col in pts:
        if project:xy=project(p.get('world'))
        else:xy=(int(10+mw*(box[0]+box[2])/2/w),int(10+mh*box[3]/h))
        if xy:
            cv2.circle(view,xy,5,(16,24,24),-1,cv2.LINE_AA)
            cv2.circle(view,xy,4,col,-1,cv2.LINE_AA)
    if project and show.get("ball") and frame["ball"] and frame["ball"].get("world"):
        cv2.circle(view,project(frame['ball']['world']),3,(76,245,245),-1,cv2.LINE_AA)
    cv2.addWeighted(view,.9,target,.1,0,target)
    if not project:tag(im,"Image · sans échelle",(x+mw//2+10,y+18),(35,41,38),11)


class Samples(Recording):
    def __init__(self,src,summary):
        super().__init__(src,summary)
        self.trail=deque()
        self.last=None

    def paint(self,im,t,config,pal):
        r,history=self.snapshot(t)
        params=config["params"]
        show=params["options"]
        roster=config["roster"]
        h,w=im.shape[:2]
        if r["pause"]:
            self.trail.clear()
            tag(im,"Plan exclu · analyse en pause",(w//2,h-20),(63,73,87),16)
            return
        ratio=np.array([w/self.summary['width'],h/self.summary['height']])
        pts=[]
        for p in r['people']:
            if not selected(p,params):continue
            box=np.asarray(p["bbox"])
            x,y,a,b=map(int,(box.reshape(2,2)*ratio).ravel())
            col=pal.get(-1 if p['class']=='referee' else p['team'],pal[0]) if show.get('colors') else pal[0]
            pts.append((p,(x,y,a,b),col))
            cx=(x+a)//2
            if show.get("boxes"):cv2.rectangle(im,(x,y),(a,b),col,2)
            if show.get("colors"):cv2.ellipse(im,(cx,b),(max(5,int((a-x)*.64)),4),0,0,360,col,2,cv2.LINE_AA)
            label=name(p,roster,show)
            if label:tag(im,label,(cx,y-3),col,max(11,round(w/85)))
        if self.last!=r['t']:
            self.last=r['t']
            if r['cal']['valid']:
                self.trail.append((r['t'],[(p,p.get('world'),c) for p,box,c in pts]))
            else:self.trail.clear()
            while self.trail and r["t"]-self.trail[0][0]>10:self.trail.popleft()
        if show.get('map') or show.get('heat') or show.get('trails'):
            minimap(im,r,pts if show.get('map') else [],self.trail,show,pal)
        ball=r['ball']
        if ball:
            xy=tuple(map(int,np.array(ball['xy'])*ratio))
            if show.get('ball'):
                cv2.circle(im,xy,12,(20,31,12),4,cv2.LINE_AA)
                cv2.circle(im,xy,12,(60,246,225),2,cv2.LINE_AA)
                if ball.get('predicted'):tag(im,"?",(xy[0],xy[1]-15),(60,246,225),10)
        shot=recent_event(history,r,t)
        if shot:
            xy=tuple(map(int,np.array(shot["start"])*ratio))
            col={"green":(146,250,87),"yellow":(58,225,255),"red":(74,86,255)}[shot["color"]]
            if show.get("arrows"):
                end=tuple(map(int,np.array(shot["end"])*ratio))
                tip=min(.37,15/max(1.,float(np.linalg.norm(np.subtract(end,xy)))))
                cv2.arrowedLine(im,xy,end,(16,24,24),7,cv2.LINE_AA,tipLength=tip)
                cv2.arrowedLine(im,xy,end,col,4,cv2.LINE_AA,tipLength=tip)
            if show.get("probability") and shot.get("probability"):
                tag(im,"But · "+band_label(shot["probability"]),(xy[0],xy[1]-20),col,14)


def render(media,folder,out,config,notify):
    if digest(folder/"summary.json")!=config["source"]:
        raise ValueError("Les repères ont changé, relancez l’export.")
    summary=read(folder/"summary.json")
    params=config["params"]
    fps=summary["fps"]
    first=max(0,int(params.get("start",0)*fps))
    end=min(summary["frames"],round((params.get("end") or summary['duration_s'])*fps))
    if first>=end:raise ValueError("Extrait vide")
    w,h=summary["width"],summary["height"]
    scale=min(1,1280/w,800/h)
    dims=(int(w*scale/2)*2,int(h*scale/2)*2)
    credit=summary.get("source_credit")
    attribution=(["-metadata","comment="+credit+" "+summary.get("source_url","")+" · Recadrage, annotations ONZE"] if credit else [])
    cap=cv2.VideoCapture(str(media))
    samples=Samples(folder,summary)
    pal=colors(config["roster"])
    step=max(1,int(30*fps));parts=[]
    try:
        for start in range(first,end,step):
            limit=min(end,start+step)
            part=out/f"p{start:010}.mp4"
            marker=part.with_suffix(".sha256")
            parts.append(part)
            if not (part.is_file() and marker.is_file() and digest(part)==marker.read_text()):
                tmp=part.with_suffix(".part.mp4")
                cap.set(cv2.CAP_PROP_POS_FRAMES,start)
                cmd=["ffmpeg","-nostdin","-v","error","-y","-f","rawvideo","-pixel_format","bgr24",
                     "-video_size",f"{dims[0]}x{dims[1]}","-framerate",str(fps),"-i","pipe:0","-an","-c:v","libx264",
                     "-pix_fmt","yuv420p","-preset","veryfast","-threads","2","-movflags","+faststart",*attribution,str(tmp)]
                proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
                try:
                    for i in range(start,limit):
                        ok,im=cap.read()
                        if not ok:raise ValueError("Lecture interrompue")
                        if dims!=(w,h):im=cv2.resize(im,dims)
                        samples.paint(im,i/fps,config,pal)
                        proc.stdin.write(im.tobytes())
                        if (i-first)%25==0:notify((i-first)/(end-first))
                finally:
                    proc.stdin.close()
                    code=proc.wait()
                if code:raise ValueError("Encodage interrompu")
                tmp.replace(part)
                marker.write_text(digest(part))
            notify((limit-first)/(end-first))
    finally:cap.release()
    tmp=out/"film.tmp.mp4"
    if len(parts)==1:shutil.copyfile(parts[0],tmp)
    else:
        manifest=out/"parts.txt"
        manifest.write_text("".join(f"file '{p.name}'\n" for p in parts))
        subprocess.run(["ffmpeg","-nostdin","-v","error","-y","-f","concat","-safe","1","-i",str(manifest),
                        "-c","copy","-movflags","+faststart",*attribution,str(tmp)],check=True)
    probe=cv2.VideoCapture(str(tmp))
    count=int(probe.get(cv2.CAP_PROP_FRAME_COUNT))
    probe.release()
    if count!=end-first:raise ValueError(f"Nombre d’images incorrect ({count}/{end-first})")
    tmp.replace(out/"film.mp4")
    return count
