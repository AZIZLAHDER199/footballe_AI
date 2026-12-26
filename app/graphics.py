"""Python drawing primitives for the media overlay and the two tactical views."""
from __future__ import annotations

import math
from collections import Counter
from html import escape

import numpy as np

from app.calibration import LANDMARKS, project
from app.playback import ARROWS, band_label, name, review_line, selected
from app.report import kit

WHITE = "#eef4fa"
GOLD = "#ffca55"
MINT = "#2de4a7"
INK = "#09151a"


def palette(roster):
    return {0:WHITE, 1:kit(roster,1), 2:kit(roster,2), -1:GOLD, -2:"#bba2ff"}


def colour(p, pal, active=True):
    if not active:
        return WHITE
    if p["class"]=="referee":
        return pal[-1]
    if p["class"]=="goalkeeper":
        return pal[-2]
    return pal.get(p.get("team"),WHITE)


def contrast(value):
    r,g,b = bytes.fromhex(value[1:])
    return INK if .299*r+.587*g+.114*b > 140 else "#ffffff"


class Drawing:
    """Small SVG scene with a fixed pixel coordinate system and escaped labels."""
    def __init__(self, width, height):
        self.width,self.height = width,height
        self.parts = []
        self.cards = []

    def finish(self):
        return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.width} {self.height}" '
                'width="100%" height="100%" font-family="Segoe UI,Arial,sans-serif" '
                'stroke-linejoin="round" stroke-linecap="round">'+''.join(self.parts)+'</svg>')

    def circle(self, point, radius, fill, stroke=INK, weight=1.5, dashed=False):
        x,y = point
        style = ' stroke-dasharray="4 4"' if dashed else ""
        self.parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius:.1f}" fill="{fill}" '
                          f'stroke="{stroke}" stroke-width="{weight:.1f}"{style}/>')

    def line(self, points, colour, width, alpha=1):
        if len(points)<2:
            return
        pts = " ".join(f"{x:.1f},{y:.1f}" for x,y in points)
        self.parts.append(f'<polyline points="{pts}" stroke="{colour}" stroke-width="{width:.1f}" '
                          f'fill="none" opacity="{alpha:.2f}"/>')

    def text(self, x, y, message, size, colour=WHITE):
        self.parts.append(f'<text x="{x:.1f}" y="{y:.1f}" dominant-baseline="central" '
                          f'text-anchor="middle" font-size="{size:.1f}" font-weight="700" '
                          f'fill="{colour}">{escape(str(message))}</text>')

    def tag(self, centre, bottom, text, size, fill, *, stack=False):
        width = min(self.width-3, size*(.62*len(text)+1.05))
        h = size*1.53
        x = min(self.width-width-1, max(1, centre-width/2))
        y = min(self.height-h-1,max(1,bottom-h))
        if stack:
            # Spread labels in a crowded penalty area. Keep their stems tied
            # to the original detection and never change the actual boxes.
            origin = y
            for _ in range(4):
                if not any(x<r+2 and x+width>l-2 and y<b+2 and y+h>t-2
                           for l,t,r,b in self.cards):
                    break
                if y < h+4:
                    break
                y-=h+3
            if y < origin:
                self.line([(centre,bottom),(x+width/2,y+h)],fill,size*.12,.9)
            self.cards.append((x,y,x+width,y+h))
        self.parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{width:.1f}" height="{h:.1f}" '
                          f'rx="{size*.34:.1f}" fill="{fill}" stroke="#08101550" stroke-width=".8"/>')
        self.text(x+width/2,y+.49*h,text,size,contrast(fill))

    def shot(self, a, b, kind, unit):
        dx,dy = b[0]-a[0],b[1]-a[1]
        distance = math.hypot(dx,dy)
        if distance<2 or not math.isfinite(distance):
            return
        dx,dy = dx/distance,dy/distance
        length = min(14*unit,distance*.4)
        left = (b[0]-length*(dx+.62*dy),b[1]-length*(dy-.62*dx))
        right = (b[0]-length*(dx-.62*dy),b[1]-length*(dy+.62*dx))
        self.parts.append(f'<g data-direction="{kind}">')
        for shade,weight in [(INK,7.4),(ARROWS[kind],4.3)]:
            self.line([a,b],shade,unit*weight)
            self.line([left,b,right],shade,unit*weight)
        self.parts.append("</g>")


def histories(history, frame, filters, duration=3):
    """Break a line on occlusion, weak association, cut, seek or segment change."""
    paths = []
    last = {}
    for row in history:
        if frame["t"]-row["t"]>duration or row.get("epoch")!=frame.get("epoch"):
            continue
        current = {}
        for p in row["people"]:
            if not p.get("safe") or not selected(p,filters):
                continue
            key = p["id"],p.get("segment")
            if key in last and row["t"]-last[key][0]<.6:
                seq = last[key][1]
            else:
                seq = []
                paths.append((p,seq))
            x,y,u,v = p["bbox"]
            seq.append((p.get("world"),((x+u)*.5,v)))
            current[key] = row["t"],seq
        last=current
    return [(p,seq) for p,seq in paths if len(seq)>1]


def video_svg(frame, view, width, height, paths, event):
    scene = Drawing(width,height)
    unit = width/970
    show = view.show
    colours = palette(view.roster)
    if frame and not frame["pause"]:
        if show["trails"]:
            H = frame["cal"].get("H")
            inverse = np.linalg.inv(H) if H else None
            for p,seq in paths:
                if inverse is not None and all(a for a,b in seq):
                    pts = project(inverse,[a for a,b in seq])
                    if not np.isfinite(pts).all():
                        continue
                else:
                    pts = [b for a,b in seq]
                scene.line(pts,INK,3.5*unit,.5)
                scene.line(pts,colour(p,colours,show["colors"]),1.9*unit,.92)
        for p in frame["people"]:
            if not selected(p,view.filters):
                continue
            x,y,a,b = p["bbox"]
            if b<=y or a<=x or x>width or a<0:
                continue
            centre = (x+a)*.5
            tone = colour(p,colours,show["colors"])
            scene.parts.append(f'<g data-player="{int(p["id"])}" data-role="{p["class"]}" '
                               f'data-safe="{int(p.get("safe",False))}">')
            if show["boxes"]:
                scene.parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{a-x:.1f}" height="{b-y:.1f}" '
                                   f'rx="{unit*2:.1f}" fill="none" stroke="{tone}" stroke-width="{unit*1.6:.1f}"/>')
            if show["colors"]:
                scene.parts.append(f'<ellipse cx="{centre:.1f}" cy="{b:.1f}" rx="{max(5*unit,(a-x)*.61):.1f}" '
                                   f'ry="{unit*2.8:.1f}" fill="none" stroke="{tone}" stroke-width="{unit*1.8:.1f}"/>')
            label = name(p,view.roster,show)
            if show["ids"] and p["class"]!="player":
                role="A" if p["class"]=="referee" else "G?" if p.get("provisional_role") else "G"
                label=role+" "+label
            if label:
                scene.tag(centre,y-unit*3,label,unit*11.4,tone,stack=True)
            scene.parts.append("</g>")
        ball = frame.get("ball")
        if show["ball"] and ball:
            xy = ball["xy"]
            scene.parts.append('<g data-ball="projection">' if ball.get("predicted") else '<g data-ball="mesure">')
            scene.circle(xy,unit*9,"none",INK,unit*4)
            scene.circle(xy,unit*9,"none",MINT,unit*2.35,bool(ball.get("predicted")))
            scene.parts.append("</g>")
        if event:
            if show["arrows"]:
                scene.shot(event["start"],event["end"],event["color"],unit)
            if show["probability"] and event.get("probability"):
                x,y = event["start"]
                scene.tag(x,y-19*unit,"But · "+band_label(event["probability"]),unit*13,WHITE)
        if view.review is not None:
            pts=review_line(frame,view.filters["player"],view.review_x,view.manual_line)
            scene.line(pts,INK,5*unit)
            scene.line(pts,GOLD,2*unit)
            for pos in view.manual_line:
                scene.circle(pos,4*unit,GOLD)
            scene.tag(108*unit,25*unit,"Aide visuelle · sans verdict",unit*11,GOLD)
    for n,point in enumerate(view.marks):
        px,py=point["u"]*width,point["v"]*height
        scene.circle((px,py),unit*9,MINT)
        scene.text(px,py,n+1,unit*11,INK)
    return scene.finish()


def pitch_point(point):
    return 20+6*point[0], 20+6*point[1]


def field(calibrated=True):
    scene = Drawing(670,448)
    scene.parts.append('<rect width="670" height="448" rx="14" fill="#12372e"/>')
    if not calibrated:
        scene.parts.append('<rect width="670" height="448" rx="14" fill="#1b2631"/>')
        scene.text(335,30,"Vue image · sans échelle",20,"#b1c5d8")
        return scene
    for x in range(20,649,105):
        scene.parts.append(f'<rect x="{x}" y="20" width="52.5" height="408" fill="#0a2e26" opacity=".63"/>')
    scene.parts.append('<g fill="none" stroke="#71a999" stroke-width="1.6">'
                       '<rect x="20" y="20" width="630" height="408"/>'
                       '<path d="M335 20V428M20 103H119V345H20M650 103H551V345H650'
                       'M20 169H53V279H20M650 169H617V279H650M20 202H9V246H20M650 202H661V246H650'
                       'M119 180Q163 224 119 268M551 180Q507 224 551 268"/>'
                       '<circle cx="335" cy="224" r="54.9"/></g>')
    for x in (86,335,584):
        scene.circle((x,224),3.6,"#80b4a4","none")
    return scene


def heat(scene, grid):
    peak = max(grid,default=0)
    if not peak:
        return
    for index,value in enumerate(grid):
        if not value:
            continue
        alpha = math.sqrt(value/peak)
        x,y = 20+(index%12)*52.5,20+(index//12)*51
        fill = f"rgb({int(88+165*alpha)},{int(206-102*alpha)},48)"
        scene.parts.append(f'<rect data-heat="{index}" x="{x:.1f}" y="{y:.1f}" width="52.5" height="51" '
                           f'fill="{fill}" opacity="{alpha*.77:.2f}"/>')


def heat_grid(history,filters):
    counts = Counter()
    for r in history:
        for p in r["people"]:
            if p.get("world") and selected(p,filters) and p["class"]=="player":
                x,y=p["world"]
                counts[min(11,max(0,int(x*12/105)))+12*min(7,max(0,int(y*8/68)))] += 1
    return [counts[i] for i in range(96)]


def pitch_svg(frame, view, width, height, history, paths, *, aggregate=None):
    show = view.show
    pal = palette(view.roster)
    valid = bool(frame and frame["cal"]["valid"])
    scene = field(valid or aggregate is not None)
    if aggregate is not None:
        heat(scene,aggregate)
        return scene.finish()
    if valid and show["heat"]:
        heat(scene,heat_grid(history,view.filters))
    if valid and show["trails"]:
        for p,seq in paths:
            if all(a for a,b in seq):
                scene.line([pitch_point(a) for a,b in seq],colour(p,pal,show["colors"]),3,.78)
    if frame and not frame["pause"] and show["map"]:
        for p in frame["people"]:
            if not selected(p,view.filters):
                continue
            if valid:
                if not p.get("world"):
                    continue
                pos=pitch_point(p["world"])
            else:
                x,y,a,b = p["bbox"]
                pos=(20+315*(x+a)/width,20+408*b/height)
            scene.circle(pos,10,colour(p,pal,show["colors"]),WHITE if p["class"]=="goalkeeper" else INK,2.8)
            if view.filters["player"]:
                scene.text(pos[0],pos[1]-26,"#"+str(p["id"]),21)
        ball=frame.get("ball")
        if valid and show["ball"] and ball and ball.get("world"):
            scene.circle(pitch_point(ball["world"]),7.5,"#ffff6e",INK,3)
    return scene.finish()


def landmarks_svg(chosen, points):
    scene = field()
    for i,pt in enumerate(LANDMARKS):
        done = any((m["x"],m["y"])==tuple(pt) for m in points)
        scene.circle(pitch_point(pt),10,GOLD if i==chosen else MINT if done else WHITE,INK,2)
    return scene.finish()


def event_svg(event, index, arrow, probability, roster):
    scene = field()
    frame = event["frames"][index]
    for team,identity,x,y,keeper in frame["people"]:
        point = pitch_point((x,y))
        tone=kit(roster,team)
        scene.circle(point,11.5,tone,WHITE if keeper else INK,3 if keeper else 1.5)
        scene.text(*point,identity,11,contrast(tone))
    segment = []
    for row in event["frames"][max(0,index-6):index+1]:
        if row["ball"]:
            segment.append(pitch_point(row["ball"]))
        else:
            scene.line(segment,WHITE,2,.65)
            segment=[]
    scene.line(segment,WHITE,2,.65)
    if frame.get("ball"):
        pt = pitch_point(frame["ball"])
        if index==15 and event.get("end"):
            if arrow:
                scene.shot(pt,pitch_point(event["end"]),event["color"],1.)
            if probability and event.get("probability"):
                scene.tag(pt[0],pt[1]-26,"But · "+band_label(event["probability"]),15,WHITE)
        scene.circle(pt,6,"#f8ff7e",INK,2.5)
    return scene.finish()
