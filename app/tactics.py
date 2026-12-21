"""Aggregate trusted projections only, in fixed-size time bins, without retaining frames."""
import math
from collections import Counter, defaultdict


def control(people,ball,cal):
    """Assign a probable controlling team or abstain on a duel/pass/poor observations."""
    if (not cal.valid or cal.score<.78 or not ball or ball.get("predicted")
            or not ball.get("world") or ball.get("confidence",0)<.5 or ball.get("shot")):
        return
    players=[p for p in people if p["class"]=="player" and p.get("world")]
    safe=[p for p in players if p.get("safe") and p.get("team") in (1,2)]
    counts=Counter(p["team"] for p in safe)
    if min(counts[1],counts[2])<4 or len(safe)<.8*len(players):return
    near=sorted((math.dist(p['world'],ball['world']),p['team']) for p in safe)
    if near[0][0]>1.9 or any(team!=near[0][1] and d<near[0][0]+.8 for d,team in near):
        return
    return near[0][1]


def summary_bin(t):
    return {"start_s":int(t//30)*30,"active_s":0.,"calibrated_s":0.,
            "teams":{str(k):defaultdict(list) for k in (1,2)},"possession":Counter()}


class Timeline:
    def __init__(self):
        self.heat={str(k):[0]*96 for k in (1,2)}
        self.zones={str(k):[0.]*12 for k in (1,2)}
        self.bins={}
        self.control=Counter()
        self.seconds=0.
        self.identified=0
        self.people=0

    def add(self,t,dt,cal,people,ball,shape):
        current=self.bins.setdefault(int(t//30),summary_bin(t))
        current["active_s"]+=dt
        self.seconds+=dt
        for p in people:
            if p["class"]!="player":continue
            self.people+=1
            team=str(p.get("team",0))
            if team not in self.heat:continue
            self.identified+=int(p['safe'])
            if not p.get("world"):continue
            x,y=p["world"]
            small=min(int(3*y/68),2)*4+min(int(4*x/105),3)
            large=min(int(8*y/68),7)*12+min(int(12*x/105),11)
            self.heat[team][large]+=1
            self.zones[team][small]+=dt
        if not cal.valid:return
        current['calibrated_s']+=dt
        for team,data in shape.items():
            for k,v in data.items():
                if v is not None:current['teams'][team][k].append(v)
        pos=control(people,ball,cal)
        if pos:
            self.control[pos]+=dt
            current['possession'][pos]+=dt

    @staticmethod
    def share(counter):
        total=sum(counter.values())
        if total<5:return None
        a=round(100*counter[1]/total)
        return dict(team1=a,team2=100-a,classified_s=round(total,1),approximate=True)

    def finish(self,stats):
        labelled=self.identified/max(1,self.people)
        coverage=sum(self.control.values())/max(.01,self.seconds)
        reliable=(stats['ball_percent_sampled_frames']>=80 and labelled>=.8 and coverage>=.3
                  and stats['team_switches_after_majority_vote']==0
                  and stats.get("raw_team_label_changes",0)<=self.people*.03)
        bins=[]
        for row in self.bins.values():
            out={key:round(row[key],2) for key in ["start_s","active_s","calibrated_s"]}
            out["teams"]={k:{field:round(sum(values)/len(values),2) for field,values in team.items()}
                          for k,team in row["teams"].items()}
            out["possession"]=self.share(row["possession"]) if reliable else None
            bins.append(out)
        return dict(timeline=bins,heat=self.heat,zones={k:[round(x,1) for x in z] for k,z in self.zones.items()},
                    possession=self.share(self.control) if reliable else None,
                    control_coverage=round(coverage,3),safe_team_fraction=round(labelled,3))
