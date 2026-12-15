"""Research-only opponent-conditioned grappling feature feasibility.
No fitting or model selection. Strictly prior-date history, observed counts only.
"""
from collections import defaultdict
import re
import numpy as np
import pandas as pd
from wshlx_ufc.historical_data import normalize_events,txt,bout,outcome,method,rounds,col

# Fixed feasibility priors, not fitted against test outcomes.
# Observed allowed TD fraction is shrunk toward 0.35 with 20 attempts.
# Opponent submission attempt production is shrunk toward 0.5 per 15 min
# with 30 minutes of exposure. These are explicit research defaults.
FIELDS=("td_attempt_rate15","td_allowed_rate15","td_accuracy","td_allowed_fraction",
        "td_offense_residual","td_defense_residual","sub_attempt_rate15",
        "sub_attempts_faced_rate15","sub_offense_residual15","sub_defense_residual15",
        "sub_win_rate_per_bout","sub_loss_rate_per_bout","control_share",
        "opponent_control_share","sub_attempts_per_control_minute_proxy",
        "measured_minutes","measured_bouts","result_bouts")
def count(v):
    m=re.fullmatch(r"(\d+)\s+of\s+(\d+)",txt(v))
    if not m:return None
    a,b=map(int,m.groups())
    return (a,b) if 0<=a<=b else None
def integer(v):
    s=txt(v)
    try:
        x=float(s)
        return int(x) if np.isfinite(x) and x>=0 and x.is_integer() else None
    except (ValueError,TypeError):return None
def seconds(v):
    m=re.fullmatch(r"(\d+):(\d{2})",txt(v))
    if not m:return None
    a,b=map(int,m.groups())
    return 60*a+b if b<60 else None
def ratio(a,b):
    return a/b if b>0 else np.nan
def snap(s):
    m=s["minutes"];b=s["result_bouts"];c=s["control"]
    return dict(zip(FIELDS,[
        15*ratio(s["td_att"],m),15*ratio(s["td_faced"],m),
        ratio(s["td_land"],s["td_att"]),ratio(s["td_allowed"],s["td_faced"]),
        ratio(s["td_residual"],s["td_att"]),ratio(s["td_def_residual"],s["td_faced"]),
        15*ratio(s["sub_att"],m),15*ratio(s["sub_faced"],m),
        15*ratio(s["sub_residual"],m),15*ratio(s["sub_def_residual"],m),
        ratio(s["sub_wins"],b),ratio(s["sub_losses"],b),
        ratio(c,60*m),ratio(s["opp_control"],60*m),
        ratio(s["sub_att"],c/60),m,s["measured_bouts"],b]))
def raw_rounds(stats):
    needed=("EVENT","BOUT","FIGHTER","ROUND","TD","SUB.ATT","CTRL")
    cs={k:col(stats,k,"SUB ATT") if k=="SUB.ATT" else col(stats,k) for k in needed}
    if not all(cs.values()):raise ValueError("Missing required grappling columns")
    out=defaultdict(list)
    for r in stats.to_dict("records"):
        key=tuple(txt(r[cs[k]]) for k in ("EVENT","BOUT","FIGHTER"))
        match=re.fullmatch(r"(?:Round\s+)?(\d+)",txt(r[cs["ROUND"]]),re.I)
        td=count(r[cs["TD"]]);sub=integer(r[cs["SUB.ATT"]]);ctrl=seconds(r[cs["CTRL"]])
        out[key].append((int(match[1]) if match else None,td,sub,ctrl))
    return out
def aggregate(rows,end_round,end_seconds):
    if not rows or any(r[0] is None for r in rows):return None
    if sorted(r[0] for r in rows)!=list(range(1,end_round+1)):return None
    if any(r[1] is None or r[2] is None or r[3] is None for r in rows):return None
    if any(r[3]>(end_seconds if r[0]==end_round else 300) for r in rows):return None
    return dict(td_land=sum(r[1][0] for r in rows),td_att=sum(r[1][1] for r in rows),sub_att=sum(r[2] for r in rows),control=sum(r[3] for r in rows))
def build(events,results,stats):
    E=normalize_events(events).set_index("event");raw=raw_rounds(stats)
    fights=[]
    for x in results.to_dict("records"):
        ev,b=txt(x["EVENT"]),txt(x["BOUT"]);p,q=bout(b),outcome(x["OUTCOME"])
        if p is None or q is None or ev not in E.index:continue
        d=pd.Timestamp(E.at[ev,"date"])
        if pd.isna(d) or d.year<2001:continue
        mg=method(x["METHOD"]);R=integer(x["ROUND"]);sec=seconds(x["TIME"])
        sched=rounds(x.get("TIME FORMAT",x.get("TIME_FORMAT","")),x["WEIGHTCLASS"])
        fid=f"{d.date()}::{ev}::{p[0]}::{p[1]}"
        fights.append((d,fid,ev,b,p,q,mg,R,sec,sched))
    states=defaultdict(lambda:defaultdict(float));rows=[];coverage=defaultdict(int)
    from itertools import groupby
    for day,group in groupby(sorted(fights,key=lambda x:(x[0],x[1])),key=lambda x:x[0]):
        pending=[]
        for d,fid,ev,b,(a,c),(oa,oc),mg,R,sec,sched in group:
            A,B=states[a],states[c]
            if {oa,oc}=={"W","L"} and mg in ("KO_TKO","SUB","DEC"):
                for n,o,s,t in ((a,c,A,B),(c,a,B,A)):
                    own,opp=snap(s),snap(t)
                    row={"fight_id":fid,"fighter":n,"date":d}
                    for k in FIELDS:
                        row["gr_"+k]=own[k];row["gr_opp_"+k]=opp[k]
                    # Interaction of adjusted offense and opponent adjusted defense.
                    row["gr_td_matchup_residual"]=own["td_offense_residual"]+opp["td_defense_residual"]
                    row["gr_sub_matchup_residual15"]=own["sub_offense_residual15"]+opp["sub_defense_residual15"]
                    row["gr_sub_attempt_vulnerability"]=own["sub_attempt_rate15"]*opp["sub_attempts_faced_rate15"]
                    rows.append(row)
            # Restrict performance exposure to ordinary 3/5-round timing and paired complete records.
            duration=(R-1)*300+sec if R is not None and sec is not None else 0
            standard=sched in (3,5) and R is not None and 1<=R<=sched and sec is not None and 0<=sec<=300 and duration>0
            aa,bb=(aggregate(raw.get((ev,b,n)),R,sec) if standard else None for n in (a,c))
            measured=aa is not None and bb is not None and aa["control"]+bb["control"]<=duration
            coverage["measured_bouts" if measured else "unmeasured_bouts"]+=1
            for n,o,res,s,t,own,opp in ((a,c,oa,A,B,aa,bb),(c,a,oc,B,A,bb,aa)):
                delta=defaultdict(float)
                if {oa,oc}=={"W","L"} and mg in ("KO_TKO","SUB","DEC"):
                    delta["result_bouts"]=1
                    delta["sub_wins"]=int(res=="W" and mg=="SUB")
                    delta["sub_losses"]=int(res=="L" and mg=="SUB")
                if measured:
                    m=duration/60
                    # Compare observed counts to opponent's pre-bout allowed/produced rates.
                    td_allow=(t["td_allowed"]+7)/(t["td_faced"]+20)
                    td_attack=(t["td_land"]+7)/(t["td_att"]+20)
                    sub_allow=(t["sub_faced"]+1)/(t["minutes"]+30)
                    sub_attack=(t["sub_att"]+1)/(t["minutes"]+30)
                    delta.update(minutes=m,measured_bouts=1,td_land=own["td_land"],td_att=own["td_att"],td_allowed=opp["td_land"],td_faced=opp["td_att"],
                        td_residual=own["td_land"]-own["td_att"]*td_allow,td_def_residual=opp["td_land"]-opp["td_att"]*td_attack,
                        sub_att=own["sub_att"],sub_faced=opp["sub_att"],sub_residual=own["sub_att"]-m*sub_allow,
                        sub_def_residual=opp["sub_att"]-m*sub_attack,control=own["control"],opp_control=opp["control"])
                pending.append((n,delta))
        for n,delta in pending:
            for k,v in delta.items():states[n][k]+=v
    f=pd.DataFrame(rows)
    if f.duplicated(["fight_id","fighter"]).any():raise ValueError("Duplicate perspective")
    return f,dict(coverage)
