"""Research-only fully elapsed round progression, separated by scheduled format.
Earlier rounds in completed historical bouts are descriptive survivor-conditioned
measurements, not causal fatigue, and partial rounds are never extrapolated.
"""
from collections import defaultdict,Counter
from itertools import groupby
import re
import numpy as np
import pandas as pd
from wshlx_ufc.historical_data import normalize_events,txt,bout,outcome,method,rounds
from wshlx_ufc.opponent_grappling_shadow import integer,seconds,count

PHASES=((3,2),(3,3),(5,2),(5,3),(5,4),(5,5))
FIELDS=("pairs","sig_attempt_delta","sig_landed_delta","opp_sig_attempt_delta","opp_sig_landed_delta",
        "sig_accuracy_delta","opp_sig_accuracy_delta","td_attempt_delta","opp_td_attempt_delta",
        "td_accuracy_delta","opp_td_accuracy_delta")
# State by schedule and comparison round. Four 4-value count vectors:
# own R1, own later, opponent R1, opponent later; [sig land,attempt,td land,attempt].
def fresh():
    return np.zeros((len(PHASES),17),dtype=float)
def snapshot(s):
    out={}
    def ratio(a,b):return a/b if b>0 else np.nan
    for i,(sched,rnd) in enumerate(PHASES):
        n=s[i,0];a,b,c,d=s[i,1:].reshape(4,4)
        values=[n,ratio(b[1]-a[1],n),ratio(b[0]-a[0],n),ratio(d[1]-c[1],n),ratio(d[0]-c[0],n),
                ratio(b[0],b[1])-ratio(a[0],a[1]),ratio(d[0],d[1])-ratio(c[0],c[1]),
                ratio(b[3]-a[3],n),ratio(d[3]-c[3],n),
                ratio(b[2],b[3])-ratio(a[2],a[3]),ratio(d[2],d[3])-ratio(c[2],c[3])]
        out.update({f"rp_{sched}r_r{rnd}_{k}":v for k,v in zip(FIELDS,values)})
    return out
def build(t):
    days=normalize_events(t["events"]).set_index("event").date.to_dict()
    raw={};duplicate=set()
    for r in t["stats"].to_dict("records"):
        e,b,n=map(txt,[r["EVENT"],r["BOUT"],r["FIGHTER"]])
        m=re.fullmatch(r"(?:Round\s*)?(\d+)",txt(r["ROUND"]),re.I)
        if not m:continue
        k=(e,b,n,int(m[1]))
        if k in raw:duplicate.add(k);continue
        sig=count(r["SIG.STR."]);td=count(r["TD"])
        raw[k]=np.array([*sig,*td],float) if sig is not None and td is not None else None
    for k in duplicate:raw[k]=None
    records=[]
    for r in t["results"].to_dict("records"):
        e,b=txt(r["EVENT"]),txt(r["BOUT"]);p=bout(b);res=outcome(r["OUTCOME"]);d=days.get(e)
        if p is None or res is None or d is None or pd.isna(d) or d.year<2001:continue
        R=integer(r["ROUND"]);sec=seconds(r["TIME"])
        sched=rounds(r.get("TIME FORMAT",r.get("TIME_FORMAT","")),r["WEIGHTCLASS"])
        records.append((d,e,b,p,res,method(r["METHOD"]),R,sec,sched))
    hist=defaultdict(fresh);out=[];audit=Counter()
    for day,batch in groupby(sorted(records,key=lambda x:(x[0],x[1],x[2])),key=lambda x:x[0]):
        updates=[]
        for d,e,b,(a,c),res,m,R,sec,sched in batch:
            if set(res)=={"W","L"} and m in ("KO_TKO","SUB","DEC"):
                for n,o in ((a,c),(c,a)):
                    own=snapshot(hist[n]);opp=snapshot(hist[o])
                    out.append(dict(fight_id=f"{d.date()}::{e}::{a}::{c}",fighter=n,date=d,
                        **own,**{"opp_"+k:v for k,v in opp.items()}))
            if any(x.casefold().strip()=="bruno silva" for x in (a,c)):
                audit["ambiguous_bouts_excluded"]+=1;continue
            if not (R is not None and sched in (3,5) and 1<=R<=sched and sec is not None and 0<=sec<=300):
                audit["nonstandard_bouts"]+=1;continue
            # A later round must itself have completed; no extrapolated partial rounds.
            full=R if sec==300 else R-1
            for i,(s,j) in enumerate(PHASES):
                if sched!=s or full<j:continue
                tag=f"{s}r_r{j}"
                audit[tag+"_eligible"]+=1
                aa,ab,ba,bb=[raw.get((e,b,n,k)) for n,k in ((a,1),(a,j),(c,1),(c,j))]
                if any(x is None for x in (aa,ab,ba,bb)):
                    audit[tag+"_missing"]+=1;continue
                audit[tag+"_measured"]+=1
                updates.append((a,i,np.r_[1,aa,ab,ba,bb]))
                updates.append((c,i,np.r_[1,ba,bb,aa,ab]))
        for n,i,delta in updates:hist[n][i]+=delta
    f=pd.DataFrame(out)
    if f.duplicated(["fight_id","fighter","date"]).any():raise ValueError("Duplicate perspective")
    return f,dict(audit),len(duplicate)
