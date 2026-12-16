"""Observed UFC career progression, disjoint prior calendar windows.
Not a causal aging measure. No current-bout observations or invented rates.
"""
from collections import defaultdict,Counter
from itertools import groupby
import re
import numpy as np
import pandas as pd
from wshlx_ufc.historical_data import normalize_events,txt,bout,outcome,method,col
from wshlx_ufc.opponent_grappling_shadow import count,integer,seconds
METHODS=("KO_TKO","SUB","DEC")
METRICS=("score","ko_win","sub_win","ko_loss","sub_loss","sig_per15","sig_abs_per15",
         "sig_acc","sig_def","td_per15","td_allowed_per15","sub_per15","kd_per15","kd_abs_per15",
         "control_share","opp_control_share")
FIELDS=["career_days"]+[f"{w}_{n}" for w in ("recent","earlier") for n in ("rated_bouts","measured_bouts","measured_minutes",*METRICS)]+["delta_"+k for k in METRICS]
assert len(FIELDS)==55
def ratio(a,b):return a/b if b>0 else np.nan
def standard_format(v):
    m=re.fullmatch(r"(3|5)\s*Rnd\s*\(([^)]+)\)",txt(v),re.I)
    if not m:return None
    n=int(m[1]);return n if m[2].replace(" ","").split("-")==["5"]*n else None
def parse(stats):
    names=("EVENT","BOUT","FIGHTER","ROUND","SIG.STR.","TD","SUB.ATT","KD","CTRL")
    c={k:col(stats,k,"SUB ATT") if k=="SUB.ATT" else col(stats,k) for k in names}
    assert all(c.values()),c
    out={};dupe=set()
    for r in stats.to_dict("records"):
        rnd=re.fullmatch(r"(?:Round\s*)?(\d+)",txt(r[c["ROUND"]]),re.I)
        if not rnd:continue
        key=tuple(txt(r[c[k]]) for k in ("EVENT","BOUT","FIGHTER"))+(int(rnd[1]),)
        if key in out:dupe.add(key);continue
        s=count(r[c["SIG.STR."]]);t=count(r[c["TD"]]);sub=integer(r[c["SUB.ATT"]]);kd=integer(r[c["KD"]]);ctrl=seconds(r[c["CTRL"]])
        out[key]=np.array([*s,*t,sub,kd,ctrl],float) if all(x is not None for x in (s,t,sub,kd,ctrl)) else None
    for k in dupe:out[k]=None
    return out,len(dupe)
def measured(raw,e,b,a,c,R,sec,sched):
    if sched not in (3,5) or R is None or sec is None or not 1<=R<=sched or not 0<=sec<=300:return None
    elapsed=(R-1)*300+sec
    if elapsed<=0:return None
    aa=[];bb=[]
    for j in range(1,R+1):
        u,v=(raw.get((e,b,n,j)) for n in (a,c))
        limit=sec if j==R else 300
        if u is None or v is None or u[-1]+v[-1]>limit:return None
        aa.append(u);bb.append(v)
    # Reject extraneous round rows as well as missing expected rows.
    if any((e,b,n,j) in raw for n in (a,c) for j in range(R+1,6)):return None
    return elapsed/60,np.sum(aa,axis=0),np.sum(bb,axis=0)
def window(h):
    # History tuples: (date, result score, method, measured minutes, own counts, opposing counts).
    n=len(h);valid=[r for r in h if r[4] is not None];m=sum(r[3] for r in valid)
    own=np.sum([r[4] for r in valid],axis=0) if valid else np.zeros(7)
    opp=np.sum([r[5] for r in valid],axis=0) if valid else np.zeros(7)
    decisive=[r for r in h if r[1] in (0.,1.)]
    f=lambda score,method:ratio(sum(r[1]==score and r[2]==method for r in decisive),len(decisive))
    vals=[ratio(sum(r[1] for r in h),n),f(1.,"KO_TKO"),f(1.,"SUB"),f(0.,"KO_TKO"),f(0.,"SUB"),
          15*ratio(own[0],m),15*ratio(opp[0],m),ratio(own[0],own[1]),1-ratio(opp[0],opp[1]),
          15*ratio(own[2],m),15*ratio(opp[2],m),15*ratio(own[4],m),15*ratio(own[5],m),15*ratio(opp[5],m),
          ratio(own[6],60*m),ratio(opp[6],60*m)]
    assert len(vals)==len(METRICS)
    return [n,len(valid),m,*vals]
def snapshot(h,first,d):
    a=window([r for r in h if 1<=(d-r[0]).days<=365])
    b=window([r for r in h if 366<=(d-r[0]).days<=730])
    z=[(d-first).days if first is not None else np.nan,*a,*b,*(np.array(a[3:])-np.array(b[3:]))]
    return dict(zip(FIELDS,z,strict=True))
def build_rows(rows):
    hist=defaultdict(list);first={};out=[];audit=Counter();seen=set()
    for d,group in groupby(sorted(rows,key=lambda r:r[:4]),key=lambda r:r[0]):
        batch=list(group)
        for day,e,a,c,res,m,stats in batch:
            k=(day,e,*sorted((a,c)))
            assert k not in seen and a!=c,k
            seen.add(k)
            if set(res)=={"W","L"} and m in METHODS:
                for n,o in ((a,c),(c,a)):
                    u=snapshot(hist[n],first.get(n),d);v=snapshot(hist[o],first.get(o),d)
                    out.append(dict(fight_id=f"{d.date()}::{e}::{a}::{c}",fighter=n,date=d,
                       **{"cp_"+k:v for k,v in u.items()},**{"cp_opp_"+k:v for k,v in v.items()}))
        for day,e,a,c,res,m,stats in batch:
            if any(n.casefold().strip()=="bruno silva" for n in (a,c)):
                audit["ambiguous_bouts_skipped"]+=1;continue
            if set(res)=={"W","L"} and m in METHODS:s=float(res[0]=="W")
            elif res==("D","D"):s=.5
            else:audit["unrated_bouts_skipped"]+=1;continue
            minutes,u,v=stats if stats is not None else (0.,None,None)
            for n,score,own,opp in ((a,s,u,v),(c,1-s,v,u)):
                first.setdefault(n,d)
                hist[n].append((d,score,m,minutes,own,opp))
            audit["rated_bouts"]+=1;audit["measured_bouts" if stats is not None else "unmeasured_bouts"]+=1
        # Retain only data needed for subsequent windows; career start stored separately.
        for n in {x for r in batch for x in r[2:4]}:hist[n]=[r for r in hist[n] if (d-r[0]).days<=730]
    f=pd.DataFrame(out)
    assert not f.duplicated(["fight_id","fighter","date"]).any()
    return f,dict(audit)
def build(t):
    days=normalize_events(t["events"]).set_index("event").date.to_dict()
    raw,dupes=parse(t["stats"]);rows=[];formats=Counter()
    for r in t["results"].to_dict("records"):
        e,b=txt(r["EVENT"]),txt(r["BOUT"]);p=bout(b);res=outcome(r["OUTCOME"]);d=days.get(e)
        if p is None or res is None or d is None or pd.isna(d) or d.year<2001:continue
        fmt=txt(r.get("TIME FORMAT",r.get("TIME_FORMAT","")));sched=standard_format(fmt)
        if sched is None:formats[fmt]+=1
        z=measured(raw,e,b,*p,integer(r["ROUND"]),seconds(r["TIME"]),sched)
        rows.append((d,e,*p,res,method(r["METHOD"]),z))
    f,a=build_rows(rows);return f,a,dupes,dict(formats)
def synthetic():
    day=pd.Timestamp("2020-01-01");dt=lambda n:day+pd.Timedelta(days=n)
    u=np.array([3,6,1,2,1,0,100],float);v=np.array([2,4,0,1,0,1,20],float)
    z=(5.,u,v)
    rows=[(dt(0),"a","A","B",("W","L"),"SUB",z),(dt(365),"b","A","C",("W","L"),"DEC",z),
          (dt(365),"c","A","D",("L","W"),"KO_TKO",None),(dt(730),"d","A","E",("W","L"),"DEC",None),
          (dt(731),"e","A","F",("L","W"),"DEC",None)]
    f,_=build_rows(rows);g,_=build_rows(rows[::-1]);pd.testing.assert_frame_equal(f,g)
    q=f[(f.fighter=="A")&(f.date==dt(730))].iloc[0]
    assert q.cp_recent_rated_bouts==2 and q.cp_earlier_rated_bouts==1
    assert q.cp_recent_measured_bouts==1 and q.cp_recent_score==.5 and q.cp_earlier_score==1.
    assert q.cp_delta_score==-.5 and q.cp_delta_sig_per15==0
    q=f[(f.fighter=="A")&(f.date==dt(731))].iloc[0]
    assert q.cp_recent_rated_bouts==1 and q.cp_earlier_rated_bouts==2 and pd.isna(q.cp_recent_sig_per15)
    changed=list(rows);changed[1]=(dt(365),"b","A","C",("L","W"),"DEC",z)
    g,_=build_rows(changed);pd.testing.assert_frame_equal(f[f.date<=dt(365)],g[g.date<=dt(365)])
    assert not f[f.date>dt(365)].equals(g[g.date>dt(365)])
    assert standard_format("3 Rnd (5-5-5)")==3 and standard_format("5 Rnd (5-5-5-5-5)")==5
    assert standard_format("3 Rnd (10-5-5)") is None and standard_format("3 Rnd") is None
    raw={("e","b","A",1):u,("e","b","B",1):v}
    assert measured(raw,"e","b","A","B",1,300,3) is not None
    assert measured(raw,"e","b","A","B",1,100,3) is None
    assert measured(raw,"e","b","A","B",2,300,3) is None
    return True
