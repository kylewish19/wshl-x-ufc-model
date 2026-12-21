"""Prior-day KD exposure feasibility only. Never infer knockdown cause."""
import argparse,json
from pathlib import Path
from collections import defaultdict,Counter
from itertools import groupby
import numpy as np
import pandas as pd
from refit_ufc335_research_heads import load
from wshlx_ufc.historical_data import normalize_events,txt,bout,outcome,method,rounds
from wshlx_ufc.opponent_grappling_shadow import count,integer,seconds
ROOT=Path(__file__).resolve().parents[1]
FIELDS=("KD","HEAD","SIG.STR.")
def build(t):
    days=normalize_events(t["events"]).set_index("event").date.to_dict()
    raw=defaultdict(list)
    for r in t["stats"].to_dict("records"):
        key=tuple(txt(r[k]) for k in ("EVENT","BOUT","FIGHTER"))
        rnd=integer(txt(r["ROUND"]).replace("Round ",""))
        kd=integer(r["KD"]);head=count(r["HEAD"]);sig=count(r["SIG.STR."])
        raw[key].append((rnd,kd,head,sig))
    records=[]
    for r in t["results"].to_dict("records"):
        e,b=txt(r["EVENT"]),txt(r["BOUT"]);p=bout(b);res=outcome(r["OUTCOME"]);d=days.get(e)
        if p is None or res is None or d is None or pd.isna(d) or d.year<2001:continue
        R=integer(r["ROUND"]);sec=seconds(r["TIME"]);sched=rounds(r.get("TIME FORMAT",r.get("TIME_FORMAT","")),r["WEIGHTCLASS"])
        m=method(r["METHOD"]);records.append((d,e,b,p,res,m,R,sec,sched))
    hist=defaultdict(lambda:np.zeros(8));out=[];audit=Counter()
    def totals(e,b,n,R):
        z=raw.get((e,b,n),[])
        if not z or any(x[0] is None for x in z) or sorted(x[0] for x in z)!=list(range(1,R+1)):return None
        if any(x[1] is None or x[2] is None or x[3] is None or x[2][0]>x[3][0] or x[2][1]>x[3][1] for x in z):return None
        return np.array([sum(x[1] for x in z),sum(x[2][0] for x in z),sum(x[3][0] for x in z)])
    for day,batch in groupby(sorted(records,key=lambda x:(x[0],x[1],x[2])),key=lambda x:x[0]):
        updates=[]
        for d,e,b,(a,c),res,m,R,sec,sched in batch:
            amb=any(x.casefold().strip()=="bruno silva" for x in (a,c))
            if {res[0],res[1]}=={"W","L"} and m in ("KO_TKO","SUB","DEC"):
                for n,o in ((a,c),(c,a)):
                    h=hist[n];v=hist[o]
                    out.append(dict(fight_id=f"{d.date()}::{e}::{a}::{c}",date=d,fighter=n,measured_bouts=int(h[7]),opp_measured_bouts=int(v[7]),kd_for=h[0],head_for=h[1],sig_for=h[2],kd_against=h[3],head_against=h[4],sig_against=h[5],minutes=h[6],kd_per100_head=100*(h[0]+.5)/(h[1]+50) if h[7] else None,kd_absorbed_per100_head=100*(h[3]+.5)/(h[4]+50) if h[7] else None,kd_per100_sig=100*(h[0]+.5)/(h[2]+50) if h[7] else None,kd_absorbed_per100_sig=100*(h[3]+.5)/(h[5]+50) if h[7] else None,kd_per15=15*h[0]/h[6] if h[6]>0 else None,kd_absorbed_per15=15*h[3]/h[6] if h[6]>0 else None))
            elapsed=(R-1)*300+sec if R is not None and sec is not None else 0
            if amb:audit["ambiguous_bouts_excluded_from_updates"]+=1;continue
            if not (R is not None and sched in (3,5) and 1<=R<=sched and sec is not None and 0<=sec<=300 and elapsed>0):
                audit["nonstandard_bouts"]+=1;continue
            aa,bb=totals(e,b,a,R),totals(e,b,c,R)
            if aa is None or bb is None:audit["missing_pairs"]+=1;continue
            audit["measured_pairs"]+=1
            for n,u,v in ((a,aa,bb),(c,bb,aa)):
                audit["fighter_bouts_with_kd"]+=int(u[0]>0)
                audit["zero_head_with_kd"]+=int(u[0]>0 and u[1]==0)
                audit["zero_sig_with_kd"]+=int(u[0]>0 and u[2]==0)
                updates.append((n,np.r_[u,v,elapsed/60,1]))
        for n,v in updates:hist[n]+=v
    return pd.DataFrame(out),dict(audit)
def synthetic():
    e=pd.DataFrame({"EVENT":["one","two"],"DATE":["2020-01-01","2020-01-02"]})
    r=pd.DataFrame([dict(EVENT=ev,BOUT=b,OUTCOME="W/L",METHOD="KO/TKO",ROUND=1,TIME="2:00",WEIGHTCLASS="Lightweight Bout",**{"TIME FORMAT":"3 Rnd"}) for ev,b in [("one","A vs. B"),("one","A vs. C"),("two","A vs. D")]])
    s=pd.DataFrame([dict(EVENT=x.EVENT,BOUT=x.BOUT,FIGHTER=n,ROUND="Round 1",KD=0,HEAD="2 of 3",**{"SIG.STR.":"3 of 4"}) for x in r.itertuples() for n in x.BOUT.split(" vs. ")])
    t={"events":e,"results":r,"stats":s};f,_=build(t)
    z=s.copy();z.loc[(z.BOUT=="A vs. B")&(z.FIGHTER=="A"),"KD"]=1
    g,_=build({**t,"stats":z});first=f.date==pd.Timestamp("2020-01-01")
    pd.testing.assert_frame_equal(f.loc[first],g.loc[first]);assert not f.loc[~first].equals(g.loc[~first])
    return True
def main():
    p=argparse.ArgumentParser();p.add_argument("--dataset",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    r=json.loads((ROOT/"reports/model_health/2026-12-15_UFC335_REFERENCE_HEADS_VERIFIED.json").read_text());t,_=load(a.dataset,r["dataset_manifest_sha256"])
    assert synthetic();f,cov=build(t)
    assert len(f)==17196 and not f.duplicated(["fight_id","fighter"]).any()
    assert not np.isinf(f.select_dtypes("number").to_numpy()).any()
    groups={}
    for name,g in [("modern",f),("2022_plus",f[f.date.dt.year>=2022])]:
        groups[name]=dict(fights=int(g.fight_id.nunique()),perspectives=len(g),both_prior_measured=int(((g.measured_bouts>0)&(g.opp_measured_bouts>0)).sum()),prior_zero_head=int(((g.measured_bouts>0)&(g.head_for==0)).sum()),nonmissing={k:int(g[k].notna().sum()) for k in g if k.startswith("kd_")},correlation_head_vs_minute=g[["kd_per100_head","kd_per15","kd_absorbed_per100_head","kd_absorbed_per15"]].corr().to_dict())
    report=dict(schema="WSHLX_KD_HEAD_EXPOSURE_FEASIBILITY_RESULT_V1",coverage=cov,groups=groups,synthetic_same_day_invariance=True,model_fit=False,production_migrated=False,prospective_credit=0,limits="Aggregate descriptive ratio, not causal strike-to-KD conversion. Prior identity ambiguity excluded from measured updates. Zero exposure retained; smoothed ratios not observed rates. No performance test.")
    with a.output.open("x") as f:json.dump(report,f,indent=2,allow_nan=False)
    print("KD_HEAD_FEASIBILITY",json.dumps(report,allow_nan=False))
if __name__=="__main__":main()
