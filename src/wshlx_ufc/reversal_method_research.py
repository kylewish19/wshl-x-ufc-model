"""Prior observed reversal statistics, research only.
Counts are not getups, submission escapes or causal positional recovery.
Use the same historical archive as Round86; no target round information.
"""
from collections import defaultdict
from itertools import groupby
import re
import numpy as np
import pandas as pd
from .historical_data import col,txt,bout
from .prefight_finish_resistance import ARCHIVE
from .round_method_v10 import strict_count,strict_time
FIELDS=("observed_bout_fraction","log_measured_rounds","own_reversals_per15_shrunk",
        "opponent_reversals_per15_shrunk","own_recent5_reversals_per15_shrunk",
        "opponent_recent5_reversals_per15_shrunk",
        "own_reversals_per_control_minute_proxy","opponent_reversals_per_control_minute_proxy")
N=len(FIELDS)
def read(root=ARCHIVE):
    df=pd.read_csv(root/"ufc_fight_stats.csv",low_memory=False)
    names={k:col(df,*v) for k,v in {"event":("EVENT",),"bout":("BOUT",),"fighter":("FIGHTER",),"round":("ROUND",),"rev":("REV.","REV"),"ctrl":("CTRL",)}.items()}
    if any(v is None for v in names.values()):raise ValueError("Missing reversal source columns: "+str(names))
    out={};bad=set()
    for r in df.to_dict("records"):
        p=bout(r[names["bout"]]);n=re.fullmatch(r"(?:Round\s*)?(\d+)",txt(r[names["round"]]),re.I);f=txt(r[names["fighter"]])
        if not p or not n or f not in p:continue
        k=(txt(r[names["event"]]),*sorted(p),f,int(n[1]))
        if k in out:bad.add(k);continue
        out[k]=(strict_count(r[names["rev"]]),strict_time(r[names["ctrl"]]))
    for k in bad:out.pop(k,None)
    return out,{"source_round_rows":len(out),"duplicate_keys_removed":len(bad),"measured_reversal_rows":sum(v[0] is not None for v in out.values())}
def snapshot(hist):
    # Full-bout coverage is explicit. Missing bouts do not enter exposure.
    observed=[r for r in hist if r is not None]
    recent=[r for r in hist[-5:] if r is not None]
    def rate(rows,i):
        return (sum(r[i] for r in rows)+.25*2)/(sum(r[2] for r in rows)/900+2)
    ctrl=[r for r in observed if r[4] is not None and r[5] is not None]
    def proxy(i,den):
        # Not an escape probability: reversal opportunities aren't measured.
        return (sum(r[i] for r in ctrl)+.1)/(sum(r[den] for r in ctrl)/60+5)
    return np.array([len(observed)/len(hist) if hist else 0.,np.log1p(sum(r[3] for r in observed)),rate(observed,0),rate(observed,1),rate(recent,0),rate(recent,1),proxy(0,5),proxy(1,4)],float)
def build(records,rounds):
    history=defaultdict(list);out={};audit={"prior_bouts":0,"paired_measured_bouts":0,"bouts_with_reversal":0}
    for day,batch in groupby(sorted(records,key=lambda r:(r["date"],r["event"],r["a"],r["b"])),key=lambda r:r["date"]):
        batch=list(batch)
        for r in batch:
            a,b=r["a"],r["b"];k=(day.isoformat(),r["event"],*sorted((a,b)))
            if k in out:raise ValueError("Duplicate bout")
            out[k]=(a,b,snapshot(history[a]),snapshot(history[b]))
        for r in batch:
            a,b=r["a"],r["b"];key=(r["event"],*sorted((a,b)));sec=float(r["elapsed_seconds"])
            n=int(np.ceil(sec/300))
            val=None;audit["prior_bouts"]+=1
            if day.year>=2001 and not r.get("round_format_mismatch") and 0<sec<=1500 and 1<=n<=5:
                sides=[[rounds.get((*key,f,i)) for i in range(1,n+1)] for f in (a,b)]
                if all(x is not None and x[0] is not None for side in sides for x in side):
                    rev=[sum(x[0] for x in side) for side in sides]
                    ctrl=[sum(x[1] for x in side) if all(x[1] is not None and x[1]<=min(300,sec-300*i) for i,x in enumerate(side)) else None for side in sides]
                    val=(*rev,sec,n,*ctrl)
                    audit["paired_measured_bouts"]+=1;audit["bouts_with_reversal"]+=int(sum(rev)>0)
            history[a].append(val)
            history[b].append(None if val is None else (val[1],val[0],val[2],val[3],val[5],val[4]))
    return out,audit
def features(f,side,lookup):
    k=(f["event_date"],f["event"],*sorted((f["fighter_a"],f["fighter_b"])))
    if f["feature_as_of_exclusive"]!=f["event_date"]:raise ValueError("Not as-of")
    a,b,va,vb=lookup[k]
    if f["fighter_"+side]==a:out=np.r_[va,vb]
    elif f["fighter_"+side]==b:out=np.r_[vb,va]
    else:raise ValueError("Identity mismatch")
    if out.shape!=(2*N,) or not np.isfinite(out).all():raise ValueError("Invalid reversal features")
    return out
