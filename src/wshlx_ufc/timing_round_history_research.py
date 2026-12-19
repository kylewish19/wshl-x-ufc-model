"""Research-only pre-event finish-time features. No current fight statistics.
Round exposure counts are conditional on reaching that round, not causal fatigue.
"""
from collections import defaultdict
from itertools import groupby
import re
import numpy as np
import pandas as pd
from .historical_data import txt,bout
from .prefight_finish_resistance import ARCHIVE

def schedules(root=ARCHIVE):
    df=pd.read_csv(root/"ufc_fight_results.csv",low_memory=False)
    out={}
    for r in df.to_dict("records"):
        p=bout(r["BOUT"])
        fmt=txt(r["TIME FORMAT"])
        if not p or fmt not in ("3 Rnd (5-5-5)","5 Rnd (5-5-5-5-5)"):continue
        k=(txt(r["EVENT"]),*sorted(p))
        if k in out:raise ValueError("Duplicate scheduled bout")
        out[k]=int(fmt[0])*300
    return out

def eligible(r,s):
    return (s in (900,1500) and r["date"].year>=2001 and not r.get("round_format_mismatch")
            and 0<r["elapsed_seconds"]<=s and tuple(r["result"]) in (("W","L"),("L","W"))
            and (r["method"] in ("KO_TKO","SUB") or (r["method"]=="DEC" and r["elapsed_seconds"]==s)))

def snapshot(h):
    # Each row: number of bouts reaching round, KO win, SUB win, KO loss, SUB loss.
    # Weak fixed priors, shared by all folds; explicit risk-set exposure.
    n=h[:,0]
    return np.c_[np.log1p(n),(h[:,1:]+np.array([.35,.15,.35,.15]))/(n[:,None]+5)].ravel()

def build(records,schedule,*,query_date=None,query_bouts=()):
    hist=defaultdict(lambda:np.zeros((5,5),float));out={};audit={"eligible_prior_bouts":0,"excluded_prior_bouts":0}
    for day,batch in groupby(sorted(records,key=lambda r:(r["date"],r["event"],r["a"],r["b"])),key=lambda r:r["date"]):
        batch=list(batch)
        for r in batch:
            a,b=r["a"],r["b"];k=(day.isoformat(),r["event"],*sorted((a,b)))
            if k in out:raise ValueError("Duplicate bout")
            out[k]=(a,b,snapshot(hist[a]),snapshot(hist[b]))
        for r in batch:
            a,b=r["a"],r["b"];s=schedule.get((r["event"],*sorted((a,b))))
            if not eligible(r,s):
                audit["excluded_prior_bouts"]+=1;continue
            audit["eligible_prior_bouts"]+=1
            n=int(np.ceil(r["elapsed_seconds"]/300))
            for f,result in zip((a,b),r["result"],strict=True):
                h=hist[f];h[:n,0]+=1
                if r["method"]!="DEC":
                    i=1+int(r["method"]=="SUB")+2*int(result=="L")
                    h[n-1,i]+=1
    if query_bouts:
        from datetime import date
        if query_date is None or any(r["date"]>=date.fromisoformat(query_date) for r in records):raise ValueError("Query must follow historical records")
        seen=set()
        for a,b in query_bouts:
            if not a or not b or a==b or a in seen or b in seen:raise ValueError("Invalid query identities")
            seen.update((a,b))
            k=(query_date,"__PREFIGHT_QUERY_NO_RESULTS__",*sorted((a,b)))
            out[k]=(a,b,snapshot(hist[a]),snapshot(hist[b]))
    return out,audit

def features(f,lookup):
    k=(f["event_date"],f["event"],*sorted((f["fighter_a"],f["fighter_b"])))
    if f["feature_as_of_exclusive"]!=f["event_date"]:raise ValueError("Future feature")
    a,b,va,vb=lookup[k]
    if {a,b}!={f["fighter_a"],f["fighter_b"]}:raise ValueError("Identity mismatch")
    return np.r_[(va+vb)/2,np.abs(va-vb)]
