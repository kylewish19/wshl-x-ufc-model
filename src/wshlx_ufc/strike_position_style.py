"""Past-only striking style exposure features; research, no outcome inputs."""
from collections import defaultdict
from itertools import groupby
from math import log1p,ceil
import re
import numpy as np
import pandas as pd
from .historical_data import txt,bout
from .round_method_v10 import strict_pair,strict_count
CATS=("HEAD","BODY","LEG","DISTANCE","CLINCH","GROUND")
PAIRS=("SIG.STR.","TOTAL STR.",*CATS)
N=30
# Original legacy source conflates these names. Never add that ambiguous history.
AMBIGUOUS={"bruno silva"}
def parse_rows(path):
    df=pd.read_csv(path,low_memory=False)
    rev=[k for k in ("REV.","REV") if k in df.columns]
    if len(rev)!=1 or not set(PAIRS)<=set(df.columns):raise ValueError("Missing source fields")
    rows=defaultdict(list)
    for x in df.to_dict("records"):
        p=bout(x["BOUT"]);n=txt(x["FIGHTER"])
        if not p or n not in p:continue
        m=re.fullmatch(r"(?:Round\s*)?(\d+)",txt(x["ROUND"]),re.I)
        if not m:continue
        z={k:strict_pair(x[k]) for k in PAIRS};z["rev"]=strict_count(x[rev[0]])
        rows[(txt(x["EVENT"]),*sorted(p),n)].append((int(m[1]),z))
    return rows
def total(rows,n):
    if sorted(i for i,_ in rows)!=list(range(1,n+1)):return None
    out=np.zeros(14)
    for _,z in rows:
        if any(z[k] is None for k in (*PAIRS,"rev")):return None
        sig=z["SIG.STR."];tot=z["TOTAL STR."]
        if any(t<s for t,s in zip(tot,sig)):return None
        for group in (CATS[:3],CATS[3:]):
            if tuple(sum(z[k][i] for k in group) for i in (0,1))!=sig:return None
        out+=np.r_[[v for k in CATS for v in z[k]],tot[0]-sig[0],z["rev"]]
    return out
def snapshot(hist):
    if not hist:return np.zeros(N)
    sec=sum(z[0] for z in hist)
    own=sum((z[1] for z in hist),np.zeros(14))
    opp=sum((z[2] for z in hist),np.zeros(14))
    v=[log1p(len(hist)),log1p(sec/900)]
    for i in range(0,12,2):
        for z in (own,opp):
            # Explicit shrinkage: 15 minutes additional exposure and 10 attempts
            # for accuracy, centered at 0.5. No fabricated raw observations.
            v.extend((log1p(900*z[i+1]/(sec+900)),(z[i]+5)/(z[i+1]+10)))
    for i in (12,13):
        for z in (own,opp):v.append(log1p(900*z[i]/(sec+900)))
    a=np.asarray(v,float)
    if a.shape!=(N,) or not np.isfinite(a).all():raise ValueError("Invalid style vector")
    return a
def build(records,rows,*,query_date=None,query_bouts=()):
    history=defaultdict(list);out={};covered=ambiguous=0
    for day,batch in groupby(sorted(records,key=lambda r:(r["date"],r["event"],r["a"],r["b"])),key=lambda r:r["date"]):
        updates=[]
        for r in batch:
            a,b=r["a"],r["b"];key=(r["event"],*sorted((a,b)));k=(day.isoformat(),*key)
            if k in out:raise ValueError("Duplicate fight")
            out[k]=(a,b,snapshot(history[a]),snapshot(history[b]))
            if any(x.casefold().strip() in AMBIGUOUS for x in (a,b)):
                ambiguous+=1;continue
            sec=r["elapsed_seconds"]
            if day.year<2001 or r.get("round_format_mismatch") or not 0<sec<=1500:continue
            n=ceil(sec/300)
            u,v=(total(rows.get((*key,f),[]),n) for f in (a,b))
            if u is None or v is None:continue
            updates.append((a,b,sec,u,v));covered+=1
        for a,b,sec,u,v in updates:
            history[a].append((sec,u,v));history[b].append((sec,v,u))
    if query_bouts:
        from datetime import date
        if query_date is None or any(r["date"]>=date.fromisoformat(query_date) for r in records):raise ValueError("Query must follow historical records")
        seen=set()
        for a,b in query_bouts:
            if not a or not b or a==b or a in seen or b in seen:raise ValueError("Invalid query identities")
            seen.update((a,b))
            k=(query_date,"__PREFIGHT_QUERY_NO_RESULTS__",*sorted((a,b)))
            out[k]=(a,b,snapshot(history[a]),snapshot(history[b]))
    return out,dict(paired_style_bouts=covered,ambiguous_bouts_excluded=ambiguous,features_per_fighter=N,same_day_excluded=True)
