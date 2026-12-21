"""Past-only round exposure submission features, research only.

Distinguish nonterminal and terminal rounds (including partial rounds).
Terminal statistics are influenced by informative stopping; these are prior
descriptive associations, not causal escape or opportunity measurements.
"""
from collections import defaultdict
from itertools import groupby
import math
import numpy as np

# Per fighter: each phase, offense/defense, observed exposure and attempts.
# Include terminal partial and full together; audit source keeps them separate.
N=16

def fresh():
    return np.zeros((2,2,4),float) # phase, role, [seconds, observed rounds, attempts, positive rounds]

def vector(s):
    out=[]
    for phase in range(2):
        for role in range(2):
            sec,n,att,pos=s[phase,role]
            out.extend((math.log1p(sec/300),math.log1p(n),
                        (att+.5)/(sec/900+1), (pos+1)/(n+5)))
    return np.array(out,float)

def build(records,rounds):
    history=defaultdict(fresh);out={};covered=0;partial=0;missing=0
    for day,batch in groupby(sorted(records,key=lambda r:(r["date"],r["event"],r["a"],r["b"])),key=lambda r:r["date"]):
        rows=list(batch)
        for r in rows:
            a,b=r["a"],r["b"];key=(day.isoformat(),r["event"],*sorted((a,b)))
            if a==b or key in out:raise ValueError("Duplicate bout identity")
            out[key]=(a,b,vector(history[a]),vector(history[b]))
        for r in rows:
            elapsed=r["elapsed_seconds"]
            if day.year<2001 or r.get("round_format_mismatch") or not 0<elapsed<=1500:continue
            a,b=r["a"],r["b"];key=(r["event"],*sorted((a,b)))
            n=math.ceil(elapsed/300)
            for rnd in range(1,n+1):
                sec=min(300,elapsed-(rnd-1)*300)
                aa=rounds.get((key,a,rnd));bb=rounds.get((key,b,rnd))
                if aa is None or bb is None:
                    missing+=2;continue
                phase=int(rnd==n)
                for own,other,obs in ((a,b,aa),(b,a,bb)):
                    att=obs["sub"]
                    if att is None:
                        missing+=1;continue
                    if att<0 or not math.isfinite(att):raise ValueError("Bad attempt count")
                    delta=np.array([sec,1,att,int(att>0)])
                    history[own][phase,0]+=delta
                    history[other][phase,1]+=delta
                    covered+=1;partial+=int(sec<300)
    return out,dict(observed_fighter_rounds=covered,partial_observed_fighter_rounds=partial,missing_fighter_rounds=missing,same_day_frozen=True)

def features(f,side,lookup):
    if f["feature_as_of_exclusive"]!=f["event_date"]:raise ValueError("Not as-of")
    key=(f["event_date"],f["event"],*sorted((f["fighter_a"],f["fighter_b"])))
    a,b,va,vb=lookup[key]
    who=f["fighter_"+side]
    if who==a:return np.r_[va,vb]
    if who==b:return np.r_[vb,va]
    raise ValueError("Identity mismatch")

def self_test():
    from datetime import date
    def row(d,e,b):
        return dict(date=date(2025,1,d),event=e,a="A",b=b,elapsed_seconds=350)
    r=[row(1,"first","B"),row(1,"same","C"),row(2,"later","D")]
    k=("first","A","B")
    rounds={(k,"A",1):{"sub":0},(k,"B",1):{"sub":None},(k,"A",2):{"sub":1},(k,"B",2):{"sub":0}}
    out,c=build(r,rounds)
    assert np.array_equal(out[("2025-01-01","first","A","B")][2],out[("2025-01-01","same","A","C")][2])
    after=out[("2025-01-02","later","A","D")][2]
    assert after[0]>0 and after[4]==0 and after[8]>0 and after[12]>0
    assert c["observed_fighter_rounds"]==3 and c["partial_observed_fighter_rounds"]==2
    assert np.isclose(after[10],1.5/(50/900+1))
