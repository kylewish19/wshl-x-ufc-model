"""Earlier-opponent-adjusted striking accuracy and attempt-volume residuals.

Different from V11 binary KD/SUB/access residuals: actual measured attempts
and landed counts by six striking categories, with time and attempt exposure.
No causal or damage claim. Freeze every calendar day's opponent baselines.
"""
from collections import defaultdict
from itertools import groupby
from math import ceil,log1p
import numpy as np
from .strike_position_style import total,AMBIGUOUS
N=38
def fresh():
    return dict(n=0,sec=0.,raw=np.zeros((2,6,2)),adj_n=0,adj_sec=0.,
                volume=np.zeros((2,6)),accuracy=np.zeros((2,6)),attempts=np.zeros((2,6)))
def vector(s):
    # Missing history is explicit in n/seconds/attempt exposure, not a measured zero.
    z=np.r_[log1p(s["adj_n"]),log1p(s["adj_sec"]/900),
            (900*s["volume"]/(s["adj_sec"]+900)).ravel(),
            (s["accuracy"]/(s["attempts"]+10)).ravel(),
            np.log1p(s["attempts"]).ravel()]
    if z.shape!=(N,) or not np.isfinite(z).all():raise ValueError("Residual vector")
    return z
def frozen(s):
    # Only prior measured fights. No baseline exists for a true debutant.
    if s["n"]==0:return None
    a=s["raw"][:,:,1];l=s["raw"][:,:,0]
    return 900*a/(s["sec"]+900),(l+5)/(a+10)
def update(s,own,opp,sec,rival):
    raw=np.stack((own[:12].reshape(6,2),opp[:12].reshape(6,2)))
    if rival is not None:
        pace,acc=rival
        # Fighter offense compared with rival's historic conceded attacks,
        # fighter defense compared with rival's historic delivered attacks.
        a=raw[:,:,1];l=raw[:,:,0]
        s["volume"]+=a-pace[::-1]*sec/900
        s["accuracy"]+=l-a*acc[::-1]
        s["attempts"]+=a;s["adj_n"]+=1;s["adj_sec"]+=sec
    s["n"]+=1;s["sec"]+=sec;s["raw"]+=raw
def build(records,rows):
    hist=defaultdict(fresh);out={};coverage=0;adjusted=0;ambiguous=0
    for day,batch in groupby(sorted(records,key=lambda r:(r["date"],r["event"],r["a"],r["b"])),key=lambda r:r["date"]):
        batch=list(batch);names={r[k] for r in batch for k in ("a","b")}
        pre={n:frozen(hist[n]) for n in names}
        vec={n:vector(hist[n]) for n in names};updates=[]
        for r in batch:
            a,b=r["a"],r["b"];key=(r["event"],*sorted((a,b)));k=(day.isoformat(),*key)
            if a==b or k in out:raise ValueError("Duplicate identity")
            out[k]=(a,b,vec[a].copy(),vec[b].copy())
            if any(x.casefold().strip() in AMBIGUOUS for x in (a,b)):
                ambiguous+=1;continue
            sec=r["elapsed_seconds"]
            if day.year<2001 or r.get("round_format_mismatch") or not 0<sec<=1500:continue
            u,v=(total(rows.get((*key,f),[]),ceil(sec/300)) for f in (a,b))
            if u is None or v is None:continue
            updates.append((a,b,sec,u,v));coverage+=1
        for a,b,sec,u,v in updates:
            update(hist[a],u,v,sec,pre[b]);update(hist[b],v,u,sec,pre[a])
            adjusted+=int(pre[a] is not None)+int(pre[b] is not None)
    return out,dict(paired_measured_bouts=coverage,adjusted_fighter_bouts=adjusted,
                    ambiguous_bouts_excluded=ambiguous,features_per_fighter=N,
                    same_day_frozen=True,unknown_opponent_baseline_skipped=True)
