"""Strict prior-day UFC-only Elo and quality of historical opposition.
Research features, not official rankings or complete MMA experience.
"""
from collections import defaultdict,Counter
from itertools import groupby
import numpy as np
import pandas as pd
from wshlx_ufc.historical_data import normalize_events,txt,bout,outcome,method
METHODS=("KO_TKO","SUB","DEC")
FIELDS=("elo","rated_bouts","opp_elo_mean","opp_elo_recent5","opp_preexperienced_share",
        "win_opp_elo_mean","loss_opp_elo_mean","score_residual","recent5_score_residual",
        "strong_opp_bouts","strong_opp_score","strong_opp_residual",
        "ko_wins","sub_wins","dec_wins","ko_losses","sub_losses","dec_losses",
        "ko_win_opp_elo","sub_win_opp_elo","ko_loss_opp_elo","sub_loss_opp_elo")
def mean(x):
    return float(np.mean(x)) if len(x) else np.nan
def state():return {"elo":1500.,"history":[]}
def snapshot(s):
    h=s["history"];recent=h[-5:];strong=[r for r in h if r[0]>=1550 and r[1]>=3]
    groups={(res,m):[r[0] for r in h if r[2]==res and r[3]==m] for res in (1.,0.) for m in METHODS}
    v=[s["elo"],len(h),mean([r[0] for r in h]),mean([r[0] for r in recent]),mean([r[1]>0 for r in h]),
       mean([r[0] for r in h if r[2]==1]),mean([r[0] for r in h if r[2]==0]),
       mean([r[2]-r[4] for r in h]),mean([r[2]-r[4] for r in recent]),
       len(strong),mean([r[2] for r in strong]),mean([r[2]-r[4] for r in strong])]
    v.extend(len(groups[k]) for k in [(1.,m) for m in METHODS]+[(0.,m) for m in METHODS])
    v.extend(mean(groups[k]) for k in ((1.,"KO_TKO"),(1.,"SUB"),(0.,"KO_TKO"),(0.,"SUB")))
    assert len(v)==len(FIELDS)==22
    return dict(zip(FIELDS,v))
def records(t):
    days=normalize_events(t["events"]).set_index("event").date.to_dict();rows=[]
    for r in t["results"].to_dict("records"):
        ev,b=txt(r["EVENT"]),txt(r["BOUT"]);p=bout(b);res=outcome(r["OUTCOME"]);d=days.get(ev)
        if p is None or res is None or d is None or pd.isna(d) or d.year<2001:continue
        rows.append((d,ev,p[0],p[1],res,method(r["METHOD"])))
    return rows
def build(rows):
    hist=defaultdict(state);out=[];audit=Counter();seen=set()
    for d,batch in groupby(sorted(rows,key=lambda r:r[:4]),key=lambda r:r[0]):
        batch=list(batch);names={n for r in batch for n in r[2:4]}
        pre={n:(hist[n]["elo"],len(hist[n]["history"]),snapshot(hist[n])) for n in names}
        for day,ev,a,b,res,m in batch:
            key=(day,ev,*sorted((a,b)))
            if a==b or key in seen:raise ValueError("Duplicate bout "+str(key))
            seen.add(key)
            if set(res)=={"W","L"} and m in METHODS:
                for n,o in ((a,b),(b,a)):
                    own=pre[n][2];opp=pre[o][2]
                    out.append(dict(fight_id=f"{day.date()}::{ev}::{a}::{b}",fighter=n,date=day,
                        **{"oq_"+k:v for k,v in own.items()},**{"oq_opp_"+k:v for k,v in opp.items()},
                        oq_elo_gap=own["elo"]-opp["elo"]))
        for day,ev,a,b,res,m in batch:
            if any(n.casefold().strip()=="bruno silva" for n in (a,b)):
                audit["ambiguous_bouts_skipped"]+=1;continue
            if set(res)=={"W","L"} and m in METHODS:score=float(res[0]=="W")
            elif res==("D","D"):score=.5
            else:audit["unrated_outcomes"]+=1;continue
            ea,na,_=pre[a];eb,nb,_=pre[b];p=1/(1+10**((eb-ea)/400))
            delta=24*(score-p);hist[a]["elo"]+=delta;hist[b]["elo"]-=delta
            hist[a]["history"].append((eb,nb,score,m,p))
            hist[b]["history"].append((ea,na,1-score,m,1-p))
            audit["rated_bouts"]+=1;audit["draws"]+=int(score==.5)
            audit["both_preexperienced"]+=int(na>0 and nb>0)
    assert abs(sum(v["elo"]-1500 for v in hist.values()))<1e-6
    f=pd.DataFrame(out);assert not f.duplicated(["fight_id","fighter","date"]).any()
    return f,dict(audit),len(hist)
def synthetic():
    day=lambda x:pd.Timestamp(2020,1,x)
    r=[(day(1),"one","A","B",("W","L"),"KO_TKO"),(day(1),"two","A","C",("W","L"),"SUB"),(day(2),"three","A","D",("W","L"),"DEC"),(day(3),"four","A","D",("L","W"),"DEC")]
    f,_,_=build(r);g,_,_=build(r[::-1]);pd.testing.assert_frame_equal(f,g)
    a=f[(f.date==day(2))&(f.fighter=="A")].iloc[0]
    assert a.oq_elo==1524 and a.oq_rated_bouts==2 and a.oq_opp_elo_mean==1500 and a.oq_score_residual==.5
    changed=list(r);changed[0]=(day(1),"one","A","B",("L","W"),"KO_TKO")
    z,_,_=build(changed)
    pd.testing.assert_frame_equal(f[f.date==day(1)],z[z.date==day(1)])
    assert z[(z.date==day(2))&(z.fighter=="A")].iloc[0].oq_elo==1500
    # A new opponent does not retroactively inherit later ratings.
    assert a.oq_win_opp_elo_mean==1500
    return True
