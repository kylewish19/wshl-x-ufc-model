"""Strict prior-day same-division performance and division change indicators.
Research only: class labels do not measure actual weigh-in weight or weight cut.
"""
from collections import defaultdict,Counter
from itertools import groupby
import re
import numpy as np
import pandas as pd
from wshlx_ufc.historical_data import normalize_events,txt,bout,outcome,method,col
from wshlx_ufc.opponent_grappling_shadow import integer,seconds
from wshlx_ufc.career_progression_shadow import parse,measured,standard_format,window,METRICS,METHODS
CLASSES=("men_fly","men_bantam","men_feather","men_light","men_welter","men_middle","men_lightheavy","men_heavy",
         "women_straw","women_fly","women_bantam","women_feather")
MEN=dict(zip(("flyweight","bantamweight","featherweight","lightweight","welterweight","middleweight","light heavyweight","heavyweight"),CLASSES[:8]))
WOMEN=dict(zip(("strawweight","flyweight","bantamweight","featherweight"),CLASSES[8:]))
FIELDS=("rated_bouts","measured_bouts","measured_minutes",*(("control_against_share" if m=="opp_control_share" else m) for m in METRICS),"other_division_bouts","known_divisions","last_division_same","days_since_same")
GAPS=("age_diff","reach_diff","td_per15_diff","kd_per15_diff")
assert len(FIELDS)==23
assert len(set(["dv_"+k for k in FIELDS]+["dv_opp_"+k for k in FIELDS]))==46
def division(s):
    s=txt(s).casefold().replace("’","'")
    raw=s
    s=re.sub(r"^ufc\s+(?:interim\s+)?","",s)
    s=re.sub(r"\s+(?:(?:interim\s+)?title\s+)?bout$","",s)
    if s.startswith("women's ") and s[len("women's "):] in WOMEN:
        return WOMEN[s[len("women's "):]]
    if s in MEN:return MEN[s]
    # Only explicitly written divisions at the end of known tournament label families.
    m=re.fullmatch(r"(?:ultimate fighter|road to ufc|tuf nations)\s+.+?\s+((?:women's )?(?:light heavyweight|strawweight|flyweight|bantamweight|featherweight|lightweight|welterweight|middleweight|heavyweight))\s+tournament\s+title\s*bout",raw)
    if not m:return None
    k=m[1]
    return WOMEN.get(k[len("women's "):]) if k.startswith("women's ") else MEN.get(k)
def snapshot(h,c,d):
    known=len(h)
    if c is None:
        return dict(zip(FIELDS,[np.nan]*20+[known,np.nan,np.nan]))
    here=h.get(c,[])
    last=max((r[0] for seq in h.values() for r in seq),default=None)
    lastclasses={k for k,seq in h.items() if seq and seq[-1][0]==last}
    lastsame=float(c in lastclasses) if len(lastclasses)==1 else np.nan
    days=(d-here[-1][0]).days if here else np.nan
    return dict(zip(FIELDS,[*window(here),sum(len(seq) for k,seq in h.items() if k!=c),known,lastsame,days],strict=True))
def build_rows(rows):
    h=defaultdict(lambda:defaultdict(list));out=[];audit=Counter();classes=Counter();seen=set()
    for d,batch in groupby(sorted(rows,key=lambda r:r[:4]),key=lambda r:r[0]):
        batch=list(batch)
        for day,e,a,b,res,m,c,z in batch:
            k=(day,e,*sorted((a,b)));assert k not in seen and a!=b,k;seen.add(k)
            if set(res)=={"W","L"} and m in METHODS:
                classes[c or "unknown"]+=1
                for n,o in ((a,b),(b,a)):
                    u=snapshot(h[n],c,d);v=snapshot(h[o],c,d)
                    out.append(dict(fight_id=f"{d.date()}::{e}::{a}::{b}",fighter=n,date=d,
                      **{"dv_"+k:x for k,x in u.items()},**{"dv_opp_"+k:x for k,x in v.items()},
                      **{"dv_class_"+k:int(c==k) for k in CLASSES},dv_class_unknown=int(c is None)))
        for day,e,a,b,res,m,c,z in batch:
            if c is None:audit["unknown_division_skipped"]+=1;continue
            if any(n.casefold().strip()=="bruno silva" for n in (a,b)):audit["ambiguous_bouts_skipped"]+=1;continue
            if set(res)=={"W","L"} and m in METHODS:score=float(res[0]=="W")
            elif res==("D","D"):score=.5
            else:audit["unrated_bouts_skipped"]+=1;continue
            minutes,u,v=z if z is not None else (0.,None,None)
            h[a][c].append((d,score,m,minutes,u,v));h[b][c].append((d,1-score,m,minutes,v,u))
            audit["rated_bouts"]+=1;audit["measured_bouts" if z is not None else "unmeasured_bouts"]+=1
    f=pd.DataFrame(out);assert not f.duplicated(["fight_id","fighter","date"]).any()
    return f,dict(audit),dict(classes)
def build(t):
    days=normalize_events(t["events"]).set_index("event").date.to_dict()
    raw,dupes=parse(t["stats"]);rows=[];unknown=Counter()
    for r in t["results"].to_dict("records"):
        e,b=txt(r["EVENT"]),txt(r["BOUT"]);p=bout(b);res=outcome(r["OUTCOME"]);d=days.get(e)
        if p is None or res is None or d is None or pd.isna(d) or d.year<2001:continue
        c=division(r["WEIGHTCLASS"])
        if c is None:unknown[txt(r["WEIGHTCLASS"])]+=1
        sched=standard_format(r.get("TIME FORMAT",r.get("TIME_FORMAT","")))
        z=measured(raw,e,b,*p,integer(r["ROUND"]),seconds(r["TIME"]),sched)
        rows.append((d,e,*p,res,method(r["METHOD"]),c,z))
    f,a,k=build_rows(rows);return f,a,k,dupes,dict(unknown)
def interactions(f):
    z={}
    for c in CLASSES:
        mask=f["dv_class_"+c].to_numpy()==1
        for g in GAPS:z["dv_x_"+c+"_"+g]=np.where(mask,f[g].to_numpy(float),0.)
    return pd.DataFrame(z,index=f.index)
def synthetic():
    assert division("UFC Women's Flyweight Title Bout")=="women_fly"
    assert division("Flyweight Bout")=="men_fly"
    assert division("Light Heavyweight Bout")=="men_lightheavy"
    assert division("Catch Weight Bout") is None and division("Openweight Bout") is None
    assert division("UFC Interim Heavyweight Title Bout")=="men_heavy"
    assert division("Ultimate Fighter 33 Welterweight Tournament Title Bout")=="men_welter"
    assert division("Road to UFC 3 Women\'s Strawweight Tournament TitleBout")=="women_straw"
    assert division("TUF Nations Canada vs. Australia Middleweight Tournament Title Bout")=="men_middle"
    assert division("UFC BMF Title Bout") is None
    d=lambda n:pd.Timestamp("2020-01-01")+pd.Timedelta(days=n)
    rows=[(d(0),"one","A","B",("W","L"),"SUB","men_light",None),
          (d(1),"two","A","C",("W","L"),"KO_TKO","men_welter",None),
          (d(1),"three","A","D",("W","L"),"DEC","men_light",None),
          (d(2),"four","A","E",("L","W"),"DEC","men_welter",None),
          (d(3),"five","A","F",("W","L"),"DEC",None,None)]
    f,_,_=build_rows(rows);g,_,_=build_rows(rows[::-1]);pd.testing.assert_frame_equal(f,g)
    assert len(f.columns)==3+46+13 and f.columns.is_unique
    assert "dv_control_against_share" in f and "dv_opp_control_share" in f and "dv_opp_control_against_share" in f
    a=f[(f.fighter=="A")&(f.date==d(2))].iloc[0]
    assert a.dv_rated_bouts==1 and a.dv_other_division_bouts==2 and a.dv_known_divisions==2
    assert pd.isna(a.dv_last_division_same) and a.dv_days_since_same==1
    q=f[(f.fighter=="A")&(f.date==d(3))].iloc[0]
    assert q.dv_class_unknown==1 and pd.isna(q.dv_rated_bouts) and q.dv_known_divisions==2
    changed=list(rows);changed[1]=(d(1),"two","A","C",("L","W"),"KO_TKO","men_welter",None)
    z,_,_=build_rows(changed);pd.testing.assert_frame_equal(f[f.date<=d(1)],z[z.date<=d(1)])
    assert not f[f.date>d(1)].equals(z[z.date>d(1)])
    changed[1]=(d(1),"two","A","C",("W","L"),"KO_TKO","men_light",None)
    z,_,_=build_rows(changed)
    same=f.fight_id.str.contains("::three::")
    pd.testing.assert_frame_equal(f[same],z[same])
    assert not f[f.date>d(1)].equals(z[z.date>d(1)])
    for k in GAPS:f[k]=np.nan
    x=interactions(f)
    assert x.shape==(len(f),48)
    assert np.isnan(x.loc[f.dv_class_men_light==1,"dv_x_men_light_age_diff"]).all()
    assert (x.loc[f.dv_class_men_light==0,"dv_x_men_light_age_diff"]==0).all()
    return True
