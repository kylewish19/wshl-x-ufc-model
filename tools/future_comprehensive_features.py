"""Research-only future feature assembly using terminal, in-memory query rows.

Query labels are solely adapters for historical pre-bout snapshot builders.
They are never training data, never exported, never added to real results.
Only one future calendar day per invocation; strict history cutoff.
"""
import numpy as np
import pandas as pd
from wshlx_ufc.historical_data import normalize_events,normalize_fighters,txt,bout,col
from wshlx_ufc.historical_strict_day_shadow import build_strict_day_perspective_rows
from wshlx_ufc.opponent_grappling_shadow import build as grappling
from wshlx_ufc.round_progression_shadow import build as round_progression
from wshlx_ufc.career_progression_shadow import build as career
from wshlx_ufc.division_history_shadow import build as division,interactions
from wshlx_ufc.opponent_quality_shadow import records as quality_records,build as quality
from wshlx_ufc.conditional_rate_shadow import buckets
from audit_offseason_kd_head_exposure import build as knockdown
from extend_offseason_striking_matrix_v3 import records as striking_records,names,style,residual
from audit_offseason_baseline_reproducibility import order
from build_offseason_comprehensive_matrix import KEY,merge,METHODS
QUERY="__WSHLX_TERMINAL_QUERY_ONLY__"
KD_OWN=["measured_bouts","kd_for","head_for","sig_for","kd_against","head_against","sig_against","minutes","kd_per15","kd_absorbed_per15","kd_per100_sig","kd_absorbed_per100_sig","kd_per100_head","kd_absorbed_per100_head"]
def assemble(t,raw,day,matchups,blocks,cutoff,variant=0,history_replay=False):
    day=pd.Timestamp(day);cutoff=pd.Timestamp(cutoff)
    assert day==day.normalize() and cutoff<day
    assert variant in (0,1)
    days=normalize_events(t["events"])
    assert QUERY not in set(days.event)
    assert days.date.notna().all()
    assert days.date.max()<=cutoff,"Source includes dates beyond frozen cutoff"
    assert not t["results"].EVENT.map(txt).eq(QUERY).any()
    assert not t["stats"].EVENT.map(txt).eq(QUERY).any()
    profile_names=set(normalize_fighters(t["fighters"]).fighter)
    historical_names={n for v in t["results"].BOUT for n in (bout(v) or ())}
    seen=set();rr=[]
    for a,b,R,wc in matchups:
        assert a!=b and a not in seen and b not in seen
        assert all(isinstance(n,str) and n==txt(n) and "::" not in n and " vs. " not in n and n.casefold()!="bruno silva" for n in (a,b))
        assert a in profile_names and b in profile_names,"Unresolved exact profile name"
        assert R in (3,5) and isinstance(wc,str) and wc.strip()
        seen.update((a,b))
        rr.append({"EVENT":QUERY,"BOUT":a+" vs. "+b,"OUTCOME":"W/L" if variant==0 else "L/W","METHOD":"Decision - Unanimous" if variant==0 else "Submission","ROUND":R if variant==0 else 1,"TIME":"5:00" if variant==0 else "0:01","WEIGHTCLASS":wc,"TIME FORMAT":f"{R} Rnd ("+"-".join(["5"]*R)+")"})
    assert rr
    # Source tables stay unmodified. The placeholder event is terminal; snapshots
    # precede all updates on its date, and there are no query round statistics.
    events=pd.concat([t["events"],pd.DataFrame([{"EVENT":QUERY,"DATE":day.date().isoformat(),"LOCATION":"QUERY"}])],ignore_index=True)
    results=t["results"].copy()
    tf=col(results,"TIME_FORMAT","TIME FORMAT")
    assert tf is not None
    rows=pd.DataFrame(rr).rename(columns={"TIME FORMAT":tf})
    results=pd.concat([results,rows],ignore_index=True)
    ext={**t,"events":events,"results":results}
    all_core=build_strict_day_perspective_rows(events,results,t["stats"],t["fighters"])
    all_core=order(all_core[(all_core.date.dt.year>=2001)&all_core.fight_method.isin(METHODS)])
    f=all_core if history_replay else all_core[all_core.event==QUERY].reset_index(drop=True)
    def choose(z):
        return z if history_replay else z[z.date.eq(day)].reset_index(drop=True)
    core=blocks["core_numeric"]
    z=f[KEY+core].copy()
    g,_=grappling(events,results,t["stats"]);z=merge(z,choose(g))
    kd,_=knockdown(ext);kd=choose(kd)[KEY+KD_OWN].rename(columns={k:"kdexp_"+k for k in KD_OWN})
    other=f[KEY+["opponent"]].merge(kd,on=KEY,validate="one_to_one")
    other=other.drop(columns="fighter").rename(columns={"opponent":"fighter",**{"kdexp_"+k:"kdexp_opp_"+k for k in KD_OWN}})
    z=merge(z,merge(kd,other))
    r,_,_=round_progression(ext);z=merge(z,choose(r))
    rec=striking_records(ext);st,_=style.build(rec,raw);re,_=residual.build(rec,raw);sn,rn=names()
    out=[]
    for r in f.itertuples(index=False):
        key=(r.date.date().isoformat(),r.event,*sorted((r.fighter,r.opponent)))
        row=dict(fight_id=r.fight_id,fighter=r.fighter,date=r.date)
        for lookup,cols,prefix in ((st,sn,"ss_"),(re,rn,"sr_")):
            a0,b0,u,v=lookup[key];assert {a0,b0}=={r.fighter,r.opponent}
            if r.fighter==b0:u,v=v,u
            for arr,side in ((u,""),(v,"opp_")):
                arr=arr.copy()
                if arr[0]==0:arr[2:]=np.nan
                row.update({prefix+side+c:float(x) for c,x in zip(cols,arr)})
        out.append(row)
    z=merge(z,pd.DataFrame(out))
    g,_,_=quality(quality_records(ext));z=merge(z,choose(g))
    g,_,_,_=career(ext);z=merge(z,choose(g))
    g,*_=division(ext);z=merge(z,choose(g));z=pd.concat([z,interactions(z)],axis=1)
    cols=sum(blocks.values(),[])
    assert len(cols)==692 and set(z)==set(KEY+cols)
    z=z[KEY+cols]
    pd.testing.assert_frame_equal(z[KEY],f[KEY].reset_index(drop=True))
    assert not np.isinf(z[cols].to_numpy(float)).any()
    query=f.event.eq(QUERY).to_numpy()
    assert query.sum()==2*len(matchups)
    # No outcome labels reach inference. Buckets use pre-fight attributes only.
    bf=buckets(f.loc[query].reset_index(drop=True))
    q=z.loc[query].reset_index(drop=True)
    identities=f.loc[query,KEY+["opponent","event","scheduled_rounds"]].reset_index(drop=True)
    assert not any(k in q for k in ("win","fight_method","actual_joint_class"))
    assert (identities.groupby("fight_id").size()==2).all()
    audit=dict(query_fights=len(matchups),historical_fights=int((~query).sum()//2),zero_history_profiles=sorted(seen-historical_names),columns=len(cols))
    return q,bf,identities,audit,z.loc[~query].reset_index(drop=True) if history_replay else None
