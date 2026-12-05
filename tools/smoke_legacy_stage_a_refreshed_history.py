"""Legacy Stage A inference candidate, synthetic integration ONLY.

Uses the exact Qatar model binaries and pooling weights, not Nov25 refits.
Corrected Nov21 feature history is an explicit input-policy change, not a
claim of prediction parity or production promotion. No publication CLI.
"""
from pathlib import Path
import hashlib,json,tempfile
import joblib
import numpy as np
import pandas as pd
import rebuild_v027 as rb
from run_refreshed_three_view_card import prepare,batch_historical,source,FILES
from refit_reference_identity_corrected import summarize
from wshlx_ufc.models import joint_outcome_probabilities,fighter_double_chance
from wshlx_ufc.nonperformance import activity_dates_from_raw,apply_activity_recency
from wshlx_ufc.selection_policy import evidence_adjusted_confidence
from wshlx_ufc.simulation import simulate_joint_outcomes
from wshlx_ufc.stage_a_assembly import assemble_row
from wshlx_ufc.unified_ensemble import binary_logit_pool,multiclass_log_pool,blend_hazards,markets_from_hazards

ROOT=Path(__file__).resolve().parents[1]
M=("KO","SUB","DEC")
KEYS=tuple(f"{s}_{m}" for s in "AB" for m in M)
ARTIFACTS={
 "reference":("artifacts/v027_reconstruction/winner_reconstruction.joblib","98fd76a0f26a92926d9f37c522560a31b2ef6aa3"),
 "shadow_winner":("artifacts/ufcvegas124_post_event_shadow/winner_shadow_through_2026-11-07.joblib","9aab53e3769ae763d78fb6125685a99576fdd851"),
 "method":("artifacts/ufcvegas124_post_event_shadow/method_baseline_shadow_through_2026-11-07.joblib","e1613db2e681d13e01f4b6ef79e2a5f0b3f22224"),
 "calibrator":("artifacts/ufcvegas124_post_event_shadow/method_calibrator_shadow_through_2026-11-07.joblib","405ff31ea7acc7a9ca067a4dd59036a75402b290"),
 "residual":("artifacts/ufcvegas124_post_event_shadow/method_residual_shadow_through_2026-11-07.joblib","b2df608bd1fb06574ca4855bf12b2f9286d248d9"),
 "timing":("artifacts/ufcvegas124_post_event_shadow/timing_30s_shadow_through_2026-11-07.joblib","e1af1ec41a2f89522619fca9e6d999a1cc4754ab"),
 "historical_winner":("artifacts/ufcvegas124_post_event_historical/historical_conditional_shadow_trained_through_2026-11-07.joblib","c7592c0e7802a9eab54c43eb654c5fd9521300b2"),
 "historical_method":("artifacts/historical_conditional_through_2026-10-17/historical_method_model.joblib","ca10ed36d5075075ec36b769a8e5f8dee75dda4e"),
 "historical_timing":("artifacts/historical_conditional_through_2026-10-17/historical_timing_model.joblib","04503a54d665c069c6069dec99a4443e0e2d0f22"),
}
def checked(path,digest):
    p=ROOT/path
    b=p.read_bytes()
    if hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()!=digest:
        raise ValueError("Unregistered legacy artifact: "+path)
    return p

def models():
    out={k:joblib.load(checked(*v)) for k,v in ARTIFACTS.items()}
    assert out["calibrator"].is_fitted_
    oof=json.loads(checked("data/unified/oof_global_unified_shadow.json","c22c068ace74d0ad9b5e09ecbe232556b76ba89f").read_bytes())
    assert tuple(oof[k]["weight_current"] for k in ("winner","method","timing"))==(.3,.375,.75)
    return out

def timing_sim_legacy(h,seconds,seed,*,exact):
    h=np.clip(np.asarray(h,float),0,1)
    assert len(h)==seconds//30 and np.isfinite(h).all()
    rng=np.random.default_rng(seed)
    bins=np.full(10000,len(h),dtype=int)
    for i in range(10000):
        for j,p in enumerate(h):
            if rng.random()<p:
                bins[i]=j;break
    finish=bins<len(h)
    duration=np.minimum((bins+1)*30,seconds)
    out={"GTD_YES":float(np.mean(~finish))}
    out["GTD_NO"]=1-out["GTD_YES"]
    for r in range(1,seconds//300+1):
        k=r-.5;p=float(np.mean(duration>k*300))
        out[f"OVER_{k}"]=p;out[f"UNDER_{k}"]=1-p
        if r>1:
            p=float(np.mean(duration>(r-1)*300))
            out[f"ROUND_{r}_STARTS_YES"]=p;out[f"ROUND_{r}_STARTS_NO"]=1-p
        if exact:out[f"FINISH_ROUND_{r}"]=float(np.mean(finish & (duration>(r-1)*300)&(duration<=r*300)))
    return out

def infer_row(i,x,day,history,static,activity,mods,hist,seed=120526):
    aa,bb=x["names"];wc=x["weight_class"];seconds=x["rounds"]*300
    a,b=(summarize(n,history,static,day) for n in (aa,bb))
    for n,d in ((aa,a),(bb,b)):apply_activity_recency(d,n,day,activity)
    wf=rb.winner_features(a,b,wc,seconds)
    wx=pd.DataFrame([wf],columns=rb.WINNER_FEATURES)
    p=float(mods["reference"].predict_proba(wx)[0,0])
    pn=float(mods["shadow_winner"].predict_proba(wx)[0,0])
    base=[];cal=[];res=[]
    for own,opp in ((a,b),(b,a)):
        mx=pd.DataFrame([rb.method_features(own,opp,wc,seconds)],columns=rb.METHOD_BASE_FEATURES)
        d={m:float(mods["method"].predict_proba(mx).iloc[0][m]) for m in M}
        kw={"baseline_"+m.lower():[d[m]] for m in M}
        base.append(d)
        cal.append({m:float(v) for m,v in mods["calibrator"].predict_proba(**kw).iloc[0].items()})
        rx=pd.DataFrame([rb.residual_features(own,opp)],columns=list(rb.V027_FEATURES))
        res.append({m:float(v) for m,v in mods["residual"].predict_proba(rx,**kw).iloc[0].items()})
    j=joint_outcome_probabilities(p,*cal)
    tm=mods["timing"];assert tm.bin_seconds==30
    tx=pd.Series(wf).reindex(tm.base_feature_names_)
    hz=tm._hazards_for_one(tx,seconds)
    ct={k:float(v) for k,v in tm.market_probabilities(tx,seconds).items()}
    cs=timing_sim_legacy(hz,seconds,seed+100+i,exact=False)
    ph=hist["winner_p_a"];hj=hist["joint_method"]
    pu=float(binary_logit_pool([p],[ph],.3)[0])
    uj=dict(zip(KEYS,map(float,multiclass_log_pool([[j[k] for k in KEYS]],[[hj[k] for k in KEYS]],.375)[0])))
    uh=blend_hazards(hz,hist["hazards_30s"],.75,current_bin_seconds=30,historical_bin_seconds=30,output_bin_seconds=30)
    def pick(v):return aa if v>=.5 else bb
    e={}
    for side,d in (("a",a),("b",b)):
        e[side+"_prior_ufc_bouts"]=int(d["prior_bouts"])
        for k,src in (("days_since_last","days_since_last"),("age","age_years"),("reach","reach_inches")):
            v=d[src];e[side+"_"+k]=float(v) if np.isfinite(v) else None
    na,nb=e["a_prior_ufc_bouts"],e["b_prior_ufc_bouts"]
    row=dict(fight_no=i,a=aa,b=bb,weight_class=wc,scheduled_seconds=seconds,
        winner_reference_p_a=p,winner_reference_pick=pick(p),winner_v033_p_a=pn,winner_v033_pick=pick(pn),
        evidence_density=e,sparse_ufc_evidence=min(na,nb)<2,
        evidence_adjusted_confidence_10=evidence_adjusted_confidence(10*max(p,1-p),na,nb),
        joint_calibrated=j,joint_calibrated_sim_10000=simulate_joint_outcomes(j,trials=10000,seed=seed+i),
        joint_baseline=joint_outcome_probabilities(p,*base),joint_residual=joint_outcome_probabilities(p,*res),
        double_chance_calibrated=fighter_double_chance(j),timing_v033_direct=ct,timing_v033_sim_10000=cs)
    for s,k in enumerate("ab"):
        for label,ds in (("baseline",base),("calibrated",cal),("residual",res)):
            row[f"method_if_{k}_wins_{label}"]=ds[s]
    row["historical_shadow"]=dict(winner_p_a=ph,winner_pick=pick(ph),joint_method=hj,double_chance=fighter_double_chance(hj),timing_direct=markets_from_hazards(hist["hazards_30s"],seconds,bin_seconds=30))
    row["oof_unified_shadow"]=dict(winner_p_a=pu,winner_pick=pick(pu),joint_method=uj,double_chance=fighter_double_chance(uj),timing_direct=markets_from_hazards(uh,seconds,bin_seconds=30),joint_sim_10000=simulate_joint_outcomes(uj,trials=10000,seed=seed+500+i),timing_sim_10000=timing_sim_legacy(uh,seconds,seed+1000+i,exact=True))
    return row

def main():
    # No actual event arguments, no files containing forecasts written.
    import sys
    if sys.argv[1:]:raise ValueError("Synthetic validation only")
    mods=models();t=source();fights,static,history,coverage=prepare(t)
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)
        for k,v in FILES.items():t[k].to_csv(path/v,index=False)
        activity=activity_dates_from_raw(path)
    assert max(activity.values())<=pd.Timestamp("2026-11-21",tz="UTC")
    day=pd.Timestamp("2026-12-05",tz="UTC")
    fixtures=[];used=set()
    for f in fights.iloc[::-1].itertuples(index=False):
        ns=(f.fighter_a,f.fighter_b);ks={rb.norm_name(n) for n in ns}
        if len(ks)!=2 or ks&used or not all(k in static for k in ks):continue
        fixtures.append((ns,f.weight_class));used.update(ks)
        if len(fixtures)==14:break
    assert len(fixtures)==14
    rows=[dict(names=(z[0][0],fixtures[(i+1)%14][0][1]),rounds=5 if i==0 else 3,weight_class=z[1].replace("Title ","")) for i,z in enumerate(fixtures)]
    # Never evaluate a historical matchup from the selected source fixture.
    old={frozenset(z[0]) for z in fixtures}
    assert all(frozenset(x["names"]) not in old for x in rows)
    hv=batch_historical(t,rows,day,{k:mods["historical_"+k] for k in ("winner","method","timing")})
    for i,(x,h) in enumerate(zip(rows,hv,strict=True),1):
        row=infer_row(i,x,day,history,static,activity,mods,h)
        assembled=assemble_row(row,provisional=True,research_reason="SYNTHETIC TEST ONLY")
        json.dumps(assembled,allow_nan=False)
        assert assembled["stage_a_posture"]=="PASS" and assembled["bet_authorized"] is False
        assert assembled["official_reference_probability_a"]==row["winner_reference_p_a"]
        assert abs(sum(assembled["timing_current"]["exact_finish_round_from_sim_10000"].values())-1)<1e-8
    print(json.dumps(dict(legacy_artifacts_verified=len(ARTIFACTS),fictional_fights=len(rows),core_views=len(rows)*3,assembled_rows=len(rows),simulation_trials=10000,history_coverage=coverage,target_reversal_checked=True,real_forecasts=0,production_migrated=False)))
if __name__=="__main__":main()
