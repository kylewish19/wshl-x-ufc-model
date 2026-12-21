"""Replay frozen historical features and test future-query inference, no real picks."""
import argparse,json
from pathlib import Path
import joblib,numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
from benchmark_offseason_nested_architecture import ROOT,sha,read,csv
from refit_ufc335_research_heads import load
from refit_2027_comprehensive_shadow import verified,encode_tables,inputs,component
from benchmark_offseason_comprehensive_timing import predict_time,market_specs
from benchmark_offseason_winner_method_timing_coherence import coherent
from benchmark_offseason_chronological_ensemble import pool
from future_comprehensive_features import assemble
from extend_offseason_striking_matrix_v3 import style,FILES
from audit_offseason_baseline_reproducibility import matrix,digest
from wshlx_ufc.historical_data import normalize_fighters,bout,txt
def main():
    ap=argparse.ArgumentParser()
    for k in ("dataset","matrix","refit","output"):ap.add_argument("--"+k,type=Path,required=True)
    a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    ref=verified(a.refit,"reports/model_health/2026-12-18_COMPREHENSIVE_REFIT_VERIFIED.json")
    for k,v in ref["files"].items():assert sha(a.refit/k)==v
    m=verified(a.matrix,"reports/model_health/2026-12-17_DIVISION_HISTORY_LABEL_REVISION_VERIFIED.json")
    for k,v in m["files"].items():assert sha(a.matrix/k)==v
    t,_=load(a.dataset,ref["dataset_manifest_sha256"])
    raw=style.parse_rows(a.dataset/FILES["stats"])
    archived=csv(a.matrix/"features.csv")
    cols=sum(m["blocks"].values(),[])
    assert digest(matrix(archived,cols))==m["feature_matrix_sha256"]
    lab=csv(a.matrix/"labels.csv")
    f=archived.merge(lab,on=["fight_id","fighter","date"],validate="one_to_one")
    known=set(normalize_fighters(t["fighters"]).fighter)
    used=set();matchups=[]
    for R in (3,5):
        for r in f.loc[f.scheduled_rounds==R].iloc[::-1].itertuples(index=False):
            if {r.fighter,r.opponent}&used or not {r.fighter,r.opponent}<=known or any(n.casefold()=="bruno silva" for n in (r.fighter,r.opponent)):continue
            # Explicitly hypothetical division, not a scheduled card or fighter claim.
            matchups.append((r.fighter,r.opponent,R,"Lightweight Bout"));used.update((r.fighter,r.opponent));break
    hist={n for v in t["results"].BOUT for n in (bout(v) or ())}
    debut=sorted(n for n in known-hist-used if n and n==txt(n) and "::" not in n and " vs. " not in n and n.casefold()!="bruno silva")
    if len(debut)>=2:matchups.append((debut[0],debut[1],3,"Lightweight Bout"))
    assert len(matchups)>=2
    day="2027-01-01";cutoff=ref["history_through"]
    with threadpool_limits(limits=1):
        q,b,ids,audit,replay=assemble(t,raw,day,matchups,m["blocks"],cutoff,history_replay=True)
        pd.testing.assert_frame_equal(archived[["fight_id","fighter","date"]],replay[["fight_id","fighter","date"]])
        np.testing.assert_allclose(matrix(archived,cols),matrix(replay,cols),rtol=1e-12,atol=1e-12,equal_nan=True)
        q2,b2,ids2,_,_=assemble(t,raw,day,matchups,m["blocks"],cutoff,variant=1)
        pd.testing.assert_frame_equal(q,q2);pd.testing.assert_frame_equal(b,b2);pd.testing.assert_frame_equal(ids,ids2)
        # Invalid identity and cutoff fail closed before any model prediction.
        for date,matches in ((cutoff,matchups),(day,[("__UNKNOWN_PROFILE__",matchups[0][1],3,"Lightweight Bout")])):
            try:assemble(t,raw,date,matches,m["blocks"],cutoff)
            except AssertionError:pass
            else:raise AssertionError("invalid query accepted")
        table=read(a.refit/"rate_tables.json");rate=encode_tables(b,table)
        schema=read(a.refit/"feature_schema.json");plan=read(a.refit/"fit_plan.json")
        saved=joblib.load(a.refit/"heads.joblib")
        ps=[];qs=[];rev=np.arange(len(q)).reshape(-1,2)[:,::-1].ravel()
        for n in plan["component_order"]:
            s=schema[n];x=inputs(q,rate,s["static_columns"],s["rate_indices"])
            p,j=component(saved["components"],n,x)
            p2,j2=component(saved["components"],n,x[rev])
            np.testing.assert_allclose(p2,1-p,atol=1e-12)
            np.testing.assert_allclose(j2,j[:,[3,4,5,0,1,2]],atol=1e-12)
            ps.append(p);qs.append(j)
        p=np.stack(ps,1);j=np.stack(qs,1);mm=j.reshape(-1,len(ps),2,3);mm=mm/mm.sum(3,keepdims=True)
        u,z=pool(j,p,mm,ww=np.array(plan["winner_weights"]["weights"]),wm=np.array(plan["method_weights"]["weights"]))
        R=ids.scheduled_rounds.to_numpy()[::2];time=np.zeros((len(R),16))
        for n in (3,5):
            mask=np.repeat(R==n,2);s=schema["timing"]
            x=inputs(q.loc[mask],rate[mask],s["static_columns"],s["rate_indices"])
            time[R==n]=predict_time(saved["timing"][str(n)],x,n)
        early=np.array([plan["early_decision"][str(int(r))]["rate"] for r in R])
        zz,tt=coherent(z,time,early,"method_anchor")
        np.testing.assert_array_equal(zz,z)
        np.testing.assert_allclose(tt[:,15],z[:,[2,5]].sum(1)*(1-early))
        for i,n in enumerate(R):
            for _,_,yes,push,no in market_specs(int(n)):
                assert np.isclose(tt[i,yes].sum()+tt[i,push].sum()+tt[i,no].sum(),1)
    report=dict(schema="WSHLX_FUTURE_FEATURE_SMOKE_RESULT_V1",historical_rows_replayed=len(archived),static_columns=len(cols),conditional_columns=rate.shape[1],hypothetical_fights=len(matchups),zero_history_profiles=len(audit["zero_history_profiles"]),placeholder_outcome_invariance=True,historical_replay=True,identity_rejection=True,cutoff_rejection=True,mirror_invariance=True,coherence_passed=True,real_card_predictions=0,regional_future_verified=False,stage_a_ready=False,stage_b_ready=False,prospective_credit=0,production_migrated=False,limits="Hypothetical terminal queries using frozen existing profile names and explicit synthetic divisions, no real card or published picks. New profile ingestion and regional source verification not implemented. Source only through December 12; no post-cutoff history update or live Stage A/B integration.")
    (a.output/"manifest.json").write_text(json.dumps(report,indent=2)+"\n")
    print("FUTURE_FEATURE_SMOKE",json.dumps(report))
if __name__=="__main__":main()
