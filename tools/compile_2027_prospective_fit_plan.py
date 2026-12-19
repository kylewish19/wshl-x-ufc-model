"""Compile a reproducible prospective fit plan from verified archived OOF evidence.
No live forecasts, no production changes, no prospective credit.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from benchmark_offseason_nested_architecture import ROOT,JOINT,sha,read,csv
from benchmark_offseason_chronological_ensemble import FAMILIES,learn,pool
SOURCE_ARMS={"nested":["expanded_tuned"],"architecture":["v1","narrow_1037","factorized_1144","direct_1144"],"elastic":["elastic_1144"],"boost":["boost_158","boost_1144"],"hierarchical":["hier_finish_first","hier_submission_first"]}
def main():
    ap=argparse.ArgumentParser()
    for k in (*SOURCE_ARMS,"timing","output"):ap.add_argument("--"+k,type=Path,required=True)
    a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    cfg=ROOT/"research/config/2027_prospective_panel_protocol_v1.json";reg=read(cfg)
    receipts={k:read(ROOT/v) for k,v in reg["sources"].items()}
    receipt_hashes={k:sha(ROOT/v) for k,v in reg["sources"].items()}
    for r in receipts.values():
        assert not r.get("production_changes",False)
        assert r["report"].get("prospective_credit",0)==0
    data={};ident=None;params={"v1":{"winner_C":.2,"method_C":.2,"validation_year":None}}
    source_hashes={}
    keys=["fight_id","date","event","fighter","opponent","scheduled_rounds","actual_joint_class"]
    for source,arms in SOURCE_ARMS.items():
        root=getattr(a,source);m=read(root/"manifest.json")
        for k,v in receipts[source]["report"].items():assert m[k]==v,(source,k)
        assert sha(root/"forecasts.csv")==m["forecast_sha256"]
        source_hashes[source]=m["forecast_sha256"]
        frame=csv(root/"forecasts.csv")
        for arm in arms:
            z=frame[frame.arm==arm].sort_values(["date","fight_id"]).reset_index(drop=True)
            z=z[z.date.dt.year>=2023].reset_index(drop=True)
            assert len(z)==2065 and not z.fight_id.duplicated().any()
            if ident is None:ident=z[keys].copy()
            pd.testing.assert_frame_equal(ident,z[keys])
            q=z[JOINT].to_numpy(float);p=z.p_a.to_numpy(float)
            assert np.isfinite(q).all() and (q>0).all() and np.allclose(q.sum(1),1)
            np.testing.assert_allclose(q[:,:3].sum(1),p,atol=1e-12)
            data[arm]=q
            if arm!="v1":
                t=m["nested_tuning"]["2026"][arm]
                assert t["validation_year"]==2025
                params[arm]={k:v for k,v in t.items() if k!="trial_losses"}
    names=[n for fam in FAMILIES for n in fam];assert set(names)==set(data)==set(params)
    prior=np.array([1/len(FAMILIES)/len(fam) for fam in FAMILIES for _ in fam])
    q=np.stack([data[n] for n in names],axis=1)
    p=q[:,:,:3].sum(2);m=q.reshape(-1,len(names),2,3);m=m/m.sum(3,keepdims=True)
    y=ident.actual_joint_class.to_numpy(int);side=y//3;i=np.arange(len(y))
    assert ident.date.max()<=pd.Timestamp(reg["dataset"]["history_through"])
    assert list(sorted(ident.date.dt.year.unique()))==[2023,2024,2025,2026]
    w_actual=np.where((side==0)[:,None],p,1-p)
    m_actual=m[i,:,side,y%3]
    np.testing.assert_allclose(w_actual*m_actual,q[i,:,y],atol=1e-12)
    ww,aw=learn(w_actual,prior);wm,am=learn(m_actual,prior)
    u,z=pool(q,p,m,ww=ww,wm=wm)
    # Test mirror invariance. Do not score on the meta-learner's fitted sample.
    u2,z2=pool(q[:,:,[3,4,5,0,1,2]],1-p,m[:,:,::-1,:],ww=ww,wm=wm)
    np.testing.assert_allclose(u2,1-u,atol=1e-12)
    np.testing.assert_allclose(z2,z[:,[3,4,5,0,1,2]],atol=1e-12)
    tm=read(a.timing/"manifest.json")
    for k,v in receipts["timing"]["report"].items():assert tm[k]==v,k
    for k,v in tm["files"].items():assert sha(a.timing/k)==v,k
    timing_params={R:tm["tuning"]["2026"][R]["compact_timing"]["C"] for R in ("3","5")}
    lab=csv(a.timing/"timing_labels.csv")
    assert (lab.groupby("fight_id").size()==2).all()
    lab=lab.drop_duplicates("fight_id")
    assert lab.date.max()<=pd.Timestamp(reg["dataset"]["history_through"])
    early={}
    for R in (3,5):
        f=lab[(lab.scheduled_rounds==R)&(lab.fight_method=="DEC")]
        n=len(f);bad=int((f.actual_state!=15).sum());assert n>0
        early[str(R)]=dict(decisions=n,early=bad,rate=(bad+.5)/(n+1))
    regional=receipts["regional"]["report"]["nested_tuning"]["2026"]
    regional_params={name:{k:v for k,v in regional[name].items() if k!="trial_losses"} for name in ("compact_control","compact_regional")}
    assert all(v["validation_year"]==2025 for v in regional_params.values())
    report=dict(schema="WSHLX_2027_PROSPECTIVE_FIT_PLAN_V1",status="fit_plan_only_not_inference_ready",protocol_sha256=sha(cfg),receipt_sha256=receipt_hashes,history_through=reg["dataset"]["history_through"],source_forecast_sha256=source_hashes,meta_training_fights=len(y),component_order=names,component_parameters=params,family_prior=prior.tolist(),winner_weights=aw,method_weights=am,compact_timing_C=timing_params,early_decision=early,regional_parameters=regional_params,prospective_credit=0,production_migrated=False,model_fit=False,stage_a_ready=False,stage_b_ready=False,limits=reg["limits"])
    (a.output/"manifest.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("PROSPECTIVE_FIT_PLAN",json.dumps(report,allow_nan=False))
if __name__=="__main__":main()
