"""Matched analytical winner-method-timing coherence ablation; no production changes."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from benchmark_offseason_nested_architecture import ROOT,JOINT,sha,read,csv,metrics
from benchmark_offseason_grappling_count_ablation import paired_ci
from benchmark_offseason_comprehensive_timing import STATES,summarize
EPS=1e-9
def projection(q,target):
    a=q.reshape(-1,2,3)
    w=a.sum(2)
    d=a[:,:,2]/w
    l=logit(np.clip(d,EPS,1-EPS))
    low=np.full(len(q),-60.);high=-low
    for _ in range(65):
        mid=(low+high)/2
        mass=(w*expit(l+mid[:,None])).sum(1)
        low=np.where(mass<target,mid,low)
        high=np.where(mass<target,high,mid)
    nd=expit(l+((low+high)/2)[:,None])
    z=np.empty_like(a)
    z[:,:,2]=w*nd
    z[:,:,:2]=a[:,:,:2]/a[:,:,:2].sum(2,keepdims=True)*(w*(1-nd))[:,:,None]
    np.testing.assert_allclose(z.sum(2),w,atol=1e-10)
    np.testing.assert_allclose(z[:,:,2].sum(1),target,atol=1e-10)
    return z.reshape(-1,6)
def adjust_time(t,g):
    z=t.copy()
    z[:,:15]=t[:,:15]/t[:,:15].sum(1,keepdims=True)*(1-g)[:,None]
    z[:,15]=g
    np.testing.assert_allclose(z.sum(1),1,atol=1e-10)
    assert (z>=0).all()
    return z
def coherent(q,t,e,arm):
    d=q[:,[2,5]].sum(1);g=t[:,15]
    implied=np.clip(g/(1-e),EPS,1-EPS)
    if arm=="raw":return q.copy(),t.copy()
    if arm=="method_anchor":target=d;z=q.copy()
    elif arm=="timing_anchor":target=implied;z=projection(q,target)
    elif arm=="balanced":
        target=expit((logit(np.clip(d,EPS,1-EPS))+logit(implied))/2)
        z=projection(q,target)
    else:raise ValueError(arm)
    s=adjust_time(t,target*(1-e))
    np.testing.assert_allclose(s[:,15],z[:,[2,5]].sum(1)*(1-e),atol=1e-10)
    np.testing.assert_allclose(z[:,:3].sum(1),q[:,:3].sum(1),atol=1e-10)
    return z,s
def synthetic():
    q=np.array([[.15,.1,.35,.10,.05,.25],[.2,.2,.1,.1,.1,.3]])
    t=np.zeros((2,16));t[:,0]=[.2,.7];t[:,15]=[.8,.3]
    e=np.array([.01,.02])
    for a in ("method_anchor","timing_anchor","balanced"):
        z,s=coherent(q,t,e,a)
        z2,s2=coherent(q[:,[3,4,5,0,1,2]],t,e,a)
        np.testing.assert_allclose(z2,z[:,[3,4,5,0,1,2]])
        np.testing.assert_allclose(s2,s)
    return True
def main():
    ap=argparse.ArgumentParser()
    for k in ("ensemble","timing","output"):ap.add_argument("--"+k,type=Path,required=True)
    a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    cfg=ROOT/"research/config/2027_winner_method_timing_coherence_v1.json";reg=read(cfg)
    em=read(a.ensemble/"manifest.json");tm=read(a.timing/"manifest.json")
    for key,manifest in (("ensemble_receipt",em),("timing_receipt",tm)):
        rec=read(ROOT/reg[key])
        for k,v in rec["report"].items():assert manifest[k]==v,(key,k)
    assert sha(a.ensemble/"forecasts.csv")==em["forecast_sha256"]
    for k,v in tm["files"].items():assert sha(a.timing/k)==v
    assert synthetic()
    e=csv(a.ensemble/"forecasts.csv");e=e[e.arm=="learned_separate"].copy()
    t=csv(a.timing/"forecasts.csv");t=t[(t.arm=="compact_timing")&t.date.dt.year.isin(reg["outer_years"])].copy()
    labels=csv(a.timing/"timing_labels.csv")
    assert not labels.duplicated(["fight_id","fighter","date"]).any()
    assert (labels.groupby("fight_id").size()==2).all()
    assert (labels.groupby("fight_id").fight_method.nunique()==1).all()
    assert (labels.groupby("fight_id").actual_state.nunique()==1).all()
    labels=labels.drop_duplicates("fight_id").copy()
    keys=["fight_id","date","event","fighter","opponent","scheduled_rounds"]
    assert not e.fight_id.duplicated().any() and not t.fight_id.duplicated().any()
    z=e[keys+["actual_joint_class","p_a"]+JOINT].merge(t[keys+["actual_state","elapsed_seconds"]+STATES],on=keys,validate="one_to_one")
    z=z.sort_values(["date","fight_id"]).reset_index(drop=True)
    assert len(z)==len(t) and set(z.fight_id)<=set(e.fight_id)
    y=z.actual_joint_class.to_numpy(int);v=z.actual_state.to_numpy(int)
    assert not ((v==15)&(y%3!=2)).any()
    truth=z[["fight_id","date","actual_state"]].merge(labels[["fight_id","date","actual_state","fight_method"]],on=["fight_id","date","actual_state"],validate="one_to_one")
    assert len(truth)==len(z)
    assert np.array_equal(truth.fight_method.to_numpy(),np.array(["KO_TKO","SUB","DEC"])[y%3])
    rates={};early=np.empty(len(z))
    for yr in reg["outer_years"]:
        rates[str(yr)]={}
        for R in (3,5):
            f=labels[(labels.date.dt.year<yr)&(labels.scheduled_rounds==R)&(labels.fight_method=="DEC")]
            n=len(f);bad=int((f.actual_state!=15).sum());assert n>0
            rate=(bad+.5)/(n+1)
            early[(z.date.dt.year==yr)&(z.scheduled_rounds==R)]=rate
            rates[str(yr)][str(R)]=dict(decisions=n,early=bad,rate=rate)
    assert np.isfinite(early).all() and ((early>0)&(early<1)).all()
    q=z[JOINT].to_numpy(float);t=z[STATES].to_numpy(float)
    d=q[:,[2,5]].sum(1);g=t[:,15]
    summary={};mh={};th={};pred=[];markets={}
    for arm in reg["arms"]:
        j,s=coherent(q,t,early,arm)
        p=j[:,:3].sum(1)
        np.testing.assert_allclose(p,z.p_a.to_numpy(float),atol=1e-10)
        revj,revs=coherent(q[:,[3,4,5,0,1,2]],t,early,arm)
        np.testing.assert_allclose(revj,j[:,[3,4,5,0,1,2]],atol=1e-10)
        np.testing.assert_allclose(revs,s,atol=1e-10)
        frame=z[keys+["actual_joint_class","actual_state","elapsed_seconds"]].copy()
        frame["arm"]=arm;frame["p_a"]=p;frame[JOINT]=j;frame[STATES]=s
        m,mh[arm]=metrics(frame,y,p,j)
        ti,th[arm],market=summarize(frame)
        markets[arm]=market.sort_values(["date","fight_id","market"]).reset_index(drop=True)
        bad=s[:,15]-j[:,[2,5]].sum(1)
        summary[arm]=dict(method=m,timing=ti,infeasible_gtd_gt_dec=int((bad>1e-10).sum()),mean_abs_gtd_dec_residual=float(np.abs(s[:,15]-j[:,[2,5]].sum(1)*(1-early)).mean()))
        pred.append(frame)
    comparisons={}
    for arm in reg["arms"]:
        if arm=="raw":continue
        m,b=summary[arm],summary["raw"]
        x=markets[arm];r=markets["raw"]
        pd.testing.assert_frame_equal(x[["fight_id","date","event","market","actual"]],r[["fight_id","date","event","market","actual"]])
        ok=x.actual.notna();delta=x.loc[ok,"hit"].to_numpy(float)-r.loc[ok,"hit"].to_numpy(float)
        comparisons[arm]=dict(exact_delta=m["method"]["accuracy"]-b["method"]["accuracy"],exact_ci95=paired_ci(z,mh[arm]-mh["raw"]),method_logloss_delta=m["method"]["logloss"]-b["method"]["logloss"],method_brier_delta=m["method"]["brier"]-b["method"]["brier"],timing_state_logloss_delta=m["timing"]["state_logloss"]-b["timing"]["state_logloss"],timing_state_brier_delta=m["timing"]["state_brier"]-b["timing"]["state_brier"],end_round_accuracy_delta=m["timing"]["end_round_or_gtd_accuracy"]-b["timing"]["end_round_or_gtd_accuracy"],end_round_ci95=paired_ci(z,th[arm]-th["raw"]),market_accuracy_delta=float(delta.mean()),market_ci95=paired_ci(x.loc[ok],delta))
    pd.concat(pred,ignore_index=True).to_csv(a.output/"forecasts.csv",index=False,float_format="%.17g")
    report=dict(schema="WSHLX_WINNER_METHOD_TIMING_COHERENCE_RESULT_V1",config_sha256=sha(cfg),n=len(z),ensemble_fights=len(e),timing_fights=len(t),early_decision_rates=rates,observed_early_decisions=int(((y%3==2)&(v!=15)).sum()),raw_infeasible=int((g>d+1e-10).sum()),summary=summary,comparisons=comparisons,forecast_sha256=sha(a.output/"forecasts.csv"),production_migrated=False,prospective_credit=0,limits=reg["limits"])
    (a.output/"manifest.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("WINNER_METHOD_TIMING_COHERENCE",json.dumps(report,allow_nan=False))
if __name__=="__main__":main()
