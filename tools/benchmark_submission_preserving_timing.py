"""Fixed submission-mass-preserving timing ablation; research only.
Previously inspected chronological OOF cohort, no tuning or prospective credit.
"""
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from benchmark_chronological_coherence import DIR,metrics,require
from wshlx_ufc.joint_coherence_shadow import project,JOINT_KEYS
from wshlx_ufc.unified_ensemble import binary_logit_pool,multiclass_log_pool

def preserve(row,p_a,finish):
    wa=np.asarray(list(project(dict(zip(JOINT_KEYS,row)),winner_p_a=p_a).values())).reshape(2,3)
    sub=wa[:,1].copy()
    rest=wa[:,0]+wa[:,2]
    # Preserve each winner-aligned submission mass exactly. Reallocate KO vs DEC
    # using one shared odds multiplier; clamp only infeasible timing targets.
    target=float(np.clip(finish-sub.sum(),1e-10,rest.sum()-1e-10))
    logits=np.log(wa[:,0]/wa[:,2])
    lo,hi=-80.,80.
    for _ in range(80):
        mid=(lo+hi)/2
        ko=rest/(1+np.exp(-(logits+mid)))
        if ko.sum()<target:lo=mid
        else:hi=mid
    ko=rest/(1+np.exp(-(logits+(lo+hi)/2)))
    result=np.stack([ko,sub,rest-ko],axis=1)
    require(np.all(result>0) and np.isclose(result.sum(),1) and np.allclose(result.sum(1),[p_a,1-p_a]),"Invalid projection")
    require(np.allclose(result[:,1],sub,atol=1e-12) and abs(ko.sum()-target)<1e-8,"Mass constraint")
    return result.ravel(),bool(finish<sub.sum()+1e-10 or finish>1-1e-10)

def main():
    paths={k:DIR/(k+"_oof.csv") for k in ("winner","method","timing")}
    w,m,t=(pd.read_csv(paths[k]) for k in paths)
    require(len(w)==len(m)==7935 and len(t)==41103,"Population drift")
    require(not w.fight_key.duplicated().any() and not m.fight_key.duplicated().any() and not t.duplicated(["fight_key","market"]).any(),"Duplicate rows")
    g=t[t.market=="GTD_YES"].copy()
    require(set(w.fight_key)==set(m.fight_key)==set(g.fight_key),"Coverage drift")
    m=m.set_index("fight_key").loc[w.fight_key].reset_index()
    g=g.set_index("fight_key").loc[w.fight_key].reset_index()
    y=m.actual_joint_class.to_numpy(int)
    require(np.isin(y,np.arange(6)).all() and (w.actual_a_win.to_numpy()==(y<3)).all(),"Outcome mismatch")
    for c in ("date","year","event"):
        require((w[c].to_numpy()==m[c].to_numpy()).all() and (w[c].to_numpy()==g[c].to_numpy()).all(),"Identity drift")
    for c in ("a","b"):
        require((w[c].to_numpy()==m[c].to_numpy()).all(),"Orientation drift")
    require((pd.to_datetime(m.date).dt.year==m.year).all(),"Date drift")
    require(np.isin(g.actual.to_numpy(),[0,1]).all() and not ((g.actual.to_numpy()==1)&(y%3!=2)).any(),"GTD labels")
    test=m.year.to_numpy()>=2022
    require(test.sum()==2479,"Population drift")
    p=[w[k+"_p_a"].to_numpy(float) for k in ("current","historical")]
    q=[m[[k+"_"+j for j in JOINT_KEYS]].to_numpy(float) for k in ("current","historical")]
    gtd=[g[k+"_probability"].to_numpy(float) for k in ("current","historical")]
    p.append(binary_logit_pool(*p,.3));q.append(multiclass_log_pool(*q,.375));gtd.append(binary_logit_pool(*gtd,.75))
    f=m.loc[test].reset_index(drop=True)
    report=dict(schema="WSHLX_SUB_MASS_PRESERVING_TIMING_ABLATION_V1",research_only=True,prospective_credit=0,no_model_promoted=True,previously_examined_cohort=True,source_sha256={k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in paths.items()},models={},limitations="No fitting or tuning. Same examined historical cohort; current-style reconstruction not live Reference. GTD and decision differ on exceptional outcomes. Exact alignment may be infeasible when preserved submission mass exceeds target finish mass.")
    for name,pp,qq,gg in zip(("current_style","historical","unified"),p,q,gtd):
        raw=qq[test];winner=pp[test];finish=1-gg[test]
        require(np.isfinite(raw).all() and (raw>0).all() and np.allclose(raw.sum(1),1),"Invalid joint")
        require(np.isfinite(winner).all() and ((winner>0)&(winner<1)).all() and np.isfinite(finish).all() and ((finish>0)&(finish<1)).all(),"Invalid margins")
        wa=np.array([list(project(dict(zip(JOINT_KEYS,r)),winner_p_a=a).values()) for r,a in zip(raw,winner)])
        wt=np.array([list(project(dict(zip(JOINT_KEYS,r)),winner_p_a=a,finish_p=b).values()) for r,a,b in zip(raw,winner,finish)])
        z=[preserve(r,a,b) for r,a,b in zip(raw,winner,finish)]
        sp=np.array([x[0] for x in z])
        require(np.allclose(sp[:,[1,4]],wa[:,[1,4]]) and np.allclose(sp[:,:3].sum(1),winner),"Submission/winner drift")
        arms={}
        for arm,arr in zip(("raw","winner_aligned","winner_timing_aligned","submission_preserving"),(raw,wa,wt,sp)):
            arms[arm]=metrics(f,arr,winner)
            arms[arm]["yearly"]={str(yr):metrics(f.loc[ix],arr[ix],winner[ix]) for yr in sorted(f.year.unique()) for ix in [f.year.to_numpy()==yr]}
        report["models"][name]=dict(clamped=sum(x[1] for x in z),mean_finish_discrepancy=float(np.abs(sp[:,[0,1,3,4]].sum(1)-finish).mean()),arms=arms)
        print("SUB_PRESERVE_ABLATION",json.dumps(dict(model=name,clamped=report["models"][name]["clamped"],arms={k:{x:v for x,v in s.items() if x!="yearly"} for k,s in arms.items()}),allow_nan=False))
    with Path("submission_preserving_timing_ablation.json").open("x") as fp:json.dump(report,fp,indent=2,allow_nan=False)

if __name__=="__main__":
    main()
