"""Chronological simplex probability pools from immutable historical forecasts."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from benchmark_offseason_nested_architecture import ROOT,JOINT,sha,read,csv,metrics,logloss
from benchmark_offseason_grappling_count_ablation import paired_ci,scores
from benchmark_offseason_chronological_calibration import unpack,diagnostics
FAMILIES=(("v1","expanded_tuned","narrow_1037","factorized_1144"),("direct_1144",),("elastic_1144",),("boost_158","boost_1144"),("hier_finish_first","hier_submission_first"))
PENALTY=.02
def learn(actual,prior):
    # Actual observed state probabilities, one row per fight, one column per model.
    assert actual.ndim==2 and actual.shape[1]==len(prior)
    assert np.isfinite(actual).all() and (actual>0).all()
    def objective(w):
        return float(-np.log(actual@w).mean()+PENALTY*np.square(w-prior).sum())
    def jac(w):
        return -(actual/(actual@w)[:,None]).mean(0)+2*PENALTY*(w-prior)
    res=minimize(objective,prior,jac=jac,method="SLSQP",bounds=[(0.,1.)]*len(prior),constraints=[{"type":"eq","fun":lambda w:w.sum()-1,"jac":lambda w:np.ones_like(w)}],options={"ftol":1e-12,"maxiter":1000})
    assert res.success,res.message
    assert abs(res.x.sum()-1)<1e-8 and res.x.min()>=-1e-10
    w=np.clip(res.x,0,1);w=w/w.sum()
    assert objective(w)<=objective(prior)+1e-9
    return w,dict(weights=w.tolist(),objective=objective(w),prior_objective=objective(prior),iterations=int(res.nit))
def pool(q,p,m,wj=None,ww=None,wm=None):
    if wj is not None:z=np.einsum("nka,k->na",q,wj);u=z[:,:3].sum(1)
    else:
        u=p@ww
        v=np.einsum("nksa,k->nsa",m,wm)
        z=np.c_[u[:,None]*v[:,0],(1-u[:,None])*v[:,1]]
    assert np.isfinite(z).all() and (z>=0).all() and np.allclose(z.sum(1),1)
    np.testing.assert_allclose(z[:,:3].sum(1),u,atol=1e-12)
    return u,z
def main():
    ap=argparse.ArgumentParser()
    for k in ("nested","architecture","elastic","boost","hierarchical","output"):ap.add_argument("--"+k,type=Path,required=True)
    a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    cfg=ROOT/"research/config/2027_chronological_ensemble_v1.json";reg=read(cfg)
    data={};hashes={};ident=None
    keys=["fight_id","date","event","fighter","opponent","scheduled_rounds","actual_joint_class"]
    for source,spec in reg["sources"].items():
        root=getattr(a,source);r=read(ROOT/spec["receipt"]);manifest=read(root/"manifest.json")
        for k,v in r["report"].items():assert manifest[k]==v,(source,k)
        assert sha(root/"forecasts.csv")==manifest["forecast_sha256"]
        hashes[source]=manifest["forecast_sha256"]
        f=csv(root/"forecasts.csv")
        for arm in spec["arms"]:
            z=f[f.arm==arm].sort_values(["date","fight_id"]).reset_index(drop=True)
            assert len(z)==2065 and not z.fight_id.duplicated().any() and arm not in data
            if ident is None:ident=z[keys].copy()
            pd.testing.assert_frame_equal(ident,z[keys])
            q=z[JOINT].to_numpy(float);p,_=unpack(q)
            np.testing.assert_allclose(p,z.p_a.to_numpy(float),atol=1e-12)
            data[arm]=q
    names=[n for family in FAMILIES for n in family];assert set(names)==set(data) and len(names)==10
    prior=np.array([1/len(FAMILIES)/len(family) for family in FAMILIES for _ in family])
    uniform=np.full(len(names),1/len(names))
    assert np.isclose(prior.sum(),1)
    q=np.stack([data[n] for n in names],axis=1)
    p=q[:,:,:3].sum(2);m=q.reshape(-1,len(names),2,3);m=m/m.sum(3,keepdims=True)
    years=ident.date.dt.year.to_numpy();y=ident.actual_joint_class.to_numpy(int)
    assert list(np.unique(years))==[2023,2024,2025,2026]
    records=[];tuning={}
    for yr in reg["outer_years"]:
        tr=years<yr;te=years==yr
        assert ident.date[tr].max()<ident.date[te].min()
        yt=y[tr];i=np.arange(len(yt));side=yt//3
        actual=q[tr][i,:,yt]
        winner=np.where((side==0)[:,None],p[tr],1-p[tr])
        conditional=m[tr][i,:,side,yt%3]
        assert actual.shape==winner.shape==conditional.shape==(int(tr.sum()),len(names))
        np.testing.assert_allclose(actual,winner*conditional,atol=1e-12)
        wj,aj=learn(actual,prior);ww,aw=learn(winner,prior);wm,am=learn(conditional,prior)
        tuning[str(yr)]=dict(train_fights=int(tr.sum()),test_fights=int(te.sum()),joint=aj,winner=aw,method=am)
        predictions={name:(p[te,k],q[te,k]) for k,name in enumerate(names)}
        args=(q[te],p[te],m[te])
        for name,kwargs in (("equal_joint",{"wj":uniform}),("family_equal_joint",{"wj":prior}),("learned_joint",{"wj":wj}),("learned_separate",{"ww":ww,"wm":wm})):
            u,z=pool(*args,**kwargs)
            # Mirror consistency: flipping the fighters must flip, not change, the forecast.
            u2,z2=pool(q[te][:,:,[3,4,5,0,1,2]],1-p[te],m[te][:,:,::-1,:],**kwargs)
            np.testing.assert_allclose(u2,1-u,atol=1e-12)
            np.testing.assert_allclose(z2,z[:,[3,4,5,0,1,2]],atol=1e-12)
            predictions[name]=(u,z)
        for name,(u,z) in predictions.items():
            out=ident[te].copy();out["arm"]=name;out["p_a"]=u;out[JOINT]=z;records.append(out)
    rows=pd.concat(records,ignore_index=True);summary={};hits={};yearly={};formats={};base=None
    for name,z in rows.groupby("arm"):
        z=z.reset_index(drop=True);assert len(z)==1562
        if base is None:base=z[keys]
        pd.testing.assert_frame_equal(base,z[keys])
        yy=z.actual_joint_class.to_numpy(int);zz=z[JOINT].to_numpy(float)
        summary[name],hits[name]=metrics(z,yy,z.p_a.to_numpy(float),zz)
        summary[name]["diagnostics"]=diagnostics(yy,zz)
        yearly[name]={str(yr):scores(g.actual_joint_class.to_numpy(int),g.p_a.to_numpy(float),g[JOINT].to_numpy(float))[0] for yr,g in z.groupby(z.date.dt.year)}
        formats[name]={str(n):scores(g.actual_joint_class.to_numpy(int),g.p_a.to_numpy(float),g[JOINT].to_numpy(float))[0] for n,g in z.groupby("scheduled_rounds")}
    comparisons={}
    for name in ("equal_joint","family_equal_joint","learned_joint","learned_separate"):
        comparisons[name]={}
        for ref in ("v1","family_equal_joint","expanded_tuned"):
            if name==ref:continue
            c,b=summary[name],summary[ref];ci=paired_ci(base,hits[name]-hits[ref]);gain=c["accuracy"]-b["accuracy"];n=c["n"]
            checks=dict(exact_gain=gain>=.01,paired_lower=ci[0]>0,logloss=c["logloss"]<=b["logloss"],brier=c["brier"]<=b["brier"],winner_accuracy=c["winner_hits"]>=b["winner_hits"]-.01*n,winner_logloss=c["winner_logloss"]<=b["winner_logloss"]+.005,sub_recall=c["methods"]["SUB"]["exact_recall"]>=b["methods"]["SUB"]["exact_recall"]-.01,double_chance=c["dc_hits"]>=b["dc_hits"]-.01*n)
            comparisons[name][ref]=dict(exact_gain=gain,paired_ci95=ci,logloss_delta=c["logloss"]-b["logloss"],brier_delta=c["brier"]-b["brier"],checks=checks,passed=all(checks.values()))
    rows.to_csv(a.output/"forecasts.csv",index=False,float_format="%.17g")
    report=dict(schema="WSHLX_CHRONOLOGICAL_ENSEMBLE_RESULT_V1",config_sha256=sha(cfg),source_forecasts_sha256=hashes,n=1562,component_order=names,family_equal_weights=prior.tolist(),learned_weights=tuning,summary=summary,comparisons=comparisons,yearly=yearly,format_scores=formats,forecast_sha256=sha(a.output/"forecasts.csv"),screen_passed=comparisons["learned_separate"]["v1"]["passed"] and comparisons["learned_separate"]["family_equal_joint"]["passed"],production_migrated=False,prospective_credit=0,limits=reg["limits"])
    (a.output/"manifest.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("CHRONOLOGICAL_ENSEMBLE",json.dumps({k:v for k,v in report.items() if k not in ("yearly","format_scores")},allow_nan=False))
if __name__=="__main__":main()
