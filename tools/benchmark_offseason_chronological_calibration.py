"""Calibrate immutable annual out-of-fold forecasts using earlier years only."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize,minimize_scalar
from scipy.special import expit,logit,softmax
from benchmark_offseason_nested_architecture import ROOT,JOINT,sha,read,csv,metrics,logloss
from benchmark_offseason_grappling_count_ablation import paired_ci
EPS=1e-12
LIMIT=float(np.log(3.))
def unpack(q):
    m=q.reshape(-1,2,3)
    p=m[:,0,:].sum(1)
    assert ((p>0)&(p<1)).all() and np.allclose(q.sum(1),1)
    return p,m/m.sum(2,keepdims=True)
def fit_params(q,y,bias):
    p,m=unpack(q);target=(y<3).astype(int)
    l=logit(np.clip(p,EPS,1-EPS))
    def wloss(t):
        u=expit(l/np.exp(t))
        return logloss(target,np.c_[1-u,u])+.01*t*t
    w=minimize_scalar(wloss,bounds=(-LIMIT,LIMIT),method="bounded",options={"xatol":1e-9})
    assert w.success and np.isfinite(w.fun)
    actual=m[np.arange(len(y)),y//3,:]
    z=np.log(np.clip(actual,EPS,1))
    def mloss(theta):
        t=theta[0];b=np.asarray(theta[1:]) if bias else np.zeros(3)
        return logloss(y%3,softmax(z/np.exp(t)+b,axis=1))+.01*(t*t+np.mean(b*b))
    v=minimize(mloss,np.zeros(4 if bias else 1),method="L-BFGS-B",bounds=[(-LIMIT,LIMIT)]+([(-1.,1.)]*3 if bias else []),options={"ftol":1e-12,"maxiter":1000})
    assert v.success and np.isfinite(v.fun),v.message
    b=v.x[1:] if bias else np.zeros(3)
    return dict(winner_T=float(np.exp(w.x)),method_T=float(np.exp(v.x[0])),method_bias=(b-b.mean()).tolist(),winner_objective=float(w.fun),method_objective=float(v.fun))
def apply(q,params):
    p,m=unpack(q)
    u=expit(logit(np.clip(p,EPS,1-EPS))/params["winner_T"])
    v=softmax(np.log(np.clip(m,EPS,1))/params["method_T"]+np.array(params["method_bias"]),axis=2)
    z=np.c_[u[:,None]*v[:,0],(1-u[:,None])*v[:,1]]
    assert np.allclose(z.sum(1),1) and np.allclose(z[:,:3].sum(1),u)
    return u,z
def diagnostics(y,q):
    p,m=unpack(q);a=m[np.arange(len(y)),y//3,:];marg=q[:,:3]+q[:,3:]
    return dict(conditional_logloss=logloss(y%3,a),conditional_brier=float(((a-np.eye(3)[y%3])**2).sum(1).mean()),actual_method_rate=np.eye(3)[y%3].mean(0).tolist(),predicted_method_rate=marg.mean(0).tolist(),method_brier=float(((marg-np.eye(3)[y%3])**2).sum(1).mean()))
def main():
    ap=argparse.ArgumentParser()
    for k in ("nested","architecture","elastic","boost","output"):ap.add_argument("--"+k,type=Path,required=True)
    a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    cfg=ROOT/"research/config/2027_chronological_probability_calibration_v1.json";reg=read(cfg)
    data={};hashes={};ident=None
    keys=["fight_id","date","event","fighter","opponent","scheduled_rounds","actual_joint_class"]
    for source,spec in reg["sources"].items():
        root=getattr(a,source);r=read(ROOT/spec["receipt"]);m=read(root/"manifest.json")
        for k,v in r["report"].items():assert m[k]==v,(source,k)
        assert sha(root/"forecasts.csv")==m["forecast_sha256"]
        hashes[source]=m["forecast_sha256"]
        f=csv(root/"forecasts.csv")
        for arm in spec["arms"]:
            z=f[f.arm==arm].sort_values(["date","fight_id"]).reset_index(drop=True)
            assert len(z)==2065 and not z.fight_id.duplicated().any() and arm not in data
            if ident is None:ident=z[keys].copy()
            pd.testing.assert_frame_equal(ident,z[keys])
            p,_=unpack(z[JOINT].to_numpy(float))
            np.testing.assert_allclose(p,z.p_a.to_numpy(float),atol=1e-12)
            data[arm]=z
    years=ident.date.dt.year.to_numpy();y=ident.actual_joint_class.to_numpy(int)
    assert list(np.unique(years))==[2023,2024,2025,2026]
    records=[];tuning={}
    for name,z in data.items():
        q=z[JOINT].to_numpy(float);tuning[name]={}
        for yr in reg["outer_years"]:
            tr=years<yr;te=years==yr
            assert ident.date[tr].max()<ident.date[te].min()
            tuning[name][str(yr)]={"calibration_fights":int(tr.sum()),"evaluation_fights":int(te.sum()),"parameters":{}}
            for variant in reg["variants"]:
                if variant=="raw":p=q[te,:3].sum(1);pred=q[te]
                else:
                    params=fit_params(q[tr],y[tr],variant=="temperature_bias")
                    tuning[name][str(yr)]["parameters"][variant]=params
                    p,pred=apply(q[te],params)
                    # Verify the transform commutes with fighter order reversal.
                    p2,q2=apply(q[te][:,[3,4,5,0,1,2]],params)
                    np.testing.assert_allclose(p2,1-p,atol=1e-12)
                    np.testing.assert_allclose(q2,pred[:,[3,4,5,0,1,2]],atol=1e-12)
                out=ident[te].copy();out["arm"]=name;out["variant"]=variant;out["p_a"]=p
                out[JOINT]=pred;records.append(out)
    rows=pd.concat(records,ignore_index=True)
    summary={};comparisons={}
    for name in data:
        s={};hits={};base=None
        for v in reg["variants"]:
            z=rows[(rows.arm==name)&(rows.variant==v)].reset_index(drop=True)
            assert len(z)==1562
            if base is None:base=z[keys]
            pd.testing.assert_frame_equal(base,z[keys])
            yy=z.actual_joint_class.to_numpy(int);q=z[JOINT].to_numpy(float)
            s[v],hits[v]=metrics(z,yy,z.p_a.to_numpy(float),q)
            s[v]["diagnostics"]=diagnostics(yy,q)
        summary[name]=s;comparisons[name]={}
        for v in ("temperature","temperature_bias"):
            c,b=s[v],s["raw"];ci=paired_ci(base,hits[v]-hits["raw"]);gain=c["accuracy"]-b["accuracy"];n=c["n"]
            checks=dict(exact_gain=gain>=.01,paired_lower=ci[0]>0,logloss=c["logloss"]<=b["logloss"],brier=c["brier"]<=b["brier"],winner_accuracy=c["winner_hits"]>=b["winner_hits"]-.01*n,winner_logloss=c["winner_logloss"]<=b["winner_logloss"]+.005,sub_recall=c["methods"]["SUB"]["exact_recall"]>=b["methods"]["SUB"]["exact_recall"]-.01,double_chance=c["dc_hits"]>=b["dc_hits"]-.01*n)
            comparisons[name][v]=dict(exact_gain=gain,paired_ci95=ci,logloss_delta=c["logloss"]-b["logloss"],brier_delta=c["brier"]-b["brier"],checks=checks,passed=all(checks.values()))
    rows.to_csv(a.output/"forecasts.csv",index=False,float_format="%.17g")
    report=dict(schema="WSHLX_CHRONOLOGICAL_PROBABILITY_CALIBRATION_RESULT_V1",config_sha256=sha(cfg),source_forecasts_sha256=hashes,n=1562,summary=summary,comparisons=comparisons,calibration_parameters=tuning,forecast_sha256=sha(a.output/"forecasts.csv"),screen_passed=comparisons["expanded_tuned"]["temperature_bias"]["passed"],production_migrated=False,prospective_credit=0,limits=reg["limits"])
    (a.output/"manifest.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("CHRONOLOGICAL_CALIBRATION",json.dumps(report,allow_nan=False))
if __name__=="__main__":main()
