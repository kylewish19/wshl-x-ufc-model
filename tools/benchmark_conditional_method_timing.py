"""Method conditional calibration with learned timing context, not forced GTD alignment.
Fixed chronological development benchmark. No new UFC335 data, odds, or promotion.
"""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from wshlx_ufc.joint_coherence_shadow import project, JOINT_KEYS
from wshlx_ufc.unified_ensemble import binary_logit_pool,multiclass_log_pool
from benchmark_chronological_coherence import metrics,require,DIR

EPS=1e-7
METHODS=("KO","SUB","DEC")
def logit(p):
    p=np.clip(p,EPS,1-EPS)
    return np.log(p/(1-p))
def features(p,q,g,with_timing):
    c=q.reshape(-1,2,3)
    c=c/c.sum(2,keepdims=True)
    own=np.stack((p,1-p),axis=1)
    # Shared conditional predictor; no indicator of source ordering or fighter identity.
    x=np.stack((np.log(np.clip(c[:,:,0],EPS,1)/np.clip(c[:,:,2],EPS,1)),
                np.log(np.clip(c[:,:,1],EPS,1)/np.clip(c[:,:,2],EPS,1)),logit(own)),axis=2)
    if with_timing:
        gt=np.broadcast_to(logit(g)[:,None],own.shape)
        gap=gt-logit(q[:,[2,5]].sum(1))[:,None]
        x=np.concatenate((x,np.stack((gt,gap),axis=2)),axis=2)
    return x
def conditional_fit(p,q,g,y,train,with_timing):
    x=features(p,q,g,with_timing)
    idx=np.flatnonzero(train)
    m=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=3000))
    # Observed method conditional on observed winner only, in the earlier training period.
    m.fit(x[idx,y[idx]//3],y[idx]%3)
    require(np.array_equal(m[-1].classes_,np.arange(3)),"Missing class")
    return m
def conditional_apply(m,p,q,g,with_timing):
    x=features(p,q,g,with_timing)
    c=m.predict_proba(x.reshape(-1,x.shape[-1])).reshape(-1,2,3)
    return (c*np.stack((p,1-p),axis=1)[:,:,None]).reshape(-1,6)
def compact(f,q,p):
    z=metrics(f,q,p)
    y=f.actual_joint_class.to_numpy(int);i=np.arange(len(y));s=(p<.5).astype(int)
    pred=s*3+q.reshape(-1,2,3)[i,s].argmax(1)
    z["exact_by_method"]={m:int(((pred==y)&(y%3==k)).sum()) for k,m in enumerate(METHODS)}
    z["decision_brier"]=float(((q[:,[2,5]].sum(1)-(y%3==2))**2).mean())
    z["selected_mean_probability"]=float(q[i,pred].mean())
    return z
def main():
    paths={k:DIR/(k+"_oof.csv") for k in ("winner","method","timing")}
    w,m,t=(pd.read_csv(paths[k]) for k in paths)
    require(len(w)==len(m)==7935 and len(t)==41103,"Source cohort")
    require(not w.fight_key.duplicated().any() and not m.fight_key.duplicated().any() and not t.duplicated(["fight_key","market"]).any(),"Duplicate")
    g=t[t.market=="GTD_YES"].copy()
    require(set(w.fight_key)==set(m.fight_key)==set(g.fight_key),"Coverage")
    m=m.set_index("fight_key").loc[w.fight_key].reset_index()
    g=g.set_index("fight_key").loc[w.fight_key].reset_index()
    y=m.actual_joint_class.to_numpy(int)
    require(np.isin(y,np.arange(6)).all(),"Outcome")
    for k in ("date","year","event"):
        require(np.array_equal(w[k],m[k]) and np.array_equal(w[k],g[k]),"Identity "+k)
    for k in ("a","b"):
        require(np.array_equal(w[k],m[k]),"Orientation "+k)
    require(np.array_equal(w.actual_a_win.to_numpy(),y<3),"Winner")
    require((pd.to_datetime(m.date).dt.year==m.year).all(),"Year")
    train=m.year.to_numpy()<=2021;test=~train
    require((int(train.sum()),int(test.sum()))==(5456,2479),"Split")
    gt=g.actual.to_numpy(int)
    require(np.isin(gt,[0,1]).all() and not ((gt==1)&(y%3!=2)).any(),"Timing outcome")
    p=[w[k+"_p_a"].to_numpy(float) for k in ("current","historical")]
    q=[m[[k+"_"+j for j in JOINT_KEYS]].to_numpy(float) for k in ("current","historical")]
    gtd=[g[k+"_probability"].to_numpy(float) for k in ("current","historical")]
    p.append(binary_logit_pool(*p,.3));q.append(multiclass_log_pool(*q,.375));gtd.append(binary_logit_pool(*gtd,.75))
    report=dict(schema="WSHLX_LEARNED_CONDITIONAL_METHOD_TIMING_V1",research_only=True,prospective_credit=0,train_through=2021,train_n=int(train.sum()),test_n=int(test.sum()),test_years=list(range(2022,2027)),source_sha256={k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in paths.items()},target_disagreement_count=int((gt!=(y%3==2)).sum()),test_target_disagreement_count=int(((gt!=(y%3==2))&test).sum()),fixed_C=.1,models={},promotion=False,limits="Previously examined historical OOF forecasts. Shared side-symmetric conditional method logistic calibrator trained only on earlier observed winners; predicts both sides, preserves frozen winner probabilities. GTD is a feature, not a forced equality. Test cohort is retrospective, no independent holdout or odds. Current-style is not original live Reference. No test tuning.")
    outrows=[]
    f=m.loc[test].reset_index(drop=True);yt=y[test];i=np.arange(len(f))
    for name,pp,qq,gg in zip(("current_style","historical","unified"),p,q,gtd,strict=True):
        require(np.isfinite(qq).all() and (qq>0).all() and np.allclose(qq.sum(1),1),"Joint")
        require(np.isfinite(pp).all() and ((pp>0)&(pp<1)).all() and np.isfinite(gg).all() and ((gg>0)&(gg<1)).all(),"Marginal")
        pt,qt,gt=pp[test],qq[test],gg[test]
        arms={"raw":qt,"winner_aligned":np.array([list(project(dict(zip(JOINT_KEYS,z)),winner_p_a=a).values()) for z,a in zip(qt,pt)]),"forced_timing":np.array([list(project(dict(zip(JOINT_KEYS,z)),winner_p_a=a,finish_p=1-b).values()) for z,a,b in zip(qt,pt,gt)])}
        for label,flag in (("conditional_only",False),("conditional_timing",True)):
            model=conditional_fit(pp,qq,gg,y,train,flag)
            z=conditional_apply(model,pt,qt,gt,flag)
            flip=conditional_apply(model,1-pt,qt[:,[3,4,5,0,1,2]],gt,flag)
            np.testing.assert_allclose(z,flip[:,[3,4,5,0,1,2]],atol=1e-12,rtol=0)
            arms[label]=z
        result={}
        for arm,z in arms.items():
            require(np.isfinite(z).all() and (z>0).all() and np.allclose(z.sum(1),1),"Mass")
            if arm!="raw":np.testing.assert_allclose(z[:,:3].sum(1),pt,atol=1e-10,rtol=0)
            result[arm]=compact(f,z,pt)
            result[arm]["yearly"]={str(yr):{k:v for k,v in compact(f.loc[ix],z[ix],pt[ix]).items() if k in ("n","logloss","exact_hits","exact_by_method","decision_brier")} for yr in sorted(f.year.unique()) for ix in [f.year.to_numpy()==yr]}
            side=(pt<.5).astype(int);pick=side*3+z.reshape(-1,2,3)[i,side].argmax(1)
            for j in range(len(f)):
                outrows.append(dict(fight_key=f.fight_key.iloc[j],date=f.date.iloc[j],event=f.event.iloc[j],model=name,arm=arm,actual=int(yt[j]),pick=int(pick[j]),winner_probability=float(pt[j]),six_probabilities=json.dumps(z[j].tolist())))
        a=result["winner_aligned"];b=result["conditional_only"];c=result["conditional_timing"]
        checks=dict(incremental_logloss=c["logloss"]<min(a["logloss"],b["logloss"]),incremental_exact=c["exact_hits"]>max(a["exact_hits"],b["exact_hits"]),submission_not_worse=c["exact_by_method"]["SUB"]>=max(a["exact_by_method"]["SUB"],b["exact_by_method"]["SUB"]),yearly_logloss=all(c["yearly"][k]["logloss"]<b["yearly"][k]["logloss"] for k in c["yearly"]))
        report["models"][name]=dict(arms=result,checks=checks,research_screen_passed=all(checks.values()))
        print("CONDITIONAL_METHOD_RESULT",json.dumps({"model":name,"arms":{k:{x:v for x,v in m.items() if x in ("n","winner_hits","exact_hits","double_chance_hits","logloss","brier","decision_brier","exact_by_method","method_counts","top","yearly")} for k,m in result.items()},"checks":checks},allow_nan=False))
    out=Path("conditional_method_research");out.mkdir(exist_ok=False)
    pd.DataFrame(outrows).to_csv(out/"forecasts.csv",index=False)
    report["forecast_sha256"]=hashlib.sha256((out/"forecasts.csv").read_bytes()).hexdigest()
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
if __name__=="__main__":main()
