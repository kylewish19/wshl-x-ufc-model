"""Matched modern-era regional feature ablation with identical cohorts and nested selection."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
import warnings
from audit_offseason_baseline_reproducibility import matrix,digest,order
from benchmark_offseason_grappling_count_ablation import fit,predict,scores,paired_ci,METHODS,KEY
ROOT=Path(__file__).resolve().parents[1]
JOINT=["A_KO","A_SUB","A_DEC","B_KO","B_SUB","B_DEC"]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def csv(p):return pd.read_csv(p,parse_dates=["date"],float_precision="round_trip")
def metrics(f,y,p,q):
    s,h,c=scores(y,p,q)
    cards=[g for _,g in f.assign(hit=h,confidence=c).sort_values(["date","event","confidence","fight_id"],ascending=[True,True,False,True]).groupby(["date","event"]) if 11<=len(g)<=14]
    s["top"]={str(k):dict(cards=len(cards),picks=k*len(cards),hits=int(sum(g.head(k).hit.sum() for g in cards)),perfect_cards=int(sum(g.head(k).hit.all() for g in cards))) for k in (2,3,5)}
    return s,h
def fit_c(x,y,c):
    with warnings.catch_warnings():
        warnings.simplefilter("error",ConvergenceWarning)
        return make_pipeline(SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True),
            StandardScaler(),LogisticRegression(C=c,max_iter=5000,random_state=23)).fit(x,y)
def logloss(y,p):
    return float(-np.log(np.clip(p[np.arange(len(y)),y],1e-12,1)).mean())
def winner_prediction(model,x):
    a=predict(model,x,[0,1])[:,1].reshape(-1,2)
    return (a[:,0]+1-a[:,1])/2
def tune(xt,ft,xv,fv,grid):
    w=ft.win.to_numpy()==1;v=fv.win.to_numpy()==1
    target=fv.win.to_numpy()[::2].astype(int)
    met=np.array([METHODS.index(m) for m in fv.fight_method.to_numpy()[v]])
    losses={}
    for c in grid:
        W=fit_c(xt,ft.win.to_numpy(),c);M=fit_c(xt[w],ft.fight_method.to_numpy()[w],c)
        p=winner_prediction(W,xv);q=predict(M,xv[v],list(METHODS))
        losses[str(c)]={"winner_logloss":logloss(target,np.c_[1-p,p]),"method_logloss":logloss(met,q)}
    cw=min(grid,key=lambda c:(losses[str(c)]["winner_logloss"],c))
    cm=min(grid,key=lambda c:(losses[str(c)]["method_logloss"],c))
    return cw,cm,losses
SWAP=np.array([3,4,5,0,1,2])
def six_targets(f):
    return (3*(1-f.win.to_numpy(int))+np.array([METHODS.index(m) for m in f.fight_method])).astype(int)
def direct_prediction(model,x):
    z=predict(model,x,list(range(6))).reshape(-1,2,6)
    q=(z[:,0,:]+z[:,1,:][:,SWAP])/2
    return q[:,:3].sum(1),q
def tune_direct(xt,ft,xv,fv,grid):
    y=six_targets(ft);yv=six_targets(fv)[::2]
    assert np.array_equal(y[1::2],SWAP[y[::2]])
    losses={}
    for c in grid:
        _,q=direct_prediction(fit_c(xt,y,c),xv)
        losses[str(c)]={"joint_logloss":logloss(yv,q)}
    chosen=min(grid,key=lambda c:(losses[str(c)]["joint_logloss"],c))
    return chosen,losses
def main():
    a=argparse.ArgumentParser()
    for k in ("matrix","baseline","nested","rates","regional","output"):a.add_argument("--"+k,type=Path,required=True)
    a=a.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    cfg=ROOT/"research/config/2027_regional_matched_era_nested_v1.json";reg=read(cfg)
    rec=read(ROOT/reg["source_receipt"]);v1=read(ROOT/reg["v1_receipt"]);v3=read(ROOT/reg["nested_receipt"])
    m=read(a.matrix/"manifest.json");b=read(a.baseline/"manifest.json");b3=read(a.nested/"manifest.json")
    # Verify complete archived manifests against the logged subset and byte hashes.
    for k,v in rec["report"].items():assert m[k]==v,k
    for k,v in v1["report"].items():assert b[k]==v,k
    for k,v in v3["report"].items():assert b3[k]==v,k
    assert sha(a.nested/"forecasts.csv")==b3["forecast_sha256"]
    for k,v in m["files"].items():assert sha(a.matrix/k)==v
    assert sha(a.baseline/"forecasts.csv")==b["forecast_sha256"]
    x=csv(a.matrix/"features.csv");labels=csv(a.matrix/"labels.csv")
    pd.testing.assert_frame_equal(x[KEY],labels[KEY]);assert not x.duplicated(KEY).any()
    f=order(x.merge(labels,on=KEY,validate="one_to_one"))
    blocks=m["blocks"];base=blocks["core_numeric"];gr=blocks["grappling"];kd=blocks["knockdown"]
    rp=blocks["round_progression"]
    ss=blocks["striking_style"];sr=blocks["striking_opponent_residual"]
    assert digest(matrix(f,base+gr+kd))==b["matrix_sha256"]
    oq=blocks["opponent_quality"]
    cp=blocks["career_progression"];dv=blocks["division_history"]
    career=read(ROOT/reg["career_receipt"])["report"]
    assert digest(matrix(f,base+gr+kd+rp+ss+sr+oq))==career["prior_matrix_sha256"]
    assert digest(matrix(f,base+gr+kd+rp+ss+sr+oq+cp))==m["prior_matrix_sha256"]==career["feature_matrix_sha256"]==b3["matrix_sha256"]
    assert digest(matrix(f,base+gr+kd+rp+ss+sr+oq+cp+dv))==m["feature_matrix_sha256"]
    rr=read(ROOT/reg["rate_receipt"]);rm=read(a.rates/"manifest.json")
    for k,v in rr["report"].items():assert rm[k]==v,k
    for k,v in rm["files"].items():assert sha(a.rates/k)==v
    assert rm["prior_matrix_sha256"]==career["prior_matrix_sha256"] and rm["prior_labels_sha256"]==m["files"]["labels.csv"]
    pd.testing.assert_frame_equal(f[KEY].reset_index(drop=True),csv(a.rates/"keys.csv"))
    with np.load(a.rates/"conditional_rates.npz",allow_pickle=False) as z:
        rates_train=z["training_asof"];rates_test=z["frozen_evaluation"];ix=z["evaluation_indices"]
    assert rates_train.shape==(17196,456) and rates_test.shape==(5140,456)
    assert digest(rates_train)==rm["training_asof_sha256"] and digest(rates_test)==rm["frozen_evaluation_sha256"]
    years=f.date.dt.year.to_numpy()
    assert np.array_equal(ix,np.flatnonzero(years>=2022))
    assert len(rm["columns"])==456 and len(set(rm["columns"]))==456
    from wshlx_ufc.historical_rates import DEFAULT_SPLITS
    numeric=[i for i,k in enumerate(rm["columns"]) if any(k.startswith("cr_"+s.name+"_") and k[len("cr_"+s.name+"_"):] in ("win_ko","win_sub","win_dec","loss_ko","loss_sub","loss_dec","log_prior_bucket_n","missing_bucket") for s in DEFAULT_SPLITS)]
    assert len(numeric)==288
    assert (f.groupby("fight_id").size()==2).all() and (f.groupby("fight_id").win.sum()==1).all()
    assert len(f)==17196 and len(base)==95
    pairs=[("gr_measured_bouts","kdexp_measured_bouts"),("gr_measured_minutes","kdexp_minutes"),("gr_opp_measured_bouts","kdexp_opp_measured_bouts"),("gr_opp_measured_minutes","kdexp_opp_minutes")]
    drop=["kdexp_measured_bouts","kdexp_minutes","kdexp_opp_measured_bouts","kdexp_opp_minutes"]
    assert set(y for _,y in pairs)==set(drop)
    both=base+gr+[k for k in kd if k not in drop]
    full=both+rp+ss+sr+oq+cp
    regional_receipt=read(ROOT/reg["regional_receipt"]);regional_manifest=read(a.regional/"manifest.json")
    for k,v in regional_receipt["report"].items():assert regional_manifest[k]==v,k
    assert sha(a.regional/"regional_features.csv")==regional_manifest["feature_sha256"]
    assert regional_manifest["prior_matrix_sha256"]==career["prior_matrix_sha256"]
    g=csv(a.regional/"regional_features.csv")
    pd.testing.assert_frame_equal(f[KEY].reset_index(drop=True),g[KEY])
    rc=[k for k in g if k not in KEY];assert len(rc)==32 and not set(rc)&set(f)
    flag="reg_externally_vetted_UFC_identity";opp_flag="reg_opp_externally_vetted_UFC_identity"
    eligible=(g[flag].eq(1)&g[opp_flag].eq(1)).to_numpy()
    assert np.array_equal(eligible[::2],eligible[1::2]) and eligible.sum()==5036
    assert not eligible[years<2021].any()
    expected={int(k):v.get("verified",0) for k,v in regional_manifest["byyear"].items()}
    for yr,n in expected.items():assert (eligible&(years==yr)).sum()==2*n,(yr,n)
    f=pd.concat([f,g[rc]],axis=1)
    assert len(full)==581 and len(dv)==107
    arms={"compact_control":(both,[]),"compact_regional":(both+rc,[]),
          "full_control":(full+dv,list(range(456))),"full_regional":(full+dv+rc,list(range(456)))}
    records=[];yearly={};tuning={}
    grid=reg["grid"];assert grid==[.0001,.001,.01,.1]
    with threadpool_limits(limits=1):
        for year in reg["outer_years"]:
            inner=year-1
            tr=(years<year);te=(years[ix]==year)
            it=(years<inner);iv=(years[ix]==inner)
            rt=rates_train[tr];rv=rates_test[te];ri=rates_train[it];rj=rates_test[iv]
            for yy,arr,kind in ((year,rt,"training_asof"),(year,rv,"frozen_test"),(inner,ri,"training_asof"),(inner,rj,"frozen_test")):
                assert digest(arr)==rm["folds"][str(yy)][kind+"_sha256"]
            train=f[tr&eligible];test=f[(years==year)&eligible];ft=f[it&eligible];fv=f[(years==inner)&eligible]
            rt=rt[eligible[tr]];rv=rv[eligible[ix][te]];ri=ri[eligible[it]];rj=rj[eligible[ix][iv]]
            assert len(rt)==len(train) and len(rv)==len(test) and len(ri)==len(ft) and len(rj)==len(fv)
            assert ft.date.max()<fv.date.min() and fv.date.max()<test.date.min()
            for frame in (train,test,ft,fv):
                assert np.array_equal(frame.fight_id.to_numpy()[::2],frame.fight_id.to_numpy()[1::2])
                assert np.array_equal(frame.fighter.to_numpy()[::2],frame.opponent.to_numpy()[1::2])
            w=train.win.to_numpy()==1
            y=six_targets(test)[::2]
            ident=test.iloc[::2][["fight_id","date","event","fighter","opponent"]].reset_index(drop=True)
            tuning[str(year)]={}
            yearly[str(year)]=dict(train_fights=len(train)//2,inner_train_fights=len(ft)//2,inner_validation_fights=len(fv)//2,test_fights=len(y),arms={})
            for name,(cols,rate_idx) in arms.items():
                xt=np.ascontiguousarray(np.c_[matrix(train,cols),rt[:,rate_idx]],dtype=np.float64)
                xv=np.ascontiguousarray(np.c_[matrix(test,cols),rv[:,rate_idx]],dtype=np.float64)
                xi=np.ascontiguousarray(np.c_[matrix(ft,cols),ri[:,rate_idx]],dtype=np.float64)
                xj=np.ascontiguousarray(np.c_[matrix(fv,cols),rj[:,rate_idx]],dtype=np.float64)
                cw,cm,losses=tune(xi,ft,xj,fv,grid)
                tuning[str(year)][name]=dict(winner_C=cw,method_C=cm,validation_year=inner,trial_losses=losses)
                W=fit_c(xt,train.win.to_numpy(),cw)
                M=fit_c(xt[w],train.fight_method.to_numpy()[w],cm)
                p=winner_prediction(W,xv)
                mm=predict(M,xv,list(METHODS)).reshape(-1,2,3)
                q=np.c_[p[:,None]*mm[:,0],(1-p[:,None])*mm[:,1]]
                assert np.isfinite(q).all() and (q>=0).all() and np.allclose(q.sum(1),1)
                yearly[str(year)]["arms"][name]=scores(y,p,q)[0]
                zz=ident.copy();zz["scheduled_rounds"]=test.iloc[::2].scheduled_rounds.to_numpy()
                zz["min_ufc_fights"]=np.minimum(test.iloc[::2].ufc_fights.to_numpy(),test.iloc[::2].opp_ufc_fights.to_numpy())
                zz["arm"]=name;zz["actual_joint_class"]=y;zz["p_a"]=p
                zz[JOINT]=q;records.append(zz)
            print("REGIONAL_MATCHED_YEAR",year,json.dumps(yearly[str(year)],allow_nan=False),flush=True)
    rows=pd.concat(records,ignore_index=True);summary={};hits={};strata={};base=None
    keys=["fight_id","date","event","fighter","opponent","scheduled_rounds","min_ufc_fights","actual_joint_class"]
    for name,z in rows.groupby("arm"):
        z=z.reset_index(drop=True);assert len(z)==1675
        if base is None:base=z[keys].copy()
        pd.testing.assert_frame_equal(base,z[keys])
        y=z.actual_joint_class.to_numpy(int)
        summary[name],hits[name]=metrics(z,y,z.p_a.to_numpy(float),z[JOINT].to_numpy(float))
        strata[name]={}
        masks={"3_round":z.scheduled_rounds==3,"5_round":z.scheduled_rounds==5,"debutant":z.min_ufc_fights==0,"limited_1_to_3":z.min_ufc_fights.between(1,3),"both_4_plus":z.min_ufc_fights>=4}
        for group,mask in masks.items():
            v=z[mask]
            if len(v):strata[name][group]=scores(v.actual_joint_class.to_numpy(int),v.p_a.to_numpy(float),v[JOINT].to_numpy(float))[0]
    comparisons={}
    for name,ref in (("compact_regional","compact_control"),("full_regional","full_control")):
        c,b0=summary[name],summary[ref];ci=paired_ci(base,hits[name]-hits[ref]);gain=c["accuracy"]-b0["accuracy"];n=c["n"]
        checks=dict(exact_gain=gain>=.01,paired_lower=ci[0]>0,logloss=c["logloss"]<=b0["logloss"],brier=c["brier"]<=b0["brier"],winner_accuracy=c["winner_hits"]>=b0["winner_hits"]-.01*n,winner_logloss=c["winner_logloss"]<=b0["winner_logloss"]+.005,sub_recall=c["methods"]["SUB"]["exact_recall"]>=b0["methods"]["SUB"]["exact_recall"]-.01,double_chance=c["dc_hits"]>=b0["dc_hits"]-.01*n)
        comparisons[name]=dict(reference=ref,exact_gain=gain,paired_ci95=ci,logloss_delta=c["logloss"]-b0["logloss"],brier_delta=c["brier"]-b0["brier"],checks=checks,passed=all(checks.values()))
    rows.to_csv(a.output/"forecasts.csv",index=False,float_format="%.17g")
    report=dict(schema="WSHLX_REGIONAL_MATCHED_ERA_NESTED_RESULT_V1",config_sha256=sha(cfg),matrix_sha256=m["feature_matrix_sha256"],regional_feature_sha256=regional_manifest["feature_sha256"],rate_training_sha256=rm["training_asof_sha256"],rate_frozen_evaluation_sha256=rm["frozen_evaluation_sha256"],eligible_fights=int(eligible.sum()//2),n=1675,feature_counts={k:len(v[0])+len(v[1]) for k,v in arms.items()},summary=summary,comparisons=comparisons,yearly=yearly,strata=strata,nested_tuning=tuning,forecast_sha256=sha(a.output/"forecasts.csv"),screen_passed=comparisons["full_regional"]["passed"],production_migrated=False,prospective_credit=0,limits=reg["limits"])
    (a.output/"manifest.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("REGIONAL_MATCHED_ERA",json.dumps({k:v for k,v in report.items() if k not in ("yearly","strata")},allow_nan=False))
if __name__=="__main__":main()
