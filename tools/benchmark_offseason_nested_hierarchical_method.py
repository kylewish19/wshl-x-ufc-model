"""Nested hierarchical conditional method heads with fixed archived winner marginals."""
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
def split_targets(f,kind):
    win=f.win.to_numpy()==1
    method=f.fight_method.to_numpy()
    if kind=="finish_first":
        return [(win,(method!="DEC").astype(int)),(win&(method!="DEC"),(method=="SUB").astype(int))]
    if kind=="submission_first":
        return [(win,(method=="SUB").astype(int)),(win&(method!="SUB"),(method=="KO_TKO").astype(int))]
    raise ValueError(kind)
def tune_heads(xt,ft,xv,fv,grid,kind):
    training=split_targets(ft,kind);validation=split_targets(fv,kind)
    selected=[];audit=[]
    for (tr,y),(va,v) in zip(training,validation,strict=True):
        assert len(np.unique(y[tr]))==len(np.unique(v[va]))==2
        losses={}
        for c in grid:
            h=fit_c(xt[tr],y[tr],c)
            losses[str(c)]=logloss(v[va],predict(h,xv[va],[0,1]))
        chosen=min(grid,key=lambda c:(losses[str(c)],c))
        selected.append(chosen)
        audit.append(dict(train_rows=int(tr.sum()),validation_rows=int(va.sum()),train_positive=int(y[tr].sum()),validation_positive=int(v[va].sum()),losses=losses,chosen_C=chosen))
    return selected,audit
def hierarchy(a,b,kind):
    if kind=="finish_first":
        m=np.c_[a*(1-b),a*b,1-a]
    elif kind=="submission_first":
        m=np.c_[(1-a)*b,a,(1-a)*(1-b)]
    else:raise ValueError(kind)
    assert np.isfinite(m).all() and (m>=0).all() and np.allclose(m.sum(1),1)
    return m
def fit_hierarchy(xt,ft,xv,params,kind):
    heads=[]
    for (mask,y),c in zip(split_targets(ft,kind),params,strict=True):
        heads.append(predict(fit_c(xt[mask],y[mask],c),xv,[0,1])[:,1])
    return hierarchy(*heads,kind).reshape(-1,2,3)
def synthetic():
    for kind in ("finish_first","submission_first"):
        a=np.array([0.,.4,1.]);b=np.array([0.,.25,1.])
        m=hierarchy(a,b,kind)
        np.testing.assert_allclose(m.sum(1),1)
        if kind=="finish_first":np.testing.assert_allclose(m[:,2],1-a)
        else:np.testing.assert_allclose(m[:,1],a)
    return True
def main():
    a=argparse.ArgumentParser()
    for k in ("matrix","baseline","nested","architecture","rates","output"):a.add_argument("--"+k,type=Path,required=True)
    a=a.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    cfg=ROOT/"research/config/2027_nested_hierarchical_method_v1.json";reg=read(cfg)
    rec=read(ROOT/reg["source_receipt"]);v1=read(ROOT/reg["v1_receipt"]);v3=read(ROOT/reg["nested_receipt"])
    ar=read(ROOT/reg["architecture_receipt"]);ba=read(a.architecture/"manifest.json")
    for k,v in ar["report"].items():assert ba[k]==v,k
    assert sha(a.architecture/"forecasts.csv")==ba["forecast_sha256"]
    assert synthetic()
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
    assert digest(matrix(f,base+gr+kd+rp+ss+sr+oq+cp+dv))==m["feature_matrix_sha256"]==ba["matrix_sha256"]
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
    arms={"hier_finish_first":(full+dv,list(range(456)),"finish_first"),"hier_submission_first":(full+dv,list(range(456)),"submission_first")}
    assert len(full)==581 and len(cp)==110 and len(dv)==107
    assert len(both)==158 and len(ss)==60 and len(sr)==76 and len(rp)==132 and len(oq)==45
    frozen=csv(a.baseline/"forecasts.csv");frozen=frozen[frozen.arm=="combined_both"].reset_index(drop=True)
    assert len(frozen)==2570 and not frozen.fight_id.duplicated().any()
    frozen3=csv(a.nested/"forecasts.csv");frozen3=frozen3[frozen3.arm=="expanded_tuned"].reset_index(drop=True)
    assert len(frozen3)==2065 and not frozen3.fight_id.duplicated().any()
    frozen4=csv(a.architecture/"forecasts.csv");frozen4=frozen4[frozen4.arm=="factorized_1144"].reset_index(drop=True)
    assert len(frozen4)==2065 and not frozen4.fight_id.duplicated().any()
    records=[];yearly={};drift={};tuning={}
    grid=reg["grid"];assert grid==[.0001,.0003,.001,.003,.01]
    with threadpool_limits(limits=1):
        for year in reg["outer_years"]:
            train=f[f.date.dt.year<year];test=f[f.date.dt.year==year]
            assert train.date.max()<test.date.min()
            assert np.array_equal(test.fight_id.to_numpy()[::2],test.fight_id.to_numpy()[1::2])
            assert np.array_equal(test.fighter.to_numpy()[::2],test.opponent.to_numpy()[1::2])
            w=train[train.win==1]
            for u,v in pairs:assert np.array_equal(matrix(train,[u]),matrix(train,[v]),equal_nan=True),(year,u,v)
            drift[str(year)]={v:int((~(test[u].eq(test[v])|(test[u].isna()&test[v].isna()))).sum()) for u,v in pairs}
            y=((1-test.win.to_numpy()[::2])*3+np.array([METHODS.index(v) for v in test.fight_method.to_numpy()[::2]])).astype(int)
            ident=test.iloc[::2][["fight_id","date","event","fighter","opponent"]].reset_index(drop=True)
            z=frozen[frozen.date.dt.year==year].reset_index(drop=True)
            pd.testing.assert_frame_equal(ident,z[ident.columns])
            assert np.array_equal(y,z.actual_joint_class.to_numpy())
            pp=z.p_a.to_numpy(float);qq=z[JOINT].to_numpy(float)
            z3=frozen3[frozen3.date.dt.year==year].reset_index(drop=True)
            pd.testing.assert_frame_equal(ident,z3[ident.columns]);assert np.array_equal(y,z3.actual_joint_class.to_numpy())
            z4=frozen4[frozen4.date.dt.year==year].reset_index(drop=True)
            pd.testing.assert_frame_equal(ident,z4[ident.columns]);assert np.array_equal(y,z4.actual_joint_class.to_numpy())
            fixed_p=z4.p_a.to_numpy(float)
            predictions={"v1":(pp,qq),"expanded_tuned":(z3.p_a.to_numpy(float),z3[JOINT].to_numpy(float)),"factorized_1144":(fixed_p,z4[JOINT].to_numpy(float))}
            tr=years<year;te=years[ix]==year
            rt=rates_train[tr];rv=rates_test[te]
            assert digest(rt)==rm["folds"][str(year)]["training_asof_sha256"]
            assert digest(rv)==rm["folds"][str(year)]["frozen_test_sha256"]
            assert len(rt)==len(train) and len(rv)==len(test)
            inner=year-1;it=years<inner;iv=years[ix]==inner
            ft=f[it];fv=f[years==inner]
            ri=rates_train[it];rj=rates_test[iv]
            assert digest(ri)==rm["folds"][str(inner)]["training_asof_sha256"]
            assert digest(rj)==rm["folds"][str(inner)]["frozen_test_sha256"]
            assert ft.date.max()<fv.date.min() and fv.date.max()<test.date.min()
            tuning[str(year)]={}
            for name,(cols,rate_idx,architecture) in arms.items():
                xt=np.ascontiguousarray(np.c_[matrix(train,cols),rt[:,rate_idx]],dtype=np.float64)
                xv=np.ascontiguousarray(np.c_[matrix(test,cols),rv[:,rate_idx]],dtype=np.float64)
                xi=np.ascontiguousarray(np.c_[matrix(ft,cols),ri[:,rate_idx]],dtype=np.float64)
                xj=np.ascontiguousarray(np.c_[matrix(fv,cols),rj[:,rate_idx]],dtype=np.float64)
                params,losses=tune_heads(xi,ft,xj,fv,grid,architecture)
                tuning[str(year)][name]=dict(head_C=params,validation_year=inner,trial_losses=losses)
                mm=fit_hierarchy(xt,train,xv,params,architecture)
                p=fixed_p.copy()
                q=np.c_[p[:,None]*mm[:,0],(1-p[:,None])*mm[:,1]]
                assert np.array_equal(p,fixed_p)
                predictions[name]=(p,q)
            yearly[str(year)]={"train_fights":len(train)//2,"test_fights":len(y),"arms":{}}
            for name,(p,q) in predictions.items():
                assert np.isfinite(q).all() and (q>=0).all() and np.allclose(q.sum(1),1) and np.allclose(q[:,:3].sum(1),p)
                yearly[str(year)]["arms"][name]=scores(y,p,q)[0]
                zz=ident.copy();zz["scheduled_rounds"]=test.iloc[::2].scheduled_rounds.to_numpy();zz["arm"]=name;zz["actual_joint_class"]=y;zz["p_a"]=p
                for i,k in enumerate(JOINT):zz[k]=q[:,i]
                records.append(zz)
            print("NESTED_HIERARCHICAL_METHOD_YEAR",year,json.dumps(yearly[str(year)],allow_nan=False),flush=True)
    rows=pd.concat(records,ignore_index=True)
    canonical=rows[rows.arm=="v1"].reset_index(drop=True);assert len(canonical)==2065
    y=canonical.actual_joint_class.to_numpy(int);f=canonical[["fight_id","date","event"]]
    summary={};hits={}
    for name,z in rows.groupby("arm"):
        z=z.reset_index(drop=True)
        pd.testing.assert_frame_equal(z[f.columns],f)
        assert np.array_equal(y,z.actual_joint_class.to_numpy())
        summary[name],hits[name]=metrics(f,y,z.p_a.to_numpy(float),z[JOINT].to_numpy(float))
    assert all(v["n"]==2065 for v in summary.values())
    for name,fr in (("v1",frozen),("expanded_tuned",frozen3),("factorized_1144",frozen4)):
        z=fr[fr.date.dt.year.isin(reg["outer_years"])].reset_index(drop=True)
        assert len(z)==2065
        expected,_=metrics(f,y,z.p_a.to_numpy(float),z[JOINT].to_numpy(float))
        assert expected==summary[name]
    comparisons={}
    for name in summary:
        if name=="v1":continue
        c=summary[name];v=summary["v1"];ci=paired_ci(f,hits[name]-hits["v1"]);gain=c["accuracy"]-v["accuracy"]
        checks=dict(exact_gain=gain>=.01,paired_lower=ci[0]>0,logloss=c["logloss"]<=v["logloss"],brier=c["brier"]<=v["brier"],winner_accuracy=c["winner_hits"]>=v["winner_hits"]-.01*len(y),winner_logloss=c["winner_logloss"]<=v["winner_logloss"]+.005,sub_recall=c["methods"]["SUB"]["exact_recall"]>=v["methods"]["SUB"]["exact_recall"]-.01,double_chance=c["dc_hits"]>=v["dc_hits"]-.01*len(y))
        comparisons[name]=dict(exact_gain=gain,paired_ci95=ci,logloss_delta=c["logloss"]-v["logloss"],brier_delta=c["brier"]-v["brier"],checks=checks,passed=all(checks.values()))
    paired={}
    for left,right in (("hier_finish_first","factorized_1144"),("hier_submission_first","factorized_1144"),("hier_submission_first","hier_finish_first")):
        paired[left+"_vs_"+right]=dict(exact_delta=summary[left]["accuracy"]-summary[right]["accuracy"],paired_ci95=paired_ci(f,hits[left]-hits[right]),logloss_delta=summary[left]["logloss"]-summary[right]["logloss"],brier_delta=summary[left]["brier"]-summary[right]["brier"])
    conditional={}
    for name,z in rows.groupby("arm"):
        y0=z.actual_joint_class.to_numpy(int);q=z[JOINT].to_numpy(float).reshape(-1,2,3)
        conditional_p=q[np.arange(len(y0)),y0//3,:];conditional_p=conditional_p/conditional_p.sum(1,keepdims=True)
        conditional[name]=dict(actual_winner_conditional_logloss=logloss(y0%3,conditional_p),actual_winner_conditional_brier=float(((conditional_p-np.eye(3)[y0%3])**2).sum(1).mean()),actual_winner_conditional_accuracy=float((conditional_p.argmax(1)==y0%3).mean()),actual_winner_conditional_sub_recall=float((conditional_p[y0%3==1].argmax(1)==1).mean()))
    assert summary["hier_finish_first"]["winner_hits"]==summary["hier_submission_first"]["winner_hits"]==summary["factorized_1144"]["winner_hits"]
    format_scores={}
    for name,z in rows.groupby("arm"):
        format_scores[name]={}
        for n in (3,5):
            g=z[z.scheduled_rounds==n]
            assert len(g)>0
            format_scores[name][str(n)]=scores(g.actual_joint_class.to_numpy(int),g.p_a.to_numpy(float),g[JOINT].to_numpy(float))[0]
    rows.to_csv(a.output/"forecasts.csv",index=False,float_format="%.17g")
    report=dict(schema="WSHLX_NESTED_HIERARCHICAL_METHOD_BENCHMARK_RESULT_V1",config_sha256=sha(cfg),matrix_sha256=m["feature_matrix_sha256"],baseline_forecast_sha256=b["forecast_sha256"],n=len(y),feature_counts={"v1":158,"expanded_tuned":1037,"factorized_1144":1144,**{k:len(v[0])+len(v[1]) for k,v in arms.items()}},nested_tuning=tuning,rate_training_sha256=rm["training_asof_sha256"],rate_frozen_evaluation_sha256=rm["frozen_evaluation_sha256"],summary=summary,conditional_method_scores=conditional,fixed_winner_forecast_sha256=ba["forecast_sha256"],comparisons=comparisons,combined_vs_diagnostic=paired,format_scores=format_scores,yearly=yearly,duplicate_drift=drift,forecast_sha256=sha(a.output/"forecasts.csv"),screen_passed=comparisons["hier_finish_first"]["passed"],monte_carlo_used=False,production_migrated=False,prospective_credit=0,limits=reg["limits"])
    with (a.output/"manifest.json").open("x") as h:json.dump(report,h,indent=2,allow_nan=False)
    print("NESTED_HIERARCHICAL_METHOD",json.dumps({k:v for k,v in report.items() if k!="yearly"},allow_nan=False))
if __name__=="__main__":main()
