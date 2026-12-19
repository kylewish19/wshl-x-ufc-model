"""Isolated final 2027 research refit. Not a Stage A feature builder."""
import argparse,json,platform
from pathlib import Path
import numpy as np
import pandas as pd
import joblib,sklearn,scipy
from threadpoolctl import threadpool_limits
from benchmark_offseason_nested_architecture import ROOT,JOINT,sha,read,csv,fit_c,winner_prediction,direct_prediction,six_targets
from benchmark_offseason_grappling_count_ablation import fit,predict,METHODS,KEY
from benchmark_offseason_nested_elastic_net import fit_elastic
from benchmark_offseason_nested_gradient_boosting import fit_boost,prob
from benchmark_offseason_nested_hierarchical_method import split_targets,hierarchy
from benchmark_offseason_comprehensive_timing import predict_time,STATES
from benchmark_offseason_winner_method_timing_coherence import coherent
from benchmark_offseason_chronological_ensemble import pool
from audit_offseason_baseline_reproducibility import matrix,digest,order
from refit_ufc335_research_heads import load
from wshlx_ufc.historical_strict_day_shadow import build_strict_day_perspective_rows
from wshlx_ufc.conditional_rate_shadow import buckets,states,FIELDS,ALPHA
def verified(path,receipt):
    m=read(path/"manifest.json");r=read(ROOT/receipt)
    for k,v in r["report"].items():assert m[k]==v,(receipt,k)
    return m
def make_tables(b,y):
    hot=np.eye(6)[y];p=(hot.sum(0)+1)/(len(y)+6)
    tabs={}
    for name in b:
        s=pd.DataFrame(hot).assign(bucket=b[name].to_numpy()).groupby("bucket",observed=True).sum()
        tabs[name]={str(k):v.tolist() for k,v in zip(s.index,s.to_numpy())}
    return dict(prior=p.tolist(),tables=tabs,alpha=ALPHA,columns=["cr_"+k+"_"+v for k in b for v in FIELDS],rows=len(y))
def encode_tables(b,t):
    prior=np.array(t["prior"]);out=[]
    assert list(b.columns)==list(t["tables"])
    for name in b:
        vals=b[name];tab=t["tables"][name]
        cnt=np.array([tab.get(str(k),[0]*6) if pd.notna(k) else [0]*6 for k in vals],float)
        n=cnt.sum(1)
        out.append(np.c_[(cnt+t["alpha"]*prior)/(n[:,None]+t["alpha"]),np.log1p(n),vals.isna().to_numpy()])
    z=np.concatenate(out,axis=1)
    assert np.isfinite(z).all() and np.allclose(z.reshape(len(z),57,8)[:,:,:6].sum(2),1)
    return z
def inputs(frame,rate,cols,ridx):
    return np.ascontiguousarray(np.c_[matrix(frame,cols),rate[:,ridx]],dtype=np.float64)
def component(bundle,name,x):
    h=bundle[name];kind=h["kind"]
    if kind=="direct":return direct_prediction(h["joint"],x)
    if kind=="boost":
        a=prob(h["winner"],x,[0,1])[:,1].reshape(-1,2)
        p=(a[:,0]+1-a[:,1])/2
        m=prob(h["method"],x,list(METHODS)).reshape(-1,2,3)
    elif kind=="hier":
        p=winner_prediction(bundle["factorized_1144"]["winner"],x)
        a,b=[predict(v,x,[0,1])[:,1] for v in h["heads"]]
        m=hierarchy(a,b,h["hierarchy"]).reshape(-1,2,3)
    else:
        p=winner_prediction(h["winner"],x)
        m=predict(h["method"],x,list(METHODS)).reshape(-1,2,3)
    q=np.c_[p[:,None]*m[:,0],(1-p[:,None])*m[:,1]]
    assert np.isfinite(q).all() and (q>=0).all() and np.allclose(q.sum(1),1)
    return p,q
def main():
    ap=argparse.ArgumentParser()
    for k in ("dataset","matrix","rates","regional","timing","plan","output"):ap.add_argument("--"+k,type=Path,required=True)
    a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    plan=verified(a.plan,"reports/model_health/2026-12-18_PROSPECTIVE_FIT_PLAN_VERIFIED.json")
    cfg=ROOT/"research/config/2027_prospective_panel_protocol_v1.json";reg=read(cfg)
    assert sha(cfg)==plan["protocol_sha256"]
    for k,v in reg["sources"].items():assert sha(ROOT/v)==plan["receipt_sha256"][k]
    m=verified(a.matrix,"reports/model_health/2026-12-17_DIVISION_HISTORY_LABEL_REVISION_VERIFIED.json")
    rm=verified(a.rates,"reports/model_health/2026-12-15_COMPREHENSIVE_CONDITIONAL_RATE_BLOCK_VERIFIED.json")
    gm=verified(a.regional,"reports/model_health/2026-12-15_RECOVERED_REGIONAL_BLOCK_VERIFIED.json")
    tm=verified(a.timing,"reports/model_health/2026-12-18_COMPREHENSIVE_TIMING_VERIFIED.json")
    for root,man in ((a.matrix,m),(a.rates,rm),(a.timing,tm)):
        for k,v in man["files"].items():assert sha(root/k)==v,k
    assert sha(a.regional/"regional_features.csv")==gm["feature_sha256"]
    x=csv(a.matrix/"features.csv");lab=csv(a.matrix/"labels.csv")
    pd.testing.assert_frame_equal(x[KEY],lab[KEY])
    f=order(x.merge(lab,on=KEY,validate="one_to_one"))
    assert len(f)==17196 and f.fight_id.nunique()==8598
    assert f.date.max()==pd.Timestamp(plan["history_through"])
    assert (f.groupby("fight_id").win.sum()==1).all()
    assert np.array_equal(f.fight_id.to_numpy()[::2],f.fight_id.to_numpy()[1::2])
    assert np.array_equal(f.fighter.to_numpy()[::2],f.opponent.to_numpy()[1::2])
    blocks=m["blocks"];cols=sum(blocks.values(),[])
    assert digest(matrix(f,cols))==m["feature_matrix_sha256"]
    pd.testing.assert_frame_equal(f[KEY],csv(a.rates/"keys.csv"))
    with np.load(a.rates/"conditional_rates.npz",allow_pickle=False) as z:
        rt=z["training_asof"];rv=z["frozen_evaluation"];ix=z["evaluation_indices"]
    assert rt.shape==(17196,456) and digest(rt)==rm["training_asof_sha256"]
    assert digest(rv)==rm["frozen_evaluation_sha256"]
    assert rm["prior_labels_sha256"]==m["files"]["labels.csv"]
    t,_=load(a.dataset,reg["dataset"]["manifest_sha256"])
    original=build_strict_day_perspective_rows(t["events"],t["results"],t["stats"],t["fighters"])
    original=order(original[(original.date.dt.year>=2001)&original.fight_method.isin(METHODS)])
    pd.testing.assert_frame_equal(original[lab.columns],lab)
    assert digest(matrix(original,blocks["core_numeric"]))==digest(matrix(f,blocks["core_numeric"]))
    b=buckets(original);yy=states(original);yr=f.date.dt.year.to_numpy()
    tr=yr<2026;te=yr==2026
    testtable=make_tables(b.loc[tr],yy[tr])
    np.testing.assert_allclose(encode_tables(b.loc[te],testtable),rv[yr[ix]==2026],atol=1e-12)
    tables=make_tables(b,yy);assert tables["columns"]==rm["columns"]
    (a.output/"rate_tables.json").write_text(json.dumps(tables,indent=2,allow_nan=False)+"\n")
    frozen_rates=encode_tables(b,tables)
    drop={"kdexp_measured_bouts","kdexp_minutes","kdexp_opp_measured_bouts","kdexp_opp_minutes"}
    compact=blocks["core_numeric"]+blocks["grappling"]+[k for k in blocks["knockdown"] if k not in drop]
    wide=compact+sum([blocks[k] for k in ("round_progression","striking_style","striking_opponent_residual","opponent_quality","career_progression")],[])
    full=wide+blocks["division_history"]
    assert (len(compact),len(wide),len(full))==(158,581,688)
    specs={n:(compact,[]) if n in ("v1","boost_158") else (wide,list(range(456))) if n in ("expanded_tuned","narrow_1037") else (full,list(range(456))) for n in plan["component_order"]}
    w=f.win.to_numpy()==1;y=f.win.to_numpy();methods=f.fight_method.to_numpy()
    fixed=read(ROOT/"research/config/2027_nested_gradient_boosting_v1.json")["fixed"]
    bundle={};training={}
    with threadpool_limits(limits=1):
        for name in plan["component_order"]:
            c,ri=specs[name];xx=inputs(f,rt,c,ri);p=plan["component_parameters"][name]
            if name=="direct_1144":h=dict(kind="direct",joint=fit_c(xx,six_targets(f),p["joint_C"]))
            elif name.startswith("hier_"):
                kind=name.removeprefix("hier_");heads=[fit_c(xx[mask],target[mask],C) for (mask,target),C in zip(split_targets(f,kind),p["head_C"],strict=True)]
                h=dict(kind="hier",hierarchy=kind,heads=heads)
            elif name.startswith("boost_"):h=dict(kind="boost",winner=fit_boost(xx,y,p["winner_params"],fixed),method=fit_boost(xx[w],methods[w],p["method_params"],fixed))
            elif name=="elastic_1144":h=dict(kind="factorized",winner=fit_elastic(xx,y,p["winner_params"]),method=fit_elastic(xx[w],methods[w],p["method_params"]))
            elif name=="v1":h=dict(kind="factorized",winner=fit(xx,y),method=fit(xx[w],methods[w]))
            else:h=dict(kind="factorized",winner=fit_c(xx,y,p["winner_C"]),method=fit_c(xx[w],methods[w],p["method_C"]))
            bundle[name]=h;training[name]=dict(fights=len(f)//2,features=xx.shape[1],kind=h["kind"])
            print("FINAL_REFIT_HEAD",name,training[name],flush=True)
        g=csv(a.regional/"regional_features.csv");pd.testing.assert_frame_equal(g[KEY],f[KEY])
        rc=[k for k in g if k not in KEY];assert len(rc)==32
        eligible=(g.reg_externally_vetted_UFC_identity.eq(1)&g.reg_opp_externally_vetted_UFC_identity.eq(1)).to_numpy()
        assert eligible.sum()==5036 and np.array_equal(eligible[::2],eligible[1::2])
        f=pd.concat([f,g[rc]],axis=1)
        for name in ("compact_control","compact_regional"):
            c=compact+(rc if name=="compact_regional" else []);specs[name]=(c,[])
            xx=inputs(f.loc[eligible],rt[eligible],c,[]);p=plan["regional_parameters"][name]
            v=w[eligible];bundle[name]=dict(kind="factorized",winner=fit_c(xx,y[eligible],p["winner_C"]),method=fit_c(xx[v],methods[eligible][v],p["method_C"]))
            training[name]=dict(fights=int(eligible.sum()//2),features=len(c),kind="factorized")
        tl=csv(a.timing/"timing_labels.csv")
        assert not tl.duplicated(KEY).any()
        aligned=f[KEY+["scheduled_rounds","fight_method"]].merge(tl,on=KEY+["scheduled_rounds","fight_method"],how="left",validate="one_to_one")
        assert len(aligned)==len(f) and aligned.actual_state.notna().sum()==17056
        timing={}
        for R in (3,5):
            mask=(aligned.scheduled_rounds.eq(R)&aligned.actual_state.notna()).to_numpy()
            assert np.array_equal(mask[::2],mask[1::2])
            xx=inputs(f.loc[mask],rt[mask],compact,[])
            timing[str(R)]=fit_c(xx,aligned.actual_state.to_numpy()[mask].astype(int),plan["compact_timing_C"][str(R)])
            training["timing_"+str(R)]=dict(fights=int(mask.sum()//2),features=158,kind="duration")
        joblib.dump(dict(components=bundle,timing=timing),a.output/"heads.joblib",compress=3)
        saved=joblib.load(a.output/"heads.joblib")
        # Smoke inputs are historical feature rows, deliberately not evaluated as predictions.
        # Include low-experience and missing data examples, and check mirrored input order.
        samples=[]
        for R in (3,5):
            candidates=np.flatnonzero(f.scheduled_rounds.to_numpy()[::2]==R)
            exp=np.minimum(f.ufc_fights.to_numpy()[::2],f.opp_ufc_fights.to_numpy()[::2])
            chosen=list(candidates[np.argsort(exp[candidates],kind="stable")[:3]])+list(candidates[-3:])
            samples.extend(chosen)
        sel=np.array([[2*i,2*i+1] for i in sorted(set(samples))]).ravel()
        rev=np.arange(len(sel)).reshape(-1,2)[:,::-1].ravel()
        ps=[];qs=[]
        for name in plan["component_order"]:
            c,ri=specs[name];xx=inputs(f.iloc[sel],frozen_rates[sel],c,ri)
            p,q=component(bundle,name,xx);p2,q2=component(saved["components"],name,xx)
            np.testing.assert_array_equal(q,q2)
            p2,q2=component(saved["components"],name,xx[rev])
            np.testing.assert_allclose(p2,1-p,atol=1e-12)
            np.testing.assert_allclose(q2,q[:,[3,4,5,0,1,2]],atol=1e-12)
            ps.append(p);qs.append(q)
        q=np.stack(qs,1);p=np.stack(ps,1);mm=q.reshape(-1,len(ps),2,3);mm=mm/mm.sum(3,keepdims=True)
        u,z=pool(q,p,mm,ww=np.array(plan["winner_weights"]["weights"]),wm=np.array(plan["method_weights"]["weights"]))
        R=f.scheduled_rounds.to_numpy()[sel][::2];time=np.zeros((len(R),16))
        for n in (3,5):
            mask=np.repeat(R==n,2)
            xx=inputs(f.iloc[sel[mask]],frozen_rates[sel[mask]],compact,[])
            a0=predict_time(timing[str(n)],xx,n);a1=predict_time(saved["timing"][str(n)],xx,n)
            np.testing.assert_array_equal(a0,a1)
            np.testing.assert_allclose(a0,predict_time(saved["timing"][str(n)],xx[np.arange(len(xx)).reshape(-1,2)[:,::-1].ravel()],n),atol=1e-12)
            time[R==n]=a0
        early=np.array([plan["early_decision"][str(int(r))]["rate"] for r in R])
        zz,tt=coherent(z,time,early,"method_anchor")
        np.testing.assert_array_equal(zz,z)
        assert np.allclose(tt.sum(1),1) and np.allclose(tt[:,15],z[:,[2,5]].sum(1)*(1-early))
        reg_sel=np.flatnonzero(eligible).reshape(-1,2)[-4:].ravel()
        for name in ("compact_control","compact_regional"):
            c,ri=specs[name];xx=inputs(f.iloc[reg_sel],rt[reg_sel],c,ri)
            p,q=component(bundle,name,xx);p2,q2=component(saved["components"],name,xx)
            np.testing.assert_array_equal(q,q2)
            _,q2=component(saved["components"],name,xx[np.arange(len(xx)).reshape(-1,2)[:,::-1].ravel()])
            np.testing.assert_allclose(q2,q[:,[3,4,5,0,1,2]],atol=1e-12)
    schema={name:{"static_columns":c,"rate_indices":ri} for name,(c,ri) in specs.items()}
    schema["timing"]={"static_columns":compact,"rate_indices":[]}
    (a.output/"feature_schema.json").write_text(json.dumps(schema,indent=2)+"\n")
    (a.output/"fit_plan.json").write_text(json.dumps(plan,indent=2,allow_nan=False)+"\n")
    report=dict(schema="WSHLX_2027_ISOLATED_REFIT_RESULT_V1",history_through=plan["history_through"],dataset_manifest_sha256=reg["dataset"]["manifest_sha256"],matrix_sha256=m["feature_matrix_sha256"],rate_training_sha256=rm["training_asof_sha256"],plan_sha256=sha(a.plan/"manifest.json"),training=training,conditional_rate_tables=57,encoder_2026_replay=True,smoke_fights=len(R),regional_smoke_fights=4,serialization_replay=True,mirror_invariance=True,coherence_passed=True,files={k:sha(a.output/k) for k in ("heads.joblib","feature_schema.json","rate_tables.json","fit_plan.json")},versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,scipy=scipy.__version__,joblib=joblib.__version__),model_fit=True,stage_a_ready=False,stage_b_ready=False,real_card_predictions=0,prospective_credit=0,production_migrated=False,limits="Historical feature input smoke tests only, not accuracy or prospective validation. Future as-of feature assembly, exact identities, regional source update, Stage A and B integration remain unverified. No operational promotion.")
    (a.output/"manifest.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("FINAL_ISOLATED_REFIT",json.dumps(report,allow_nan=False))
if __name__=="__main__":main()
