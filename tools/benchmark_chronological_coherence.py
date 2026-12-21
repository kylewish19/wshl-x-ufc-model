"""Fixed coherence ablation on previously examined chronological OOF forecasts.
No training, tuning, sportsbook prices or prospective credit.
"""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
from wshlx_ufc.joint_coherence_shadow import project, JOINT_KEYS
from wshlx_ufc.unified_ensemble import binary_logit_pool, multiclass_log_pool

ROOT=Path(__file__).resolve().parents[1]
DIR=ROOT/"data/unified/historical_oof"
METHODS=("KO","SUB","DEC")

def require(ok, message):
    if not ok: raise ValueError(message)

def metrics(f,q,p):
    y=f.actual_joint_class.to_numpy(int)
    i=np.arange(len(f)); side=(p<.5).astype(int)
    own=q.reshape(-1,2,3)[i,side]
    pick=side*3+own.argmax(1); hit=pick==y
    actual_method=y%3
    dc=(side==y//3)&(own.argmin(1)!=actual_method)
    frame=f[["date","event","fight_key"]].copy()
    frame["hit"]=hit; frame["score"]=q[i,pick]
    cards=[g.sort_values(["score","fight_key"],ascending=[False,True])
           for _,g in frame.groupby(["date","event"]) if 11<=len(g)<=14]
    return dict(n=len(f),winner_hits=int((side==y//3).sum()),
        exact_hits=int(hit.sum()),double_chance_hits=int(dc.sum()),
        logloss=float(-np.log(q[i,y]).mean()),
        brier=float(((q-np.eye(6)[y])**2).sum(1).mean()),
        method_counts={m:int((pick%3==k).sum()) for k,m in enumerate(METHODS)},
        exact_recall={m:float(hit[actual_method==k].mean()) if (actual_method==k).any() else None for k,m in enumerate(METHODS)},
        method_recall={m:float((pick[actual_method==k]%3==k).mean()) if (actual_method==k).any() else None for k,m in enumerate(METHODS)},
        cards=len(cards),top={str(k):dict(picks=k*len(cards),hits=int(sum(g.head(k).hit.sum() for g in cards)),perfect_cards=int(sum(g.head(k).hit.all() for g in cards))) for k in (2,3,5)})

def main():
    paths={k:DIR/(k+"_oof.csv") for k in ("winner","method","timing")}
    w,m,t=(pd.read_csv(paths[k]) for k in paths)
    require(len(w)==len(m)==7935 and len(t)==41103,"Population drift")
    require(not w.fight_key.duplicated().any() and not m.fight_key.duplicated().any() and not t.duplicated(["fight_key","market"]).any(),"Duplicate bouts or markets")
    g=t[t.market=="GTD_YES"].copy()
    require(set(w.fight_key)==set(m.fight_key)==set(g.fight_key),"GTD coverage drift")
    m=m.set_index("fight_key").loc[w.fight_key].reset_index()
    g=g.set_index("fight_key").loc[w.fight_key].reset_index()
    y=m.actual_joint_class.to_numpy(int)
    require(np.isin(y,np.arange(6)).all(),"Invalid outcome")
    for c in ("date","year","event"):
        require((w[c].to_numpy()==m[c].to_numpy()).all() and (w[c].to_numpy()==g[c].to_numpy()).all(),"Identity drift "+c)
    for c in ("a","b"):
        require((w[c].to_numpy()==m[c].to_numpy()).all(),"Orientation drift")
    require((w.actual_a_win.to_numpy()==(y<3)).all(),"Winner outcome mismatch")
    gtd_actual=g.actual.to_numpy(int)
    require(np.isin(gtd_actual,[0,1]).all(),"Invalid timing outcome")
    # Archived GTD requires DEC AND scheduled duration; method DEC alone does not.
    # Keep all six-way targets unchanged, reject the opposite impossible direction.
    require(not ((gtd_actual==1)&(y%3!=2)).any(),"Non-decision labelled GTD")
    target_disagreement=(gtd_actual!=(y%3==2))
    print("GTD_TARGET_AUDIT",json.dumps({"total":int(target_disagreement.sum()),"test":int((target_disagreement&(m.year.to_numpy()>=2022)).sum()),"rows":m.loc[target_disagreement,["fight_key","date","a","b"]].to_dict("records")}))
    require((pd.to_datetime(m.date).dt.year==m.year).all(),"Date drift")
    test=m.year.to_numpy()>=2022
    require(test.sum()==2479,"Test population drift")
    p=[w[k+"_p_a"].to_numpy(float) for k in ("current","historical")]
    q=[m[[k+"_"+j for j in JOINT_KEYS]].to_numpy(float) for k in ("current","historical")]
    gtd=[g[k+"_probability"].to_numpy(float) for k in ("current","historical")]
    p.append(binary_logit_pool(*p,.3));q.append(multiclass_log_pool(*q,.375));gtd.append(binary_logit_pool(*gtd,.75))
    report=dict(schema="WSHLX_CHRONOLOGICAL_COHERENCE_ABLATION_V1",research_only=True,prospective_credit=0,previously_examined_cohort=True,new_training=False,prices_used=False,no_model_promoted=True,source_sha256={k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in paths.items()},test_n=int(test.sum()),models={},limitations="Unified timing uses market-level logit pool, not live hazard pooling. Historical current-style reconstruction is not a live Reference freeze. No independent holdout claim.")
    report["target_definition_audit"]={"all_disagreements":int(target_disagreement.sum()),"test_disagreements":int((target_disagreement&test).sum()),"rows":m.loc[target_disagreement,["fight_key","date","a","b"]].to_dict("records"),"policy":"Retain all six-class method outcomes. GTD requires decision and full scheduled duration; projection is an approximation, not an exact identity when these differ. No outcome-based filtering."}
    # Symmetric fixed winner/earlier-method prevalence comparator; method frequency
    # uses only the pre-2022 period, and winner stays at 0.5 for this baseline.
    prev=np.bincount(y[~test]%3,minlength=3)/int((~test).sum())
    base=np.tile(np.r_[prev*.5,prev*.5],(int(test.sum()),1))
    yt=y[test]; it=np.arange(len(yt))
    report["earlier_prevalence_baseline"]=dict(n=len(yt),logloss=float(-np.log(base[it,yt]).mean()),brier=float(((base-np.eye(6)[yt])**2).sum(1).mean()),expected_random_side_exact_accuracy=float(.5*(yt%3==prev.argmax()).mean()),note="Proper scores only; 0.5 winner tie must not exploit winner-first source orientation.")
    for name,pp,qq,gg in zip(("current_style","historical","unified"),p,q,gtd):
        require(np.isfinite(qq).all() and (qq>0).all() and np.allclose(qq.sum(1),1),"Invalid joint")
        require(np.isfinite(pp).all() and ((pp>0)&(pp<1)).all() and np.isfinite(gg).all() and ((gg>0)&(gg<1)).all(),"Invalid marginal")
        raw=qq[test]; winner=pp[test]; finish=1-gg[test]
        # Use the exact existing production-independent projection, no offsets.
        wa=np.array([list(project(dict(zip(JOINT_KEYS,row)),winner_p_a=a).values()) for row,a in zip(raw,winner)])
        wt=np.array([list(project(dict(zip(JOINT_KEYS,row)),winner_p_a=a,finish_p=b).values()) for row,a,b in zip(raw,winner,finish)])
        require(np.allclose(wt[:,:3].sum(1),winner) and np.allclose(wt[:,[0,1,3,4]].sum(1),finish),"Coherence drift")
        f=m.loc[test].reset_index(drop=True)
        out={}
        for arm,arr in zip(("raw","winner_aligned","winner_timing_aligned"),(raw,wa,wt)):
            out[arm]=metrics(f,arr,winner)
            out[arm]["yearly"]={str(yr):metrics(f.loc[ix],arr[ix],winner[ix]) for yr in sorted(f.year.unique()) for ix in [f.year.to_numpy()==yr]}
        report["models"][name]=out
        print("COHERENCE_OOF",json.dumps({"model":name,"arms":{k:{x:v for x,v in s.items() if x!="yearly"} for k,s in out.items()}},allow_nan=False))
    with Path("chronological_coherence_ablation.json").open("x") as fp: json.dump(report,fp,indent=2,allow_nan=False)
if __name__=="__main__": main()
