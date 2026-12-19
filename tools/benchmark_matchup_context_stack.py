"""Research-only matchup-conditioned four-outcome stacking.
Target: selected fighter wins KO/SUB/DEC, or selected fighter loses.
Frozen unified winner head, original probabilities retained. Train on 2017-21
historical out-of-year rows; 2022-26 is a reused development evaluation period.
No outcome-derived predictors, odds, actual upcoming card or production change.
"""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from wshlx_ufc.unified_ensemble import binary_logit_pool,multiclass_log_pool
from benchmark_method_decision_utility import score,card_metrics,KEYS
ROOT=Path(__file__).resolve().parents[1]
PATH=ROOT/"data/unified/historical_oof/method_oof.csv"
CONTEXT=("min_ufc_fights_log","experience_gap_log","age_gap_abs","reach_gap_abs","max_layoff_log","is_heavyweight","five_round","grappling_access_log","combined_finish_rate","combined_sub_rate","method_js")
def four(j,side):
    own=j.reshape(-1,2,3)[np.arange(len(j)),side]
    return np.column_stack([own,1-own.sum(1)])
def fit(x,y):
    clf=make_pipeline(SimpleImputer(strategy="median",add_indicator=True),StandardScaler(),LogisticRegression(C=.1,max_iter=3000))
    clf.fit(x,y)
    assert np.array_equal(clf.classes_,np.arange(4))
    return clf
def metrics(y,side,q,f):
    out=score(y,side,q[:,:3],(1,1,1))
    truth=np.where(y//3==side,y%3,3)
    ix=np.arange(len(y))
    out["four_log_loss"]=float(-np.log(np.clip(q[ix,truth],1e-7,1)).mean())
    out["four_brier"]=float(np.mean(np.sum((q-np.eye(4)[truth])**2,axis=1)))
    pick=q[:,:3].argmax(1)
    out["submission_precision_method_only"]=float(np.mean(y[pick==1]%3==1)) if np.any(pick==1) else None
    out["submission_precision_exact"]=float(np.mean(y[pick==1]==side[pick==1]*3+1)) if np.any(pick==1) else None
    out["cards"]=card_metrics(y,side,q[:,:3],(1,1,1),f)
    return out
def main():
    f=pd.read_csv(PATH)
    assert len(f)==7935 and not f.fight_key.duplicated().any()
    assert (pd.to_datetime(f.date).dt.year==f.year).all()
    tr=f.year.between(2017,2021).to_numpy();te=f.year.between(2022,2026).to_numpy()
    assert (tr.sum(),te.sum())==(2355,2479)
    y=f.actual_joint_class.to_numpy(int)
    assert np.isin(y,np.arange(6)).all()
    p=binary_logit_pool(f.current_p_a,f.historical_p_a,.3)
    side=(p<.5).astype(int)
    j=[f[[name+"_"+k for k in KEYS]].to_numpy(float) for name in ("current","historical")]
    j.append(multiclass_log_pool(*j,.375))
    q=[four(a,side) for a in j]
    assert all(np.isfinite(a).all() and np.allclose(a.sum(1),1) and (a>=-1e-8).all() for a in q)
    target=np.where(y//3==side,y%3,3)
    # Side-normalized model scores; no fighter names, realized results or year.
    x=np.column_stack([np.log(np.clip(a,1e-7,1)) for a in q]+[np.maximum(p,1-p)])
    context=f[list(CONTEXT)].to_numpy(float)
    assert not np.isinf(context).any()
    views={"raw_unified":q[-1]}
    for name,xx in (("stack_probabilities",x),("stack_with_matchup_context",np.column_stack([x,context]))):
        model=fit(xx[tr],target[tr])
        views[name]=model.predict_proba(xx)
    report=dict(schema="WSHLX_MATCHUP_CONTEXT_FOUR_STATE_STACK_V1",research_only=True,prospective_fights=0,source_sha256=hashlib.sha256(PATH.read_bytes()).hexdigest(),train_n=int(tr.sum()),test_n=int(te.sum()),training_years=list(range(2017,2022)),evaluation_years=list(range(2022,2027)),winner_head_frozen=True,context_features=CONTEXT,regularization_C=.1,models={})
    for name,a in views.items():
        result=metrics(y[te],side[te],a[te],f.loc[te])
        yearly={}
        for yr in range(2022,2027):
            ix=f.year.to_numpy()==yr
            yearly[str(yr)]=metrics(y[ix],side[ix],a[ix],f.loc[ix])
        report["models"][name]={"test":result,"yearly":yearly}
        print("MATCHUP_STACK_RESULT",json.dumps({"name":name,**result},allow_nan=False))
    with Path("matchup_context_stack_report.json").open("x") as fp:json.dump(report,fp,indent=2,allow_nan=False)
if __name__=="__main__":main()
