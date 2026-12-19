"""Research-only method decision rule; never alter calibrated probabilities.

Fit decision utility multipliers on historical OOF 2017-2021 only, evaluate
2022-2026 (previously studied development holdout). Winner head frozen.
No odds, actual future forecasts, or automatic promotion.
"""
from pathlib import Path
import hashlib,json,itertools
import numpy as np
import pandas as pd
from wshlx_ufc.unified_ensemble import binary_logit_pool,multiclass_log_pool
ROOT=Path(__file__).resolve().parents[1]
DIR=ROOT/"data/unified/historical_oof"
KEYS=("A_KO","A_SUB","A_DEC","B_KO","B_SUB","B_DEC")
LABELS=("KO","SUB","DEC")
GRID=(.75,1.,1.25,1.5,1.75,2.,2.5)
def score(y,side,own,weights):
    method=(own*np.asarray(weights)).argmax(1)
    true=y%3
    exact=(side*3+method)==y
    recall=np.array([np.mean(method[true==k]==k) for k in range(3)])
    return dict(exact=float(exact.mean()),method_accuracy=float(np.mean(method==true)),
                recall={k:float(v) for k,v in zip(LABELS,recall)},macro_recall=float(recall.mean()),
                calls={k:int(np.sum(method==i)) for i,k in enumerate(LABELS)})
def choose(y,side,own):
    base=score(y,side,own,(1,1,1))
    eligible=[]
    for ko,sub in itertools.product(GRID,repeat=2):
        weights=(ko,sub,1.)
        s=score(y,side,own,weights)
        # Predetermined development constraints; never tune using test data.
        if s["exact"]>=base["exact"]-.01 and s["recall"]["SUB"]>=base["recall"]["SUB"]+.05:
            eligible.append((s,weights))
    if not eligible:return (1.,1.,1.),base,0
    s,w=max(eligible,key=lambda x:(x[0]["macro_recall"],x[0]["exact"],-sum(abs(np.log(x[1]))),x[1]))
    return w,s,len(eligible)
def card_metrics(y,side,own,weights,frame):
    i=np.arange(len(y));m=(own*np.asarray(weights)).argmax(1);p=own[i,m]
    hit=side*3+m==y
    f=frame[["date","event","fight_key"]].copy().reset_index(drop=True)
    f["p"]=p;f["hit"]=hit
    cards=[g for _,g in f.groupby(["date","event"]) if 11<=len(g)<=14]
    result={"cards":len(cards)}
    for k in (2,3,5):
        sel=[g.sort_values(["p","fight_key"],ascending=[False,True]).head(k) for g in cards]
        result[f"top{k}"]={"hits":int(sum(g.hit.sum() for g in sel)),"picks":k*len(sel),"perfect_cards":int(sum(g.hit.all() for g in sel))}
    return result
def main():
    path=DIR/"method_oof.csv"
    f=pd.read_csv(path)
    assert len(f)==7935 and not f.fight_key.duplicated().any()
    assert (pd.to_datetime(f.date).dt.year==f.year).all()
    tr=f.year.between(2017,2021).to_numpy();te=f.year.between(2022,2026).to_numpy()
    assert not (tr&te).any() and int(te.sum())==2479
    y=f.actual_joint_class.to_numpy(int)
    assert np.isin(y,np.arange(6)).all()
    p=[f[k+"_p_a"].to_numpy() for k in ("current","historical")]
    q=[f[[k+"_"+s for s in KEYS]].to_numpy() for k in ("current","historical")]
    p.append(binary_logit_pool(*p,.3));q.append(multiclass_log_pool(*q,.375))
    out=dict(schema="WSHLX_METHOD_DECISION_UTILITY_OOF_V1",research_only=True,prospective_count=0,source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),train_years=list(range(2017,2022)),test_years=list(range(2022,2027)),train_n=int(tr.sum()),test_n=int(te.sum()),grid=GRID,fit_rule="maximize macro method recall with >=5pp submission recall improvement and <=1pp exact accuracy loss on training only",models={})
    for name,wp,j in zip(("current_style","historical","unified"),p,q,strict=True):
        assert np.isfinite(j).all() and np.allclose(j.sum(1),1) and np.isfinite(wp).all()
        side=(wp<.5).astype(int)
        own=j.reshape(-1,2,3)[np.arange(len(j)),side]
        w,s,count=choose(y[tr],side[tr],own[tr])
        r=dict(weights=w,eligible_training_candidates=count,train_baseline=score(y[tr],side[tr],own[tr],(1,1,1)),train_selected=s,
            test_baseline=score(y[te],side[te],own[te],(1,1,1)),test_selected=score(y[te],side[te],own[te],w),
            test_baseline_cards=card_metrics(y[te],side[te],own[te],(1,1,1),f.loc[te]),test_selected_cards=card_metrics(y[te],side[te],own[te],w,f.loc[te]),yearly={})
        for yr in range(2022,2027):
            ix=f.year.to_numpy()==yr
            r["yearly"][str(yr)]={"baseline":score(y[ix],side[ix],own[ix],(1,1,1)),"selected":score(y[ix],side[ix],own[ix],w)}
        out["models"][name]=r
        print("METHOD_DECISION_RESULT",json.dumps({"model":name,**{k:v for k,v in r.items() if k!="yearly"}}))
    with Path("method_decision_utility_report.json").open("x") as fp:json.dump(out,fp,indent=2,allow_nan=False)
if __name__=="__main__":main()
