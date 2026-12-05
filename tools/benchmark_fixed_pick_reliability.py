"""Rank fixed original Unified exact picks, without changing any predictions.
Development-only; previously examined 2022-26 evaluation period.
Fit 2017-19; use 2020-21 for threshold calibration; no test-year tuning.
"""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from wshlx_ufc.unified_ensemble import binary_logit_pool,multiclass_log_pool
ROOT=Path(__file__).resolve().parents[1]
PATH=ROOT/"data/unified/historical_oof/method_oof.csv"
KEYS=("A_KO","A_SUB","A_DEC","B_KO","B_SUB","B_DEC")
def rank_cards(f,score):
    g=f[["date","event","fight_key","hit"]].copy();g["score"]=score
    cards=[x.sort_values(["score","fight_key"],ascending=[False,True]) for _,x in g.groupby(["date","event"]) if 11<=len(x)<=14]
    out={"cards":len(cards)}
    for k in (2,3,5):
        selected=[x.head(k) for x in cards]
        out[f"top{k}"]=dict(hits=int(sum(x.hit.sum() for x in selected)),picks=k*len(cards),perfect_cards=int(sum(x.hit.all() for x in selected)))
    return out
def abstain(f,score,threshold):
    g=f[["date","event","fight_key","hit"]].copy();g["score"]=score
    cards=[x[x.score>=threshold].sort_values(["score","fight_key"],ascending=[False,True]).head(5) for _,x in g.groupby(["date","event"]) if 11<=len(x)<=14]
    n=sum(len(x) for x in cards);hits=int(sum(x.hit.sum() for x in cards))
    eligible=[x for x in cards if len(x)>=2]
    return dict(cards=len(cards),picks=n,hits=hits,hit_rate=hits/n if n else None,zero_pick_cards=sum(len(x)==0 for x in cards),cards_with_two_to_five=len(eligible),perfect_two_to_five_cards=int(sum(x.hit.all() for x in eligible)))
def main():
    f=pd.read_csv(PATH)
    assert len(f)==7935 and not f.fight_key.duplicated().any()
    assert (pd.to_datetime(f.date).dt.year==f.year).all()
    train=f.year.between(2017,2019).to_numpy();cal=f.year.between(2020,2021).to_numpy();test=f.year.between(2022,2026).to_numpy()
    assert int(test.sum())==2479 and not (train&cal|cal&test|train&test).any()
    y=f.actual_joint_class.to_numpy(int);assert np.isin(y,np.arange(6)).all()
    p=binary_logit_pool(f.current_p_a,f.historical_p_a,.3);side=(p<.5).astype(int)
    j=[f[[name+"_"+k for k in KEYS]].to_numpy(float) for name in ("current","historical")]
    j.append(multiclass_log_pool(*j,.375))
    assert all(np.isfinite(q).all() and np.allclose(q.sum(1),1) for q in j)
    i=np.arange(len(f));own=j[-1].reshape(-1,2,3)[i,side]
    pick=side*3+own.argmax(1)
    f["hit"]=(pick==y).astype(int)
    vals=[q[i,pick] for q in j]
    # Learn only correctness of the original pick. Never replace its fighter/method.
    gap=np.sort(own,axis=1)[:,-1]-np.sort(own,axis=1)[:,-2]
    agree=np.column_stack([q.reshape(-1,2,3)[i,side].argmax(1)==pick%3 for q in j[:2]])
    x=np.column_stack([*vals,np.maximum(p,1-p),gap,agree,np.eye(3)[pick%3]])
    assert np.isfinite(x).all()
    model=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=3000))
    model.fit(x[train],f.hit.to_numpy()[train])
    scores={"original_exact_probability":vals[-1],"minimum_three_joint_probabilities":np.min(vals,axis=0),"trained_fixed_pick_reliability":model.predict_proba(x)[:,1]}
    report=dict(schema="WSHLX_FIXED_PICK_RANKING_V1",research_only=True,prospective_count=0,source_sha256=hashlib.sha256(PATH.read_bytes()).hexdigest(),train_years=[2017,2018,2019],threshold_calibration_years=[2020,2021],evaluation_years=list(range(2022,2027)),train_n=int(train.sum()),cal_n=int(cal.sum()),test_n=int(test.sum()),original_exact_hits=int(f.loc[test,"hit"].sum()),models={})
    for name,s in scores.items():
        # Fixed threshold candidates; require >=30 calibration selections, >=60% observed hit rate.
        # This is a descriptive criterion, NOT a calibrated lower confidence bound.
        candidates=[]
        for threshold in (.4,.45,.5,.55,.6,.65,.7,.75,.8):
            r=abstain(f.loc[cal],s[cal],threshold)
            if r["picks"]>=30 and r["hit_rate"]>=.6:candidates.append((threshold,r))
        chosen=max(candidates,key=lambda v:(v[1]["picks"],v[0])) if candidates else None
        r=dict(test_ranking=rank_cards(f.loc[test],s[test]),threshold=chosen[0] if chosen else None,
               calibration_abstention=chosen[1] if chosen else None,
               test_abstention=abstain(f.loc[test],s[test],chosen[0]) if chosen else abstain(f.loc[test],s[test],2.),
               yearly={str(yr):rank_cards(f.loc[f.year==yr],s[f.year.to_numpy()==yr]) for yr in range(2022,2027)})
        report["models"][name]=r
        print("FIXED_PICK_RANKING_RESULT",json.dumps({"model":name,**{k:v for k,v in r.items() if k!="yearly"}}))
    with Path("fixed_pick_ranking_report.json").open("x") as fp:json.dump(report,fp,indent=2,allow_nan=False)
if __name__=="__main__":main()
