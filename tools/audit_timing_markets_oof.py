"""Historical timing audit: no wagers, no new fits, no model promotion.
The unified OOF comparator is market-level logit pooling, not live hazard pooling.
A binary yes/over row represents both sides, not two independent picks.
"""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from wshlx_ufc.unified_ensemble import binary_logit_pool
ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/"data/unified/historical_oof/timing_oof.csv"
MODELS=("current_style","historical","unified")
THRESHOLDS=(.5,.6,.65,.7,.75,.8)
def metrics(y,p):
    y=np.asarray(y,dtype=int);p=np.asarray(p,float)
    n=len(y)
    if not n:return {"n":0,"wins":0,"losses":0,"accuracy":None,"log_loss":None,"brier":None}
    h=int(((p>=.5)==y).sum());q=np.clip(p,1e-7,1-1e-7)
    return dict(n=n,wins=h,losses=n-h,accuracy=h/n,log_loss=float(-(y*np.log(q)+(1-y)*np.log1p(-q)).mean()),brier=float(((p-y)**2).mean()))
def consensus(df,threshold):
    p=df[list(MODELS)].to_numpy()
    yes=(p>=.5).all(1);no=(p<.5).all(1)
    floor=np.where(yes,p.min(1),1-p.max(1))
    ok=(yes|no)&(floor>=threshold)
    x=df.loc[ok].copy()
    x["selected_yes"]=yes[ok];x["floor"]=floor[ok]
    x["hit"]=x.selected_yes==x.actual
    return x
def selection_metrics(x):
    n=len(x);h=int(x.hit.sum())
    return dict(n=n,wins=h,losses=n-h,accuracy=h/n if n else None,unique_fights=int(x.fight_key.nunique()),yes_calls=int(x.selected_yes.sum()),no_calls=int((~x.selected_yes).sum()))
def summarize(df,train):
    out={"n_rows":len(df),"unique_fights":int(df.fight_key.nunique()),"models":{},"consensus":{}}
    for name in MODELS:
        out["models"][name]=metrics(df.actual,df[name])
    # Constant prevalence comparator, fitted strictly before test window.
    prev=train.actual.mean() if len(train) else .5
    out["prior_rate_baseline"]=metrics(df.actual,np.full(len(df),prev))
    for th in THRESHOLDS:out["consensus"][str(th)]=selection_metrics(consensus(df,th))
    return out
def main():
    t=pd.read_csv(SOURCE)
    assert len(t)==41103 and t.fight_key.nunique()==7935 and not t.duplicated(["fight_key","market"]).any()
    assert set(t.actual.unique())<={0,1} and set(t.five_round.unique())<={0,1}
    assert (pd.to_datetime(t.date).dt.year==t.year).all()
    assert t.groupby("fight_key").five_round.nunique().max()==1
    t["current_style"]=t.current_probability;t["historical"]=t.historical_probability
    t["unified"]=binary_logit_pool(t.current_style.to_numpy(),t.historical.to_numpy(),.75)
    p=t[list(MODELS)].to_numpy();assert np.isfinite(p).all() and ((0<=p)&(p<=1)).all()
    tr=t[t.year<=2021];te=t[t.year>=2022]
    assert tr.fight_key.nunique()==5456 and te.fight_key.nunique()==2479 and len(te)==12881
    markets=sorted(t.market.unique())
    groups={"all":summarize(te,tr)}
    for m in markets:
        groups[m]=summarize(te[te.market==m],tr[tr.market==m])
        for five in (0,1):
            a=te[(te.market==m)&(te.five_round==five)]
            if len(a):groups[f"{m}|{3+2*five}R"]=summarize(a,tr[(tr.market==m)&(tr.five_round==five)])
    # One market per bout, exclude routine R2 starts; fixed rule, no test tuning.
    selected={}
    allowed={"GTD_YES","OVER_1.5","OVER_2.5","ROUND_3_STARTS_YES","ROUND_4_STARTS_YES","ROUND_5_STARTS_YES"}
    for th in THRESHOLDS:
        x=consensus(te[te.market.isin(allowed)],th).sort_values(["floor","market"],ascending=[False,True]).drop_duplicates("fight_key")
        selected[str(th)]={"all":selection_metrics(x),"by_market":{k:selection_metrics(g) for k,g in x.groupby("market")},"by_year":{str(k):selection_metrics(g) for k,g in x.groupby("year")}}
    # Compare predictions at each successive elapsed-time threshold for a bout.
    # GTD has the terminal horizon; no fabricated extra market lines.
    ordered=t.sort_values(["fight_key","horizon_fraction","market"])
    monotonic={}
    for name in MODELS:
        delta=ordered.groupby("fight_key")[name].diff()
        monotonic[name]={"adjacent_violations":int((delta>1e-8).sum()),"affected_fights":int(ordered.loc[delta>1e-8,"fight_key"].nunique())}
    out=dict(schema="WSHLX_TIMING_MARKET_AUDIT_V1",source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),train_through=2021,test_years=list(range(2022,2027)),test_unique_fights=2479,test_market_rows=12881,market_groups=groups,one_per_bout_consensus=selected,monotonicity_all_years=monotonic,reconstructed_historical_only=True,prospective_fights=0,actual_wagers=False,prices_used=False,promotion=False,limitations="Previously inspected historical cohort. No selection threshold chosen on test data. Shared models and related markets are correlated. No moneyline or ROI inference. OOF unified is market probability logit pool, not live hazard pool. Only archived market rows; no exact-round or unrecorded totals extrapolation.")
    with Path("timing_market_audit.json").open("x") as fp:json.dump(out,fp,indent=2,allow_nan=False)
    print("TIMING_MARKET_AUDIT",json.dumps(out,allow_nan=False))
if __name__=="__main__":main()
