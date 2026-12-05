"""Compare new timing models with archived chronological OOF core comparators.
Use exact date/event/pair identity; reject ambiguous keys, mismatched outcomes
and horizons. No odds, refit, new event forecasts, or production promotion.
"""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
import pandas as pd
import rebuild_v027 as rb
from wshlx_ufc.historical_feature_matrix import load_matrix
from wshlx_ufc.unified_ensemble import binary_logit_pool
from audit_timing_markets_oof import metrics
ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/"data/unified/historical_oof/timing_oof.csv"
ARMS=("current_style","historical","unified","baseline76","round_pace140","round_finish190")
NEW=ARMS[3:]
MARKETS=("GTD_YES","OVER_1.5","OVER_2.5","ROUND_2_STARTS_YES","ROUND_3_STARTS_YES","ROUND_4_STARTS_YES","ROUND_5_STARTS_YES")
def key(day,event,a,b):
    return (day,rb.norm_text(event).casefold(),*sorted((rb.norm_name(a),rb.norm_name(b))))
def differences(df,model,base,*,reps=10000):
    y=df.actual.to_numpy();p=df[model].to_numpy();b=df[base].to_numpy()
    def loss(z):
        z=np.clip(z,1e-7,1-1e-7)
        return -(y*np.log(z)+(1-y)*np.log1p(-z))
    z=pd.DataFrame({"date":df.date,"event":df.event,
      "accuracy":((p>=.5)==y).astype(float)-((b>=.5)==y).astype(float),
      "log_loss":loss(p)-loss(b),"brier":(p-y)**2-(b-y)**2,"n":1})
    sums=z.groupby(["date","event"])[["accuracy","log_loss","brier","n"]].sum().to_numpy()
    n=len(sums);rng=np.random.default_rng(113026);sample=rng.integers(n,size=(reps,n))
    a=sums[sample].sum(1);v=a[:,:3]/a[:,3,None]
    point=sums.sum(0);return {k:{"delta":float(point[i]/point[3]),"ci95":np.quantile(v[:,i],[.025,.975]).tolist()} for i,k in enumerate(("accuracy","log_loss","brier"))}
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--benchmark",type=Path,required=True);args=ap.parse_args()
    p=args.benchmark/"market_forecasts.csv";report=json.loads((args.benchmark/"report.json").read_text())
    assert hashlib.sha256(p.read_bytes()).hexdigest()==report["csv_sha256"][p.name]
    c=pd.read_csv(p);assert not c.duplicated(["bout_id","model","market"]).any()
    assert set(c.model)==set(NEW)
    f,_,_=load_matrix();ids={r["bout_id"]:key(r["event_date"],r["event"],r["fighter_a"],r["fighter_b"]) for r in f}
    assert len(ids)==len(f)
    c=c[c.market.isin(MARKETS)].copy()
    # Use common forecasts with identical label and schedule for all new arms.
    idx=["bout_id","date","event","scheduled","market","actual"]
    w=c.pivot(index=idx,columns="model",values="probability").reset_index()
    assert not w[list(NEW)].isna().any().any() and not w.duplicated(["bout_id","market"]).any()
    w["key"]=[ids[x] for x in w.bout_id]
    assert not w.duplicated(["key","market"]).any()
    t=pd.read_csv(SOURCE)
    assert len(t)==41103 and t.fight_key.nunique()==7935
    t=t[t.year>=2024].copy()
    t["key"]=[key(r.date,r.event,r.a,r.b) for r in t.itertuples()]
    assert not t.duplicated(["key","market"]).any()
    t["current_style"]=t.current_probability;t["historical"]=t.historical_probability
    t["unified"]=binary_logit_pool(t.current_style.to_numpy(),t.historical.to_numpy(),.75)
    m=w.merge(t[["key","market","fight_key","actual","five_round","horizon_fraction",*ARMS[:3]]],on=["key","market"],how="left",validate="one_to_one",indicator=True,suffixes=("","_old"))
    absent=m[m._merge!="both"]
    q=m[m._merge=="both"].copy()
    good=(q.actual==q.actual_old)&(q.scheduled==900+600*q.five_round)
    conflicts=q[~good].copy()
    # Quarantine entire affected bout, not only conflicting outcome rows.
    bad=set(conflicts.bout_id)
    q=q[~q.bout_id.isin(bad)].copy()
    expected={"GTD_YES":None,"OVER_1.5":450,"OVER_2.5":750,"ROUND_2_STARTS_YES":300,"ROUND_3_STARTS_YES":600,"ROUND_4_STARTS_YES":900,"ROUND_5_STARTS_YES":1200}
    assert np.allclose(q.horizon_fraction,[1 if expected[k] is None else expected[k]/s for k,s in zip(q.market,q.scheduled)])
    assert len(q)>6500 and q.bout_id.nunique()>1200
    assert np.isfinite(q[list(ARMS)].to_numpy()).all() and ((q[list(ARMS)]>=0)&(q[list(ARMS)]<=1)).all().all()
    groups={"all":q,"3R":q[q.scheduled==900],"5R":q[q.scheduled==1500]}
    groups.update({k:g for k,g in q.groupby("market")})
    groups.update({str(yr):g for yr,g in q.groupby(q.date.str[:4])})
    scores={k:{n:metrics(g.actual,g[n]) for n in ARMS} for k,g in groups.items()}
    paired={k:{n:differences(groups[k],n,"unified") for n in NEW} for k in ("all","3R","5R")}
    # Exact-round comparison is not possible with archived OOF binary markets.
    out=dict(schema="WSHLX_MATCHED_TIMING_COMPARISON_V1",source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),challenger_csv_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),candidate_rows=len(w),matched_rows=len(q),matched_fights=int(q.bout_id.nunique()),unmatched_rows=len(absent),unmatched_fights=int(absent.bout_id.nunique()),unmatched_keys=absent[["bout_id","date","event","market"]].to_dict("records"),quarantined_bouts=len(bad),label_or_schedule_conflicts=conflicts[["bout_id","date","event","market","actual","actual_old","scheduled","five_round"]].to_dict("records"),scores=scores,paired_vs_unified=paired,prospective_fights=0,promotion=False,limits="Matched available rows only. Older OOF and new models have different historical training populations and timing-bin resolutions. Unified comparator is market-level logit pooling. Not live model parity; no exact-round, 0.5/3.5/4.5 legacy OOF comparison. Previously inspected retrospective sample, exploratory comparisons, no betting profitability evidence.")
    dest=Path("matched_timing_research");dest.mkdir(exist_ok=False)
    q.drop(columns=["key","_merge"]).to_csv(dest/"paired_forecasts.csv",index=False)
    (dest/"report.json").write_text(json.dumps(out,indent=2,allow_nan=False))
    print("MATCHED_TIMING",json.dumps({k:v for k,v in out.items() if k not in ("unmatched_keys","label_or_schedule_conflicts")},allow_nan=False))
if __name__=="__main__":main()
