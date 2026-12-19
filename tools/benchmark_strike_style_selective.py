"""Fixed card ranking audit on archived matched Strike Style forecasts.
Not an independent holdout or wager selection. No retraining.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
ARMS=("linear_joint","strike_style_joint")
def require(ok,msg):
    if not ok:raise ValueError(msg)
def summarize(cards):
    n=sum(len(x) for x in cards);h=sum(int(x.hit.sum()) for x in cards)
    multi=[x for x in cards if len(x)>=2]
    return dict(cards=len(cards),picks=n,hits=h,accuracy=h/n if n else None,nonempty_cards=sum(len(x)>0 for x in cards),cards_two_to_five=len(multi),perfect_two_to_five_cards=sum(bool(x.hit.all()) for x in multi),selection_sizes={str(k):sum(len(x)==k for x in cards) for k in range(6)})
def rank(g,k):
    return g.sort_values(["confidence","bout_id"],ascending=[False,True]).head(k)
def lower(g):
    e=g.groupby(["date","event"]).hit.agg(["sum","count"]).to_numpy()
    if len(e)<20 or len(g)<30:return None
    rng=np.random.default_rng(20261209)
    z=e[rng.integers(0,len(e),size=(10000,len(e)))].sum(axis=1)
    return float(np.quantile(z[:,0]/z[:,1],.05))
def main():
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    manifest=json.loads((a.source/"report.json").read_text())
    path=a.source/"joint_forecasts.csv"
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    require(manifest["schema"]=="WSHLX_STRIKE_STYLE_JOINT_RESEARCH_V1" and manifest["research_screen_passed"] and manifest["csv_sha256"][path.name]==digest,"Archived forecast provenance")
    f=pd.read_csv(path);require(len(f)==2994 and not f.duplicated(["bout_id","model"]).any() and set(f.model)==set(ARMS),"Matched forecast coverage")
    q=np.asarray([json.loads(x) for x in f.six_probabilities],float)
    require(q.shape==(2994,6) and np.isfinite(q).all() and (q>=0).all() and np.allclose(q.sum(1),1),"Invalid probabilities")
    ix=np.arange(len(f));side=(q[:,:3].sum(1)<.5).astype(int)
    f["call"]=3*side+q.reshape(-1,2,3)[ix,side].argmax(1)
    f["confidence"]=q[ix,f.call.to_numpy()]
    f["truth"]=3*(1-f.a_win)+f.actual_method
    f["hit"]=(f.call==f.truth).astype(int)
    require((f.hit==f.winner_method_hit).all(),"Pick definition drift")
    a0,b0=(f[f.model==m].set_index("bout_id").sort_index() for m in ARMS)
    pd.testing.assert_frame_equal(a0[["date","event","year","truth"]],b0[["date","event","year","truth"]])
    require(int(a0.hit.sum())==489 and int(b0.hit.sum())==503,"Archived accuracy drift")
    b=b0.reset_index().copy();b["agree"]=a0.call.to_numpy()==b0.call.to_numpy()
    b["confidence"]=np.minimum(b.confidence,a0.confidence.to_numpy())
    views={m:g.reset_index() for m,g in zip(ARMS,(a0,b0),strict=True)}
    views["agreement"]=b
    eligible={key for key,g in b.groupby(["date","event"]) if 11<=len(g)<=14}
    # Only eligible-count cards, not an attestation of original full card size.
    def cards(g):return [v for key,v in g.groupby(["date","event"]) if key in eligible]
    output={}
    for m,g in views.items():
        cal=g[g.year==2024];test=g[g.year>=2025]
        def pool(x):return x[x.agree] if m=="agreement" else x
        def ranked(x,k):return [rank(pool(v),k) for v in cards(x)]
        # No search: top 2 through 5 are descriptive, strict gate separately fixed.
        diag={str(k):summarize(ranked(test,k)) for k in (2,3,4,5)}
        cp=ranked(cal,5);combined=pd.concat(cp,ignore_index=True) if cp else cal.iloc[:0]
        bound=lower(combined)
        qualify=bound is not None and bound>=.60
        strict=ranked(test,5) if qualify else [v.iloc[:0] for v in cards(test)]
        output[m]=dict(calibration_top5=summarize(cp),calibration_lower_95=bound,qualified=qualify,diagnostic_top_k=diag,strict=summarize(strict))
    report=dict(schema="WSHLX_STRIKE_STYLE_SELECTIVE_V1",source_sha256=digest,source_run=48422335858,calibration_year=2024,evaluation_years=[2025,2026],eligible_card_count=len(eligible),models=output,prospective_credit=0,promotion=False,limits="Previously examined historical forecasts; 11–14 eligible bouts is not verified full card size. Ranking by selected fighter exact-method probability; agreement uses minimum matched probability, not independent votes. Top-k diagnostic may force picks; strict policy permits zero and requires earlier top-five event-cluster lower bound >=60%. No odds or wager authorization.")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x") as h:json.dump(report,h,indent=2,allow_nan=False)
    print("STRIKE_STYLE_SELECTIVE",json.dumps(report,allow_nan=False))
if __name__=="__main__":main()
