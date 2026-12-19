"""Matched comparison against archived current-style and historical timing forecasts."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from benchmark_offseason_nested_architecture import ROOT,sha,read,csv,logloss
from benchmark_offseason_grappling_count_ablation import paired_ci
ARMS=("prevalence","compact_timing","full_timing","current_style","historical","unified_fixed")
def stats(y,p):
    p=np.asarray(p,float);y=np.asarray(y,int)
    assert np.isfinite(p).all() and ((0<=p)&(p<=1)).all()
    hit=((p>=.5)==y).astype(int)
    return dict(n=len(y),hits=int(hit.sum()),losses=int(len(y)-hit.sum()),accuracy=float(hit.mean()),brier=float(np.square(p-y).mean()),logloss=logloss(y,np.c_[1-p,p])),hit
def main():
    a=argparse.ArgumentParser();a.add_argument("--timing",type=Path,required=True);a.add_argument("--output",type=Path,required=True);a=a.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    cfg=ROOT/"research/config/2027_matched_native_timing_v1.json";reg=read(cfg)
    rec=read(ROOT/reg["receipt"]);manifest=read(a.timing/"manifest.json")
    for k,v in rec["report"].items():assert manifest[k]==v,k
    for k,v in manifest["files"].items():assert sha(a.timing/k)==v,k
    path=ROOT/reg["native_path"]
    import hashlib
    raw=path.read_bytes();assert hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==reg["native_git_blob"]
    native=csv(path);native=native[native.date.dt.year>=2023].copy()
    native["lo"]=np.minimum(native.a.to_numpy(str),native.b.to_numpy(str))
    native["hi"]=np.maximum(native.a.to_numpy(str),native.b.to_numpy(str))
    native["scheduled_rounds"]=np.where(native.five_round==1,5,3)
    native["market"]=native.market.str.replace(r"_YES$","",regex=True)
    keys=["date","event","lo","hi","scheduled_rounds","market"]
    assert not native.duplicated(keys).any()
    f=csv(a.timing/"forecasts.csv");f=f[f.arm=="compact_timing"].copy()
    assert len(f)==manifest["n"] and not f.fight_id.duplicated().any()
    f["lo"]=np.minimum(f.fighter.to_numpy(str),f.opponent.to_numpy(str))
    f["hi"]=np.maximum(f.fighter.to_numpy(str),f.opponent.to_numpy(str))
    markets=csv(a.timing/"market_forecasts.csv")
    p=markets.pivot(index=["fight_id","date","event","scheduled_rounds","market","family"],columns="arm",values="conditional_yes").reset_index()
    truth=markets[markets.arm=="compact_timing"][["fight_id","market","actual"]]
    p=p.merge(truth,on=["fight_id","market"],validate="one_to_one")
    p=p.merge(f[["fight_id","lo","hi"]],on="fight_id",validate="many_to_one")
    assert not p.duplicated(keys).any()
    joined=p.merge(native[keys+["actual","current_probability","historical_probability"]].rename(columns={"actual":"native_actual"}),on=keys,how="outer",indicator=True,validate="one_to_one")
    coverage={str(k):int(v) for k,v in joined._merge.value_counts().items()}
    z=joined[joined._merge=="both"].copy();pushes=int(z.actual.isna().sum())
    z=z[z.actual.notna()].sort_values(["date","fight_id","market"]).reset_index(drop=True)
    assert len(z)>1000 and np.isin(z.actual,[0,1]).all() and np.isin(z.native_actual,[0,1]).all()
    z["current_style"]=z.current_probability;z["historical"]=z.historical_probability
    z["unified_fixed"]=expit(.25*logit(np.clip(z.current_style,1e-12,1-1e-12))+.75*logit(np.clip(z.historical,1e-12,1-1e-12)))
    z["label_disagreement"]=z.actual!=z.native_actual
    def group(g):
        y=g.actual.to_numpy(int)
        return {k:stats(y,g[k])[0] for k in ARMS}
    summary=group(z);comparisons={}
    for name in ("compact_timing","full_timing"):
        comparisons[name]={}
        for ref in ("current_style","historical","unified_fixed"):
            _,h=stats(z.actual,z[name]);_,b=stats(z.actual,z[ref])
            comparisons[name][ref]=dict(accuracy_delta=float((h-b).mean()),paired_ci95=paired_ci(z,h-b),brier_delta=summary[name]["brier"]-summary[ref]["brier"],logloss_delta=summary[name]["logloss"]-summary[ref]["logloss"])
    strata={}
    for key in ("family","market","scheduled_rounds"):
        strata[key]={str(k):group(g) for k,g in z.groupby(key)}
    strata["year"]={str(k):group(g) for k,g in z.groupby(z.date.dt.year)}
    agree=z[~z.label_disagreement]
    z.to_csv(a.output/"matched_forecasts.csv",index=False,float_format="%.17g")
    report=dict(schema="WSHLX_MATCHED_NATIVE_TIMING_RESULT_V1",config_sha256=sha(cfg),native_sha256=sha(path),timing_forecasts_sha256=manifest["files"]["market_forecasts.csv"],coverage=coverage,matched_fights=int(z.fight_id.nunique()),matched_markets=len(z),matched_pushes=pushes,label_disagreements=int(z.label_disagreement.sum()),summary=summary,comparisons=comparisons,strata=strata,agreement_only=group(agree),forecast_sha256=sha(a.output/"matched_forecasts.csv"),production_migrated=False,prospective_credit=0,limits=reg["limits"])
    (a.output/"manifest.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("MATCHED_NATIVE_TIMING",json.dumps({k:v for k,v in report.items() if k!="strata"},allow_nan=False))
if __name__=="__main__":main()
