"""December 5 research refit: same heads, same hyperparameters, new dataset.
No live picks, production writes, or post-training accuracy claims.
"""
import argparse,hashlib,json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import rebuild_v027 as rb
from refit_reference_identity_corrected import rebuild,FILES,selfcheck
from audit_identity_safe_csv import frame
from wshlx_ufc.models import WinnerModel,ConditionalMethodModel
from wshlx_ufc.timing import DiscreteTimeHazardModel
from wshlx_ufc.historical_model import fit_historical_winner_model
from wshlx_ufc.historical_method_model import fit_historical_method_model
from wshlx_ufc.historical_timing_model import fit_historical_timing_model

HASHES={"ufc_event_details.csv":"4248b1c2540c4753e727a9a65f922bfb54da5295086bdfd6b6bb57456eb28849","ufc_fight_results.csv":"32112f8dfc8c34d37f34adac349a87f92010ee6ed069462639b9f7c2c3504ed1","ufc_fight_stats.csv":"6ae972b2515dfc83b48e0dbec6f2f3ec6d9cb0c5576741c55589380dce45334a","ufc_fighter_tott.csv":"6c29c85c9aafe7245145d2c863066d14663a598061299e8756d4c4257b625bff"}
DAY="2026-12-05"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def require(ok,msg):
    if not ok:raise ValueError(msg)
def load(root,expected_stats_sha):
    m=json.loads((root/"manifest.json").read_text())
    require(m["schema"]=="WSHLX_DEC05_RECOVERED_STATS_DATASET_V1" and m["history_through"]==DAY and m["base_hashes"]==HASHES,"Unregistered input")
    require(m["coverage_after"]=={"paired":8824,"missing":21} and m["recovered_fights"]==24 and m["recovered_round_rows"]==130,"Recovery population")
    require(m["unchanged_through_first_recovery_event"] and m["only_earlier_affected_fighter_history"] and m["results_and_profiles_unchanged"] and not m["source_odds_used"] and not m["production_migrated"],"Invariance or leakage gate")
    expected={**HASHES,"ufc_fight_stats.csv":expected_stats_sha}
    require(m["files"]==expected and expected_stats_sha!=HASHES["ufc_fight_stats.csv"],"Unregistered recovery stats")
    for n,h in expected.items():require(sha(root/n)==h,"Input checksum "+n)
    return {k:pd.read_csv(root/v,low_memory=False) for k,v in FILES.items()},expected
def ref_rows(root):
    selfcheck();rb.TRAINING_CUTOFF=pd.Timestamp("2026-12-06",tz="UTC")
    fights,stats,static=rb.load_fights(root)
    rows,_,coverage=rebuild(fights,rb.aggregate_fight_stats(fights,stats),static)
    require(len(fights)==8845 and coverage=={"paired":8824,"missing":21},"Reference coverage mismatch")
    require(str(fights.event_date.max().date())==DAY,"Wrong cutoff")
    return rows,coverage
def reference(root):
    (w,m,t),coverage=ref_rows(root)
    return {"winner":WinnerModel(c=.25).fit(w[list(rb.WINNER_FEATURES)],w["winner_is_a"]),
        "method_baseline":ConditionalMethodModel(finish_c=.1,sub_c=.1).fit(m[list(rb.METHOD_BASE_FEATURES)],m["method"]),
        "timing_30s":DiscreteTimeHazardModel(bin_seconds=30,c=.1).fit(t[list(rb.TIMING_FEATURES)],t["duration_seconds"].to_numpy(float),t["scheduled_seconds"].to_numpy(int),((t["method"]!="DEC")|(t["duration_seconds"]<t["scheduled_seconds"])).astype(int).to_numpy())},dict(training_fights=len(w),coverage=coverage,method_offsets_compatible=False)
def historical(t):
    f=frame(t);require(len(f)==17740,"Historical rows")
    f["date"]=pd.to_datetime(f["date"])
    require(str(f.date.max().date())==DAY,"Historical cutoff")
    f=f[f["fight_method"].isin(["KO_TKO","SUB","DEC"])].copy()
    require(f.groupby("fight_id")["win"].agg(["count","sum"]).eq([2,1]).all(axis=None),"Pair integrity")
    out={};detail={}
    for name,fit in (("winner",lambda:fit_historical_winner_model(f)),("method",lambda:fit_historical_method_model(f)),("timing",lambda:fit_historical_timing_model(f,t["results"]))):
        obj,metrics=fit();require(str(pd.Timestamp(obj.history_end).date())==DAY,"Head cutoff")
        out["historical_"+name]=obj;detail[name]={"feature_count":len(obj.feature_columns),"fit_diagnostics":metrics}
        print("HEAD_FIT",name,str(obj.history_end),flush=True)
    return out,dict(training_fights=f.fight_id.nunique(),training_perspectives=len(f),heads=detail)
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--expected-stats-sha",required=True)
    p.add_argument("--family",choices=["reference","historical"],required=True)
    a=p.parse_args();require(not a.output.exists(),"No overwrites")
    t,hashes=load(a.dataset,a.expected_stats_sha)
    models,detail=reference(a.dataset) if a.family=="reference" else historical(t)
    a.output.mkdir(parents=True)
    files={}
    for n,obj in models.items():
        path=a.output/(n+".joblib");joblib.dump(obj,path,compress=3);files[n]=sha(path)
    report=dict(schema="WSHLX_DEC05_RECOVERED_ISOLATED_HEAD_REFIT_V1",family=a.family,history_through=DAY,input_hashes=hashes,detail=detail,model_sha256=files,research_only=True,production_migrated=False,real_predictions=0,post_refit_prospective_validation=False)
    (a.output/"manifest.json").write_text(json.dumps(report,indent=2,default=str)+"\n")
    print("RECOVERED_REFIT",json.dumps(report,default=str),flush=True)
if __name__=="__main__":main()
