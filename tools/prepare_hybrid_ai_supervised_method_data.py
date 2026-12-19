"""Prepare grouped, chronological supervised conditional-method examples.

Only the observed winner's observed method is labeled. Both profile orders
stay in one partition. No 2026 outcomes are exported or used in fitting.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile
import pandas as pd
import rebuild_v027 as rb
from run_refreshed_three_view_card import source
from refit_reference_identity_corrected import rebuild, FILES
from prepare_hybrid_ai_v01_diagnostic import flip_key
from wshlx_ufc.hybrid_ai_v01 import FEATURES, anonymous_profile
from wshlx_ufc.hybrid_ai_v03 import conditional_prompt

LABEL={"KO":"1","SUB":"2","DEC":"3"}
WINDOWS={"train":("2021-01-01","2025-01-01"),"validation":("2025-01-01","2026-01-01")}

def require(ok,msg):
    if not ok:raise ValueError(msg)

def examples(frame):
    records=[];counts=Counter();missing=Counter();seen=set()
    for _,r in frame.sort_values(["event_date","event","fight_key"]).iterrows():
        flip,fid=flip_key(r)
        require(fid not in seen,"Duplicate fight")
        seen.add(fid)
        a,b=[anonymous_profile({k:float(r[s+"_"+k]) if s+"_"+k in r else None for k in FEATURES}) for s in ("a","b")]
        winner="A" if r["winner_is_a"] else "B"
        if flip:
            a,b=b,a
            winner="B" if winner=="A" else "A"
        rounds=int(r["scheduled_seconds"])//300
        method=r["method"]
        require(method in LABEL and rounds in (3,5),"Unsupported outcome or duration")
        counts[method]+=1
        for prof in (a,b):
            for k,v in prof.items():
                if v is None:missing[k]+=1
        for i,(first,second,side) in enumerate(((a,b,winner),(b,a,"B" if winner=="A" else "A"))):
            records.append(dict(fight_id=fid,orientation=i,prompt=conditional_prompt(first,second,rounds,side),completion=LABEL[method]))
    require(len(records)==2*len(seen),"Pair coverage mismatch")
    return records,seen,dict(counts),dict(missing)

def write_jsonl(path,rows):
    with path.open("xb") as f:
        for r in rows:
            f.write((json.dumps(r,sort_keys=True,allow_nan=False)+"\n").encode())
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    require(not a.output.exists(),"Existing output")
    t=source()
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        for k,v in FILES.items():t[k].to_csv(root/v,index=False)
        rb.TRAINING_CUTOFF=pd.Timestamp("2026-01-01",tz="UTC")
        fights,stats,static=rb.load_fights(root)
    (w,m,_),_,coverage=rebuild(fights,rb.aggregate_fight_stats(fights,stats),static)
    dates=pd.to_datetime(w["event_date"],utc=True)
    require((dates<pd.Timestamp("2026-01-01",tz="UTC")).all(),"Post-cutoff fight present")
    require(w["fight_key"].is_unique,"Nonunique reconstructed fights")
    a.output.mkdir(parents=True,exist_ok=False)
    ids={};manifest=dict(schema="WSHLX_HYBRID_SUPERVISED_METHOD_DATA_V1",cutoff_exclusive="2026-01-01",partitions={},training_performed=False,odds_used=False,production_changes=False,coverage=coverage)
    for name,(start,end) in WINDOWS.items():
        frame=w.loc[(dates>=pd.Timestamp(start,tz="UTC"))&(dates<pd.Timestamp(end,tz="UTC"))]
        records,ids[name],counts,missing=examples(frame)
        require(len(ids[name])>0 and set(counts)==set(LABEL),"Empty partition or missing class")
        out=a.output/(name+".jsonl")
        manifest["partitions"][name]=dict(start=start,end_exclusive=end,fights=len(ids[name]),examples=len(records),method_counts=counts,missing_profile_fields=missing,sha256=write_jsonl(out,records))
    require(not ids["train"]&ids["validation"],"Fight leakage across partitions")
    require(sum(len(s) for s in ids.values())==2526,"Pre-2026 cohort count changed")
    manifest["limitations"]=["Two orientations per fight are correlated, not independent observations","Only observed winner method labeled; no counterfactual labels","Latest archived physical profiles may differ from historical measurements","No model parameters updated"]
    (a.output/"manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n")
    print(json.dumps(manifest,allow_nan=False))
if __name__=="__main__":main()
