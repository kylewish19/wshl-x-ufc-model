"""Inventory 45 existing missing paired-stat bouts; never fabricate stats.
Uses the same Nov21 identity-corrected source as the Dec5 extension's
verified prior coverage. Dec5 added 14 paired bouts, no additional missing.
"""
import json,tempfile,math
from pathlib import Path
from collections import Counter
import pandas as pd
import numpy as np
import rebuild_v027 as rb
from refit_reference_identity_corrected import source,FILES

def require(ok,msg):
    if not ok:raise ValueError(msg)

def source_id(x):
    if pd.isna(x):return ""
    return str(x).strip().rstrip("/").rsplit("/",1)[-1]

def json_safe(value,path="$",missing=None):
    """Convert only missing/nonfinite scalar values; keep an explicit path audit."""
    if missing is None:missing=[]
    if isinstance(value,dict):
        return {str(k):json_safe(v,path+"."+str(k),missing) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return [json_safe(v,path+"["+str(i)+"]",missing) for i,v in enumerate(value)]
    if isinstance(value,np.generic):value=value.item()
    if value is None:return None
    if isinstance(value,float) and not math.isfinite(value):
        missing.append(path);return None
    if pd.isna(value):
        missing.append(path);return None
    if not isinstance(value,(str,int,float,bool)):
        raise TypeError("Unexpected JSON field "+path+": "+str(type(value)))
    return value

def selfcheck():
    paths=[]
    v=json_safe({"nested":[np.float64(float("nan")),float("inf"),pd.NA,0,False,"known"]},missing=paths)
    require(v=={"nested":[None,None,None,0,False,"known"]},"Serialization regression")
    require(len(paths)==3,"Missing path audit regression")
    json.dumps(v,allow_nan=False)

def main():
    selfcheck()
    t=source()
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)
        for k,v in FILES.items():t[k].to_csv(p/v,index=False)
        rb.TRAINING_CUTOFF=pd.Timestamp("2026-11-22",tz="UTC")
        fights,stats,static=rb.load_fights(p)
    agg=rb.aggregate_fight_stats(fights,stats)
    require(len(fights)==8831,"Source population drift")
    require(not fights.fight_key.duplicated().any(),"Duplicate decisive fight")
    by_bout={k:g for k,g in stats.groupby(["EVENT_KEY","BOUT_KEY"],sort=False)}
    by_url={}
    if "URL" in stats:
        for k,g in stats.groupby(stats.URL.map(source_id),sort=False):
            if k:by_url[k]=g
    missing=[];counts=Counter();paired=0
    for f in fights.itertuples(index=False):
        key=(rb.norm_text(f.event),rb.norm_text(f.bout))
        sides=[rb.norm_name(f.fighter_a),rb.norm_name(f.fighter_b)]
        present=[bool(agg.get((*key,s))) for s in sides]
        if all(present):
            paired+=1;continue
        raw=by_bout.get(key)
        url=by_url.get(source_id(f.fight_url))
        names=[] if raw is None else sorted(set(raw.FIGHTER.astype(str)))
        url_names=[] if url is None else sorted(set(url.FIGHTER.astype(str)))
        duration=float(f.duration_seconds)
        if not math.isfinite(duration):reason="MISSING_OR_INVALID_DURATION"
        elif duration<=0:reason="NONPOSITIVE_DURATION"
        elif raw is None and url is not None:reason="FIGHT_ID_MATCH_BOUT_KEY_MISMATCH"
        elif raw is None:reason="NO_MATCHING_RAW_ROUND_ROWS"
        elif not any(present):reason="BOTH_FIGHTER_KEYS_UNMATCHED"
        else:reason="ONE_FIGHTER_KEY_UNMATCHED"
        counts[reason]+=1
        missing.append(dict(fight_key=f.fight_key,event=f.event,date=f.event_date.date().isoformat(),
            fighter_a=f.fighter_a,fighter_b=f.fighter_b,method=f.method,duration_seconds=duration if math.isfinite(duration) else None,
            fight_url=None if pd.isna(f.fight_url) else str(f.fight_url),aggregate_a_present=present[0],aggregate_b_present=present[1],
            raw_bout_rows=0 if raw is None else len(raw),raw_bout_fighters=names,
            raw_fight_id_rows=0 if url is None else len(url),raw_fight_id_fighters=url_names,reason=reason))
    require(paired==8786 and len(missing)==45,"Missing coverage drift")
    report=dict(schema="WSHLX_MISSING_PAIRED_STATS_INVENTORY_V1",source_history_through="2026-11-21",
        prior_decisive=8831,prior_paired=paired,missing=45,reason_counts=dict(counts),
        missing_by_year=dict(Counter(x["date"][:4] for x in missing)),rows=missing,
        no_repairs=True,no_training=True,no_promotion=True,limitations="Existing aggregate pairing flag is not per-field completeness. Source ID matches are candidates only; no name-only repairs or zero imputation. Dec5 extension previously verified same missing count.")
    missing_paths=[]
    report=json_safe(report,missing=missing_paths)
    report["nonfinite_export_fields"]=missing_paths
    print("MISSING_EXPORT_FIELDS",json.dumps(missing_paths))
    print("MISSING_PAIRED_STATS",json.dumps(report,allow_nan=False))
    with Path("missing_paired_stats_inventory.json").open("x") as f:json.dump(report,f,indent=2,allow_nan=False)
if __name__=="__main__":main()
