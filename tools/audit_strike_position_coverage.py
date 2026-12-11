"""Coverage-only audit of striking location/position and reversal measurements.
No outcomes used as predictors; no model fitting or real matchups.
"""
import argparse,json,hashlib
from collections import Counter,defaultdict
from itertools import groupby
from pathlib import Path
import re
import pandas as pd
import rebuild_v027 as rb
from run_recovered_core_research import registration,load,require
from wshlx_ufc.round_method_v10 import strict_pair,strict_count
from wshlx_ufc.historical_data import txt

PAIR=("SIG.STR.","TOTAL STR.","HEAD","BODY","LEG","DISTANCE","CLINCH","GROUND")
TARGET=("HEAD","BODY","LEG")
POSITION=("DISTANCE","CLINCH","GROUND")
GROUPS=("target_partition","position_partition","total_strikes","reversals")
def valid_partition(p,fields):
    return all(p[k] is not None for k in ("SIG.STR.",*fields)) and tuple(sum(p[k][i] for k in fields) for i in (0,1))==p["SIG.STR."]
def summarize_counter(c):
    return {**dict(c),"coverage":{k:c[k]/c["fights"] if c["fights"] else None for k in GROUPS}}
def main():
    p=argparse.ArgumentParser();p.add_argument("--dataset",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();r=registration();t,h=load(a.dataset,r["dataset_hashes"]["ufc_fight_stats.csv"])
    require(h==r["dataset_hashes"],"Dataset drift")
    rb.TRAINING_CUTOFF=pd.Timestamp("2026-12-06",tz="UTC")
    fights,stats,_=rb.load_fights(a.dataset)
    require(len(fights)==8845,"Decisive cohort drift")
    rev=[k for k in ("REV.","REV") if k in stats.columns];require(len(rev)==1,"Reversal field")
    require(set(PAIR)<=set(stats.columns),"Missing source columns")
    by=dict(tuple(stats.groupby(["EVENT_KEY","BOUT_KEY","FIGHTER_KEY"],sort=False)))
    empty=stats.iloc[:0];annual=defaultdict(Counter);overall=Counter();issues=Counter()
    prior=defaultdict(Counter);prior_year=defaultdict(Counter)
    for day,batch in groupby(fights.sort_values("event_date").itertuples(index=False),key=lambda x:x.event_date):
        updates=[]
        for f in batch:
            ek,bk=map(rb.norm_text,(f.event,f.bout))
            ids=[rb.norm_name(x) for x in (f.fighter_a,f.fighter_b)]
            require(len(set(ids))==2,"Ambiguous identity")
            side=[];n=int(f.finish_round);y=str(day.year)
            for fid in ids:
                rr=by.get((ek,bk,fid),empty)
                rounds=[];quality=[]
                for x in rr.to_dict("records"):
                    m=re.fullmatch(r"(?:Round\s*)?(\d+)",txt(x["ROUND"]),re.I)
                    rounds.append(int(m[1]) if m else -1)
                    z={k:strict_pair(x[k]) for k in PAIR}
                    q={"target_partition":valid_partition(z,TARGET),"position_partition":valid_partition(z,POSITION),"total_strikes":z["TOTAL STR."] is not None and z["SIG.STR."] is not None and all(v>=w for v,w in zip(z["TOTAL STR."],z["SIG.STR."])),"reversals":strict_count(x[rev[0]]) is not None}
                    quality.append(q)
                    for k in PAIR:
                        if z[k] is None:issues[k+"_unmeasured_or_invalid"]+=1
                    for k,fields in (("target_partition",TARGET),("position_partition",POSITION)):
                        if all(z[j] is not None for j in ("SIG.STR.",*fields)) and not q[k]:issues[k+"_sum_mismatch"]+=1
                complete=sorted(rounds)==list(range(1,n+1)) and n>0
                if not complete:issues["incomplete_fighter_bout"]+=1
                side.append({k:complete and all(q[k] for q in quality) for k in GROUPS})
            both={k:all(z[k] for z in side) for k in GROUPS}
            for c in (overall,annual[y]):
                c["fights"]+=1
                for k in GROUPS:c[k]+=int(both[k])
                c["all_groups"]+=int(all(both.values()))
            c=prior_year[y];c["fights"]+=1
            for k in GROUPS:
                c[k+"_both_prior_1"]+=int(all(prior[z][k]>=1 for z in ids))
                c[k+"_both_prior_3"]+=int(all(prior[z][k]>=3 for z in ids))
            updates.append((ids,both))
        # Update only after all queries for the same calendar date are counted.
        for ids,both in updates:
            for fid in ids:
                for k in GROUPS:prior[fid][k]+=int(both[k])
    report=dict(schema="WSHLX_STRIKE_POSITION_COVERAGE_AUDIT_V1",history_through=r["history_through"],dataset_hashes=h,overall=summarize_counter(overall),annual={k:summarize_counter(v) for k,v in sorted(annual.items())},prior_measurement_availability_by_year={k:dict(v) for k,v in sorted(prior_year.items())},issues=dict(issues),same_day_history_excluded=True,models_trained=0,actual_predictions=0,production_migrated=False,limits="Paired complete rounds and source partition sums only. Counts are not measured striking damage, grappling transitions, escapes, or submission opportunities. Availability is not evidence of predictive value; no new model or tuning.")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x") as f:json.dump(report,f,indent=2,allow_nan=False)
    print("STRIKE_POSITION_COVERAGE",json.dumps(report,allow_nan=False))
if __name__=="__main__":main()
