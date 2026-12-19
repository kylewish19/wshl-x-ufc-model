"""UFC 335 initial research execution, not an official Stage A freeze.

Resolve exact archived ownership and externally corroborated Sherdog IDs.
Missing physical values stay missing; regional and physical review remains open.
Never enter this preliminary output in a prospective ledger or Stage B.
"""
import argparse,hashlib,json,sqlite3,subprocess
from collections import defaultdict
from datetime import datetime,timezone,timedelta,date
from pathlib import Path
import numpy as np
import pandas as pd
import rebuild_v027 as rb
from run_recovered_core_research import registration,load,require,resolve,sha,ROOT,REG,models
from run_refreshed_three_view_card import evaluate,batch_historical
from refit_reference_identity_corrected import rebuild
from audit_worldwide_mma_history_v4 import aliases,namekey
from wshlx_ufc.historical_data import txt
from wshlx_ufc.prefight_finish_resistance import _load_records
from wshlx_ufc.nonperformance import activity_dates_from_raw
from wshlx_ufc.simulation import simulate_joint_outcomes
DRAFT=ROOT/"research/lineups/ufc335_2026-12-12_stage_a_draft.json"
EVIDENCE=ROOT/"research/lineups/ufc335_2026-12-12_initial_identity_physical_evidence.json"
METHODS=("KO","SUB","DEC")
def read(p):return json.loads(p.read_bytes())
def matchup_identity(t,d,audit,evidence,con,records):
    require(audit["draft_sha256"]==sha(DRAFT) and audit["exact_profile_candidates"]==24 and audit["both_sides_resolver_passed"]==11,"Input audit drift")
    by={z["fight_no"]:z for z in audit["fights"]}
    evidence_by={z["name"]:z for z in evidence["identity_disambiguation"]}
    profiles=defaultdict(set);ali=aliases(con)
    for x in t["fighters"].to_dict("records"):
        n=txt(x["FIGHTER"]);u=txt(x["URL"])
        if "/fighter-details/" in u:profiles[u.rstrip("/").rsplit("/",1)[-1]].add(n)
    out=[];crosswalk=[]
    for f in d["fights"]:
        row={k:f[k] for k in ("scheduled_rounds","weight_class")}
        for side in ("a","b"):
            x=by[f["fight_no"]][side];name=f[side]
            require(x["name"]==name,"Draft identity drift")
            if x["status"]=="EXACT_PROFILE_CANDIDATE":
                row[side]={k:x[k] for k in ("name","regional_id","ufcstats_profile_id","identity_source_url")}
                continue
            ev=evidence_by[name]
            owners={z[0] for z in con.execute("SELECT fighter_id FROM fighter_aliases WHERE source='sherdog' AND source_id=?",(ev["sherdog_id"],))}
            require(len(owners)==1 and owners.issubset(set(x["regional_candidates"])),"Sherdog identity ownership: "+name)
            fid=next(iter(owners));require(namekey(name) in ali[fid],"Regional alias mismatch")
            owned={z[0] for z in con.execute("SELECT source_id FROM fighter_aliases WHERE source='ufcstats' AND fighter_id=?",(fid,))}
            require(len(owned)==1,"Ambiguous UFCStats ownership")
            sid=next(iter(owned));require(len(profiles[sid])==1,"Ambiguous archive profile")
            source=next(iter(profiles[sid]))
            require(any(r["date"].isoformat()==ev["prior_date"] and {namekey(r["a"]),namekey(r["b"])}=={namekey(source),namekey(ev["prior_opponent"])} for r in records),"External dated opponent not corroborated: "+name)
            row[side]=dict(name=name,regional_id=fid,ufcstats_profile_id=sid,identity_source_url=ev["source"])
            crosswalk.append(dict(name=name,regional_id=fid,ufcstats_profile_id=sid,sherdog_id=ev["sherdog_id"],dated_opponent_match=True))
        out.append(row)
    require(len(crosswalk)==2,"Missing disambiguation")
    identities=resolve(t,out,con)
    require(len({z["regional_id"] for pair in identities for z in pair})==26,"Roster collision")
    return out,identities,crosswalk
def pick(p,j,ids):
    side="A" if p>=.5 else "B";m=max(METHODS,key=lambda m:j[side+"_"+m])
    return dict(winner=ids[0 if side=="A" else 1]["display_name"],winner_probability=float(max(p,1-p)),method=m,exact_probability=float(j[side+"_"+m]))
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=("core","legacy"),required=True)
    for k in ("dataset","db","audit","output"):p.add_argument("--"+k,type=Path,required=True)
    for k in ("reference","historical","offsets","heads"):p.add_argument("--"+k,type=Path)
    a=p.parse_args();now=datetime.now(timezone.utc)
    r=registration();d=read(DRAFT);audit=read(a.audit);ev=read(EVIDENCE)
    first=datetime.fromisoformat(d["first_fight_utc"].replace("Z","+00:00"))
    require(timedelta(0)<first-now<=timedelta(hours=72),"Outside preliminary event window")
    require(d["odds_used"] is False and not d["stage_a_frozen"] and not ev["stage_a_frozen"] and d["last_completed_event_date_observed"]==r["history_through"],"Draft gate")
    require(not a.output.exists() and not a.output.resolve().is_relative_to(ROOT),"Exclusive external output required")
    t,h=load(a.dataset,r["dataset_hashes"]["ufc_fight_stats.csv"])
    require(h==r["dataset_hashes"]==audit["dataset_hashes"] and sha(a.db)==r["identity_db"]["sha256"]==audit["identity_db_sha256"],"Source digest")
    records=_load_records(a.dataset,date(2026,12,6))
    require(max(x["date"] for x in records).isoformat()==r["history_through"],"Source cutoff")
    con=sqlite3.connect(a.db.resolve().as_uri()+"?mode=ro",uri=True)
    try:lineup,ids,crosswalk=matchup_identity(t,d,audit,ev,con,records)
    finally:con.close()
    rows=[dict(names=tuple(z["source_name"] for z in pair),rounds=f["scheduled_rounds"],weight_class=f["weight_class"]) for f,pair in zip(lineup,ids,strict=True)]
    review_path=ROOT/"research/lineups/ufc335_2026-12-12_friday_weigh_in_review.json"
    review=read(review_path)
    require(review["event_date"]==d["event_date"] and len(review["fights"])==13,"Friday review mismatch")
    for i,(x,rr,pair) in enumerate(zip(rows,review["fights"],ids,strict=True),1):
        require(rr["fight_no"]==i and rr["regional_ids"]==[z["regional_id"] for z in pair] and rr["scheduled_rounds"]==x["rounds"] and rr["original_weight_class"]==x["weight_class"],"Friday identity or schedule drift")
        require(rr["updated_weight_class"]==("Catchweight Bout" if i==8 else x["weight_class"]),"Unexpected contract change")
        x["weight_class"]=rr["updated_weight_class"]
    day=pd.Timestamp(d["event_date"],tz="UTC");summary=[]
    from prospective_physical_overlay import build_overrides,patch_static
    observation=ROOT/"research/lineups/ufc335_2026-12-12_physical_observed_2026-12-09.json"
    if a.mode=="style":
        from run_strike_style_research import registered_models,query_features,infer
        mm,priors,manifest=registered_models(a.heads,r);features=query_features(a.dataset,d["event_date"],[x["names"] for x in rows])
        results=[dict(fight_no=i,models=infer(mm,priors,v,x["rounds"],i)) for i,(v,x) in enumerate(zip(features,rows,strict=True),1)]
        hashes=manifest["artifact_hashes"]
        for f,pair in zip(results,ids,strict=True):
            summary.append(dict(fight_no=f["fight_no"],picks={n:pick(v["p_a"],v["six_joint"],pair) for n,v in f["models"].items()}))
    else:
        rb.TRAINING_CUTOFF=pd.Timestamp("2026-12-06",tz="UTC")
        f,s,static=rb.load_fights(a.dataset)
        _,history,cov=rebuild(f,rb.aggregate_fight_stats(f,s),static)
        require(len(f)==8845 and cov==r["coverage"],"Historical cohort drift")
        overrides,ledger=build_overrides(read(observation),ids,d["event_date"],static)
        require(len(ledger)==7,"Expected seven missing official fields")
        if a.mode=="core":
            ref,hist=models(a,r);results=evaluate(t,rows,day,static,history,ref,hist,physical_overrides=overrides)
            hashes={k:r[k] for k in ("reference_hashes","offset_hashes","historical_hashes")}
            for f,pair in zip(results,ids,strict=True):
                summary.append(dict(fight_no=f["fight_no"],picks={n+":"+k:pick(v["winner_p_a"],j,pair) for n,v in f["models"].items() for k,j in v["coherence"].items()}))
        else:
            from smoke_legacy_stage_a_refreshed_history import models as legacy_models,infer_row,ARTIFACTS
            mods=legacy_models();activity=activity_dates_from_raw(a.dataset)
            require(max(activity.values())<=pd.Timestamp("2026-12-05",tz="UTC"),"Activity cutoff")
            hv=batch_historical(t,rows,day,{k:mods["historical_"+k] for k in ("winner","method","timing")},physical_overrides=overrides)
            static=patch_static(static,overrides)
            results=[infer_row(i,x,day,history,static,activity,mods,y) for i,(x,y) in enumerate(zip(rows,hv,strict=True),1)]
            hashes={k:v[1] for k,v in ARTIFACTS.items()}
            for f,pair in zip(results,ids,strict=True):
                v=f["historical_shadow"];u=f["oof_unified_shadow"]
                # Keep additional native joint simulations explicitly labeled.
                v["joint_sim_10000"]=simulate_joint_outcomes(v["joint_method"],trials=10000,seed=121226+f["fight_no"])
                summary.append(dict(fight_no=f["fight_no"],picks={"legacy_reference":pick(f["winner_reference_p_a"],f["joint_calibrated"],pair),"legacy_historical":pick(v["winner_p_a"],v["joint_method"],pair),"legacy_unified":pick(u["winner_p_a"],u["joint_method"],pair)}))
    require(len(results)==len(summary)==13,"Incomplete card")
    for f,pair,row in zip(results,ids,rows,strict=True):
        f["identities"]=pair;f["scheduled_rounds"]=row["rounds"]
    created=datetime.now(timezone.utc);require(now<=created<first,"Late execution")
    report=dict(schema="WSHLX_UFC335_FRIDAY_CATCHWEIGHT_SENSITIVITY_V1",run_kind="PRELIMINARY_NOT_FROZEN",mode=a.mode,event=d["event"],event_date=d["event_date"],first_fight_utc=first.isoformat(),generated_at_utc=created.isoformat(),friday_review_sha256=sha(review_path),draft_sha256=sha(DRAFT),evidence_sha256=sha(EVIDENCE),registration_sha256=sha(REG),input_audit_sha256=sha(a.audit),runner_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),dataset_hashes=h,identity_db_sha256=sha(a.db),model_hashes=hashes,crosswalk=crosswalk,history_through=r["history_through"],fights=results,summary=summary,physical_overrides_applied=True,physical_input_ledger=ledger,physical_observation_sha256=sha(observation),odds_used=False,research_only=True,official_stage_a_frozen=False,bet_authorized=False,production_migrated=False,external_publication_verified=False,limits="Separate research-only sensitivity to the revised catchweight category and the same seven official fields, no historical training changes. Actual scale weights are context only, not an unsupported numerical feature. Remaining missing fields unfilled. Legacy binaries on recovered feature history are a separate diagnostic, not the official lock. No prospective credit or Stage B authorization.")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x") as fp:json.dump(report,fp,indent=2,allow_nan=False)
    from wshlx_ufc.double_chance_tracking import choose
    props=[]
    if a.mode=="legacy":
        for x in results:
            v=x["historical_shadow"];u=x["oof_unified_shadow"]
            props.append(dict(fight_no=x["fight_no"],dc=[choose(p,j) for p,j in ((x["winner_reference_p_a"],x["joint_calibrated"]),(v["winner_p_a"],v["joint_method"]),(u["winner_p_a"],u["joint_method"]))],timing=[x["timing_v033_direct"],v["timing_direct"],u["timing_direct"]]))
    print("UFC335_FRIDAY_SENSITIVITY",json.dumps(dict(mode=a.mode,summary=summary,props=props,review_observed_at_utc=review["observed_at_utc"],generated_at_utc=created.isoformat(),clock_after_review=created>=datetime.fromisoformat(review["observed_at_utc"].replace("Z","+00:00")),report_sha256=sha(a.output),odds_used=False,official_stage_a_frozen=False),allow_nan=False))
if __name__=="__main__":main()
