"""Exercise registered core runner helpers, real source identities and isolated grader.
Only fictional nonhistorical pairs, invented labels and timestamps; publish no forecasts.
"""
import argparse,hashlib,json,sqlite3
from datetime import datetime,timedelta,timezone
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import rebuild_v027 as rb
from run_recovered_core_research import registration,models,resolve,gate,REG,sha,SCHEMA,load,require
from run_refreshed_three_view_card import evaluate
from refit_reference_identity_corrected import rebuild
from audit_worldwide_mma_history_v4 import aliases,namekey
from wshlx_ufc.historical_data import txt
from wshlx_ufc.joint_coherence_shadow import JOINT_KEYS
from wshlx_ufc.recovered_core_grade import grade
from wshlx_ufc.recovered_core_cumulative import summarize
def main():
    p=argparse.ArgumentParser()
    for k in ("dataset","reference","offsets","historical","db","output"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    r=registration();t,hashes=load(a.dataset,r["dataset_hashes"]["ufc_fight_stats.csv"])
    require(hashes==r["dataset_hashes"] and sha(a.db)==r["identity_db"]["sha256"],"Input digest")
    refs,historical=models(a,r)
    rb.TRAINING_CUTOFF=pd.Timestamp("2026-12-06",tz="UTC")
    fights,stats,static=rb.load_fights(a.dataset)
    _,history,coverage=rebuild(fights,rb.aggregate_fight_stats(fights,stats),static)
    require(len(fights)==8845 and coverage==r["coverage"],"History coverage")

    con=sqlite3.connect(a.db.resolve().as_uri()+"?mode=ro",uri=True)
    ali=aliases(con);raw=defaultdict(set);by_name=defaultdict(set)
    for z in t["fighters"].to_dict("records"):
        n=txt(z["FIGHTER"]);u=txt(z["URL"])
        if "/fighter-details/" in u:
            sid=u.rstrip("/").rsplit("/",1)[-1];raw[sid].add(n);by_name[n].add(sid)
    roster={}
    for n in sorted(set(t["stats"].iloc[-130:]["FIGHTER"])):
        if len(by_name[n])!=1:continue
        sid=next(iter(by_name[n]))
        owners={z[0] for z in con.execute("SELECT fighter_id FROM fighter_aliases WHERE source='ufcstats' AND source_id=?",(sid,))}
        if len(raw[sid])!=1 or len(owners)!=1:continue
        fid=next(iter(owners))
        if namekey(n) not in ali.get(fid,set()):continue
        roster[n]=dict(name=n,regional_id=fid,ufcstats_profile_id=sid,identity_source_url="https://ufcstats.com/fighter-details/"+sid)
    used=set();fixtures=[]
    existing={frozenset((rb.norm_name(x.fighter_a),rb.norm_name(x.fighter_b))) for x in fights.itertuples(index=False)}
    recovered_names=set(t["stats"].iloc[-130:]["FIGHTER"])
    require(len(recovered_names)==48,"Recovered fighter population")
    target=fights[fights.event_date.dt.strftime("%Y-%m-%d").isin(["2026-11-14","2026-11-21"])]
    for x in target.iloc[::-1].itertuples(index=False):
        names=(x.fighter_a,x.fighter_b);keys={rb.norm_name(n) for n in names}
        if len(keys)!=2 or keys&used or not keys.issubset(static) or not all(n in roster for n in names):continue
        fixtures.append((names,x.weight_class));used.update(keys)
        if len(fixtures)==14:break
    require(len(fixtures)==14,"Fixture shortage")
    require(all(n in recovered_names for pair,_ in fixtures for n in pair),"Fixtures must exercise recovered history")
    for shift in range(1,14):
        rows=[{"names":(z[0][0],fixtures[(i+shift)%14][0][1]),"rounds":5 if i in (0,1) else 3,"weight_class":z[1].replace("Title ","")} for i,z in enumerate(fixtures)]
        if not any(frozenset(rb.norm_name(n) for n in x["names"]) in existing for x in rows):break
    else:raise ValueError("No nonhistorical fixture permutation")
    first=datetime(2026,12,7,15,tzinfo=timezone.utc);created=first-timedelta(hours=24)
    lineup=dict(schema=SCHEMA,event="SYNTHETIC RECOVERED CORE CONTRACT ONLY",event_date=first.date().isoformat(),first_fight_utc=first.isoformat(),lineup_source_url="https://www.ufc.com/event/synthetic-contract-fixture",lineup_verified_by_caller=True,identity_verification_complete=True,verified_at_utc=created.isoformat(),UFC_history_current_through_last_completed_event_verified=True,last_completed_event_date=r["history_through"],fights=[dict(a=roster[x["names"][0]],b=roster[x["names"][1]],scheduled_rounds=x["rounds"],weight_class=x["weight_class"]) for x in rows])
    require(gate(lineup,created,r["history_through"])==first,"Fixture gate")
    try:gate(lineup,first,r["history_through"])
    except ValueError:pass
    else:raise AssertionError("Late event accepted")
    identities=resolve(t,lineup["fights"],con)
    require([tuple(z["source_name"] for z in pair) for pair in identities]==[x["names"] for x in rows],"Resolved orientation drift")
    con.close()
    day=pd.Timestamp(first.date(),tz="UTC")
    result=evaluate(t,rows,day,static,history,refs,historical)
    for row,pair in zip(result,identities,strict=True):row["identities"]=pair
    require(len(result)==14,"Fixture count")
    for f in result:
        require(not f["bet_authorized"],"Unexpected authorization")
        for name in ("reference","historical","unified"):
            v=f["models"][name]
            require(set(v["coherence"])=={"raw","winner_aligned","winner_and_timing_aligned"},"Coherence missing")
            pa=v["winner_p_a"]
            for k,j in v["coherence"].items():
                require(set(j)==set(JOINT_KEYS) and all(np.isfinite(x) and x>0 for x in j.values()) and np.isclose(sum(j.values()),1),"Joint distribution")
                if k!="raw":require(np.isclose(sum(j[z] for z in JOINT_KEYS if z.startswith("A_")),pa),"Winner margin")
                if k=="winner_and_timing_aligned":require(np.isclose(sum(j[z] for z in JOINT_KEYS if not z.endswith("_DEC")),v["timing_direct"]["GTD_NO"]),"Finish margin")
                require(np.isclose(sum(v["joint_simulations_10000"][k].values()),1),"Simulation mass")
            require(len(v["hazards_30s"])==10*f["scheduled_rounds"],"Round schedule")

    lock=dict(schema="WSHLX_RECOVERED_CORE_PROSPECTIVE_RESEARCH_V1",run_kind="SYNTHETIC_CONTRACT_TEST",scope="THREE_VIEW_RESEARCH_SIDECAR_ONLY",event=lineup["event"],event_date=lineup["event_date"],first_fight_utc=first.isoformat(),generated_at_utc=created.isoformat(),history_through=r["history_through"],lineup_sha256=hashlib.sha256(json.dumps(lineup,sort_keys=True).encode()).hexdigest(),registration_sha256=sha(REG),runner_commit="0"*40,dataset_hashes=hashes,model_hashes={k:r[k] for k in ("reference_hashes","offset_hashes","historical_hashes")},identity_db_sha256=r["identity_db"]["sha256"],fights=result,research_only=True,odds_used=False,bet_authorized=False,production_migrated=False,external_publication_verified=False,official_stage_a_frozen=False)
    blob=json.dumps(lock,allow_nan=False).encode()
    evidence=dict(sha256=hashlib.sha256(blob).hexdigest(),published_at_utc=(created+timedelta(minutes=1)).isoformat(),externally_verified_by_caller=True,evidence_url="https://example.invalid/synthetic-contract")
    actual=dict(event=lock["event"],event_date=lock["event_date"],verified_at_utc=(first+timedelta(days=1)).isoformat(),results_verified_by_caller=True,fights=[])
    for i,f in enumerate(result):
        ids=[z["regional_id"] for z in f["identities"]];m=("KO_TKO","SUB","DEC")[i%3]
        actual["fights"].append(dict(fight_no=f["fight_no"],regional_ids=ids[::-1],status="NC" if i==13 else "DECISIVE",winner_id=ids[i%2],method=m,timing_eligible=True,went_distance=m=="DEC"))
    for label,proof in (("tamper",{**evidence,"sha256":"0"*64}),("late",{**evidence,"published_at_utc":first.isoformat()})):
        try:grade(blob,actual,proof,synthetic=True)
        except ValueError:pass
        else:raise AssertionError(label+" accepted")
    try:grade(blob,actual,evidence)
    except ValueError as exc:require("run kind" in str(exc),"Incorrect fixture rejection")
    else:raise AssertionError("Synthetic lock accepted")
    g=grade(blob,actual,evidence,synthetic=True)
    require(g["unique_decisive_bouts"]==13 and len(g["models"])==len(g["double_chance_accuracy"])==9,"Grade cardinality")
    require(all(v["n"]==13 for v in g["timing_gtd"].values()),"Timing cardinality")
    total=summarize([g],synthetic=True)
    require(total["unique_decisive_bouts"]==13 and total["graded_events"]==1,"Cumulative cardinality")
    try:summarize([g])
    except ValueError as exc:require("run kind" in str(exc),"Incorrect cumulative fixture rejection")
    else:raise AssertionError("Synthetic grade accepted")
    report=dict(schema="WSHLX_RECOVERED_CORE_CONTRACT_SMOKE_V1",registration_sha256=sha(REG),history_through=r["history_through"],coverage=coverage,identity_db_sha256=r["identity_db"]["sha256"],available_recovered_roster=len(roster),resolved_fixture_fighters=28,fictional_bouts=14,fixture_decisive=13,excluded_NC=1,model_variants=9,simulations_per_variant=10000,late_gate_rejected=True,tampered_digest_rejected=True,late_publication_rejected=True,synthetic_lock_rejected_by_real_grader=True,synthetic_grade_rejected_by_real_cumulative=True,actual_prospective_fights=0,actual_predictions_published=0,production_migrated=False,limits="Tests actual identity DB and model artifacts with fictional matchups and labels. External publication authenticity is not established by this test.")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x") as h:json.dump(report,h,indent=2,allow_nan=False)
    print("RECOVERED_CORE_CONTRACT",json.dumps(report,allow_nan=False))
if __name__=="__main__":main()
