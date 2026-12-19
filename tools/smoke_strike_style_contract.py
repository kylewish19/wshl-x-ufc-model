"""Synthetic future query contract, never actual forecasts or published picks."""
import argparse,json,hashlib,sqlite3
from datetime import date,datetime,timedelta,timezone
from pathlib import Path
import numpy as np
from run_strike_style_research import registered_models,query_features,infer,registration,load,require,REG,REFIT,sha,resolve,gate
from run_recovered_core_research import SCHEMA
from audit_worldwide_mma_history_v4 import aliases,namekey
from wshlx_ufc.historical_data import txt
from wshlx_ufc.strike_style_grade import grade
from wshlx_ufc.strike_style_cumulative import summarize
from collections import defaultdict
from wshlx_ufc.prefight_finish_resistance import _load_records
def main():
    p=argparse.ArgumentParser()
    for k in ("dataset","heads","db","output"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();r=registration();t,h=load(a.dataset,r["dataset_hashes"]["ufc_fight_stats.csv"])
    require(h==r["dataset_hashes"],"Source drift")
    models,priors,m=registered_models(a.heads,r)
    base=_load_records(a.dataset,date(2026,12,6))
    existing={frozenset((x["a"],x["b"])) for x in base}
    recent=set(t["stats"].iloc[-130:]["FIGHTER"])
    require(len(recent)==48 and sha(a.db)==r["identity_db"]["sha256"],"Recovered identity source")
    con=sqlite3.connect(a.db.resolve().as_uri()+"?mode=ro",uri=True)
    ali=aliases(con);raw=defaultdict(set);names=defaultdict(set)
    for z in t["fighters"].to_dict("records"):
        n=txt(z["FIGHTER"]);u=txt(z["URL"])
        if "/fighter-details/" in u:
            sid=u.rstrip("/").rsplit("/",1)[-1];raw[sid].add(n);names[n].add(sid)
    fighters={}
    for n in sorted(recent):
        if len(names[n])!=1:continue
        sid=next(iter(names[n]))
        owners={z[0] for z in con.execute("SELECT fighter_id FROM fighter_aliases WHERE source='ufcstats' AND source_id=?",(sid,))}
        if len(owners)!=1 or len(raw[sid])!=1:continue
        fid=next(iter(owners))
        if namekey(n) in ali.get(fid,set()):fighters[n]=dict(name=n,regional_id=fid,ufcstats_profile_id=sid,identity_source_url="https://ufcstats.com/fighter-details/"+sid)
    roster=sorted(fighters)
    pairs=[];used=set()
    for u in roster:
        if u in used:continue
        v=next((n for n in reversed(roster) if n!=u and n not in used and frozenset((u,n)) not in existing),None)
        if v is None:continue
        pairs.append((u,v));used.update((u,v))
        if len(pairs)==14:break
    require(len(pairs)==14,"Synthetic fixture shortage")
    first=datetime(2026,12,10,15,tzinfo=timezone.utc);created=first-timedelta(hours=24)
    lineup=dict(schema=SCHEMA,event="SYNTHETIC STRIKE STYLE CONTRACT ONLY",event_date="2026-12-10",first_fight_utc=first.isoformat(),lineup_source_url="https://www.ufc.com/event/synthetic-test",lineup_verified_by_caller=True,identity_verification_complete=True,verified_at_utc=created.isoformat(),UFC_history_current_through_last_completed_event_verified=True,last_completed_event_date=r["history_through"],fights=[dict(a=fighters[u],b=fighters[v],scheduled_rounds=5 if i<2 else 3,weight_class="Middleweight Bout") for i,(u,v) in enumerate(pairs)])
    require(gate(lineup,created,r["history_through"])==first,"Synthetic gate")
    ids=resolve(t,lineup["fights"],con);con.close()
    require([tuple(z["source_name"] for z in pair) for pair in ids]==pairs,"Identity orientation")
    ff=query_features(a.dataset,"2026-12-10",pairs)
    forecasts=[]
    require(len(ff)==14 and all(x[1][0]>0 and x[1][30]>0 for x in ff),"Recovered style exposure")
    for i,v in enumerate(ff,1):
        rounds=5 if i<=2 else 3
        result=infer(models,priors,v,rounds,i)
        require(set(result)=={"linear_joint","strike_style_joint"},"Model views")
        forecasts.append(dict(fight_no=i,identities=ids[i-1],scheduled_rounds=rounds,models=result))
        for z in result.values():
            require(len(z["survival_150s"])==2*rounds and np.isclose(sum(z["six_joint"].values()),1) and np.isclose(sum(z["joint_simulation_10000"].values()),1),"Inference mass")
    try:query_features(a.dataset,"2026-12-05",pairs)
    except ValueError:pass
    else:raise AssertionError("Same-day source leakage accepted")
    lock=dict(schema="WSHLX_STRIKE_STYLE_PROSPECTIVE_V1",run_kind="SYNTHETIC_CONTRACT_TEST",event=lineup["event"],event_date=lineup["event_date"],first_fight_utc=first.isoformat(),generated_at_utc=created.isoformat(),lineup_sha256=hashlib.sha256(json.dumps(lineup,sort_keys=True).encode()).hexdigest(),registration_sha256=sha(REG),refit_evidence_sha256=sha(REFIT),runner_commit="0"*40,model_hashes=m["artifact_hashes"],dataset_hashes=h,history_through=r["history_through"],fights=forecasts,research_only=True,odds_used=False,bet_authorized=False,production_migrated=False,external_publication_verified=False)
    blob=json.dumps(lock,allow_nan=False).encode()
    evidence=dict(sha256=hashlib.sha256(blob).hexdigest(),externally_verified_by_caller=True,evidence_url="https://example.invalid/fixture",published_at_utc=(created+timedelta(minutes=1)).isoformat())
    actual=dict(event=lock["event"],event_date=lock["event_date"],results_verified_by_caller=True,verified_at_utc=(first+timedelta(days=1)).isoformat(),fights=[])
    for i,f in enumerate(forecasts):
        u,v=[z["regional_id"] for z in f["identities"]];method=("KO_TKO","SUB","DEC")[i%3]
        actual["fights"].append(dict(fight_no=i+1,regional_ids=[v,u],status="NC" if i==13 else "DECISIVE",winner_id=(u,v)[i%2],method=method,elapsed_seconds=f["scheduled_rounds"]*300 if method=="DEC" else 200+i,timing_eligible=True))
    for bad in ({**evidence,"sha256":"0"*64},{**evidence,"published_at_utc":first.isoformat()}):
        try:grade(blob,actual,bad,synthetic=True)
        except ValueError:pass
        else:raise AssertionError("Invalid publication proof accepted")
    try:grade(blob,actual,evidence)
    except ValueError:pass
    else:raise AssertionError("Synthetic lock accepted")
    g=grade(blob,actual,evidence,synthetic=True)
    require(g["unique_decisive_bouts"]==13 and len(g["models"])==2 and all(v["n"]==13 for v in g["timing"].values()),"Grade coverage")
    total=summarize([g],synthetic=True);require(total["unique_decisive_bouts"]==13 and total["graded_events"]==1,"Cumulative coverage")
    try:summarize([g])
    except ValueError:pass
    else:raise AssertionError("Synthetic grade accepted")
    report=dict(schema="WSHLX_STRIKE_STYLE_CONTRACT_SMOKE_V1",resolved_fixture_fighters=28,fixture_decisive=13,excluded_NC=1,tamper_rejected=True,late_publication_rejected=True,synthetic_lock_rejected=True,synthetic_grade_rejected=True,training_fights=m["training_fights"],artifact_hashes=m["artifact_hashes"],fictional_bouts=14,recovered_fixture_fighters=28,model_views=28,three_round_fixtures=12,five_round_fixtures=2,simulation_trials_per_view=10000,mirror_checks=True,same_day_cutoff_rejected=True,actual_predictions=0,production_migrated=False,limits="Fictional matchups and labels only. External publication authenticity remains caller responsibility.")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x") as f:json.dump(report,f,indent=2,allow_nan=False)
    print("STRIKE_STYLE_CONTRACT",json.dumps(report,allow_nan=False))
if __name__=="__main__":main()
