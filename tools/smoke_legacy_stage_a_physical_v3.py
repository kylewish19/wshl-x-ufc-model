"""Exercise actual frozen legacy inference with fictional rotated pairings.
No CLI arguments, no saved predictions, no actual card inference or publication.
"""
import json,sys
from datetime import datetime,timezone,timedelta
from prepare_legacy_stage_a_physical_v3 import build_bundle,validate_request,sha,LINEAGE,ROOT,APPROVAL_BLOB,OFFICIAL_BLOB
from run_refreshed_three_view_card import SCHEMA,CUTOFF
from run_combined_refreshed_research import PROFILE_IDS
from audit_riyadh_refreshed_source_coverage import DRAFT,IDS
from wshlx_ufc.stage_b_frozen_audit import audit
from wshlx_ufc.stage_a_publication_receipt import verify_archive

def main():
    if sys.argv[1:]:raise ValueError("Fixture only")
    now=datetime(2026,12,4,15,tzinfo=timezone.utc)
    first=now+timedelta(days=1)
    original=json.loads(DRAFT.read_text())
    flat=[f[s] for f in original["fights"] for s in ("a","b")]
    roster={n:dict(name=n,regional_id=i,ufcstats_profile_id=p,identity_source_url="https://www.ufc.com/athlete/synthetic-fixture") for n,i,p in zip(flat,IDS,PROFILE_IDS,strict=True)}
    for n,i,p in (("Anvarbek Daniyalbekov",117690,"859e0dafd04fe1ca"),("Robert Bryczek",59865,"f96856f9d69fd7e4")):
        roster[n]=dict(name=n,regional_id=i,ufcstats_profile_id=p,identity_source_url="https://www.ufc.com/athlete/synthetic-fixture")
    revised=json.loads((ROOT/"research/lineups/ufcriyadh_2026-12-05_roster_observed_2026-11-30.json").read_text())
    ordered=[roster[f[s]] for f in revised["fights"] for s in ("a","b")]
    assert len(ordered)==28 and len({f["regional_id"] for f in ordered})==28
    blocked={frozenset((f["a"],f["b"])) for x in (original,revised) for f in x["fights"]}
    fights=[dict(a=ordered[2*i],b=ordered[2*((i+1)%14)+1],scheduled_rounds=5 if i==0 else 3,weight_class="Middleweight Bout") for i in range(14)]
    assert not any(frozenset((f["a"]["name"],f["b"]["name"])) in blocked for f in fights)
    lineup=dict(schema=SCHEMA,event="SYNTHETIC LEGACY FIXTURE ONLY",event_date="2026-12-05",first_fight_utc=first.isoformat(),lineup_source_url="https://www.ufc.com/event/synthetic-fixture",lineup_verified_by_caller=True,identity_verification_complete=True,verified_at_utc=now.isoformat(),UFC_history_current_through_last_completed_event_verified=True,last_completed_event_date=CUTOFF,fights=fights)
    lb=json.dumps(lineup).encode()
    req=dict(schema="WSHLX_LEGACY_STAGE_A_REQUEST_V3",physical_approval_git_blob_sha1=APPROVAL_BLOB,official_physical_git_blob_sha1=OFFICIAL_BLOB,lineup_sha256=sha(lb),feature_policy=LINEAGE,authorize_stage_a_freeze=True,matchup_evidence=[dict(regional_ids=[f["a"]["regional_id"],f["b"]["regional_id"]],written_review="SYNTHETIC ONLY, no actual matchup review",source_references=["SYNTHETIC ONLY"],manual_downgrade_reason=None) for f in fights])
    rb=json.dumps(req).encode()
    try:build_bundle(lb,rb,clock=lambda:now,synthetic=False)
    except ValueError as e:assert "Synthetic/live" in str(e)
    else:raise AssertionError("Fixture permitted in live path")
    files,clock=build_bundle(lb,rb,clock=lambda:now,synthetic=True)
    assert clock==first and len(files)==5
    sb,raw=files["stage_a_final_selection.json"],files["stage_a_model_raw_three_view.json"]
    s,r=json.loads(sb),json.loads(raw)
    assert s["run_kind"]=="SYNTHETIC_STAGE_A" and r["run_kind"]=="SYNTHETIC_STAGE_A_RAW"
    assert s["raw_model_sha256"]==sha(raw) and len(s["fights"])==len(r["fights"])==14
    assert len(r["artifact_git_blob_sha1"])==9
    ledger=r["physical_input_ledger"]
    assert len(ledger)==10 and ledger==s["physical_input_ledger"]
    assert {z["regional_id"] for z in ledger}=={117690,107541,121393,166491,138491}
    assert all(z["effective"] is not None and z["provisional"] for z in ledger)
    assert all(z["existing"] is None or z["existing"]==z["effective"] for z in ledger)
    assert sum(z["action"]=="FILL_MISSING" for z in ledger)==8
    ol=r["official_physical_input_ledger"]
    assert ol==s["official_physical_input_ledger"] and len(ol)==12
    assert all(z["old"] is None for z in ol)
    assert len({(z["regional_id"],z["field"]) for z in ol}|{(z["regional_id"],z["field"]) for z in ledger})==20
    print("PHYSICAL_LEDGER",json.dumps(ledger))
    assert all(x["stage_a_posture"]=="PASS" and not x["bet_authorized"] for x in s["fights"])
    receipt=json.loads(files["receipt-candidate.json"])
    assert receipt["file_sha256"]=={k:sha(v) for k,v in files.items() if k!="receipt-candidate.json"}
    candidates=[]
    for f in s["fights"]:
        for spec in (dict(kind="moneyline",side="a"),dict(kind="method",side="a",method="SUB"),dict(kind="double_chance",side="a",methods=["KO_TKO","SUB"]),dict(kind="goes_distance",outcome="YES"),dict(kind="total_rounds",direction="OVER",threshold=1.5),dict(kind="round_to_start",round=3,outcome="YES")):
            candidates.append(dict(candidate_id=str(len(candidates)+1),fight_no=f["fight_no"],fighter_a=f["a"],fighter_b=f["b"],market_spec=spec,american_odds=200,quoted_at_utc=now.isoformat(),source_reference="SYNTHETIC PRICE ONLY"))
    quotes=dict(event_date=s["event_date"],stage_a_sha256=sha(sb),sportsbook="FanDuel",prices_verified_before_fight=True,synthetic_fixture=True,candidates=candidates)
    result=audit(sb,raw,quotes,first_fight_utc=first.isoformat(),now=now.isoformat(),synthetic=True)
    assert result["quote_count"]==84 and result["official_approved_wagers"]==0
    quotes["synthetic_fixture"]=False
    try:audit(sb,raw,quotes,first_fight_utc=first.isoformat(),now=now.isoformat())
    except ValueError as e:assert "official Stage A" in str(e)
    else:raise AssertionError("Fixture accepted by live price audit")
    print(json.dumps(dict(status="SYNTHETIC_PHYSICAL_V3_BUNDLE_AND_PRICE_AUDIT_PASSED",fictional_fights=14,core_views=42,legacy_binaries=9,bundle_files=5,synthetic_quotes=84,official_wagers=0,actual_forecasts=0,actual_pairings=0,external_publication_verified=False)))
if __name__=="__main__":main()
