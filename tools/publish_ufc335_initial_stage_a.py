"""Immutable UFC335 initial Stage A snapshot, distinct from final weigh-in lock."""
import argparse,json,hashlib,subprocess
from pathlib import Path
from datetime import datetime,timezone
from collections import Counter
from run_recovered_core_research import ROOT,require,gate
from wshlx_ufc.stage_a_assembly import assemble_row
POLICY=ROOT/"research/lineups/ufc335_2026-12-12_stage_a_publication_policy.json"
def sha(b):return hashlib.sha256(b).hexdigest()
def encode(d):return (json.dumps(d,indent=2,allow_nan=False)+"\n").encode()
def main():
    p=argparse.ArgumentParser()
    for k in ("original","physical","core","style","challengers","output"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();now=datetime.now(timezone.utc)
    require(not a.output.exists() and not a.output.resolve().is_relative_to(ROOT),"Exclusive external directory")
    pb=POLICY.read_bytes();policy=json.loads(pb)
    require(policy["schema"]=="WSHLX_UFC335_STAGE_A_PUBLICATION_POLICY_V1" and policy["primary_source"]=="physical" and policy["physical_policy"]=="OFFICIAL_UFC_MISSING_FIELDS_ONLY","Policy")
    lb=(ROOT/policy["lineup_path"]).read_bytes();lineup=json.loads(lb);first=gate(lineup,now,policy["history_through"])
    eb=(ROOT/policy["review_path"]).read_bytes();e=json.loads(eb);ob=(ROOT/policy["physical_observation_path"]).read_bytes();o=json.loads(ob)
    require(len(e["fights"])==len(lineup["fights"])==13,"Review coverage")
    files={"lineup.json":lb,"policy.json":pb,"written-review.json":eb,"physical-observations.json":ob}
    reports={}
    for k,h in policy["source_sha256"].items():
        b=getattr(a,k).read_bytes();require(sha(b)==h,"Source digest "+k)
        d=json.loads(b);require(d["run_kind"]=="PRELIMINARY_NOT_FROZEN" and not d["odds_used"] and not d["official_stage_a_frozen"] and len(d["fights"])==13,"Source scope")
        require(d["event_date"]==lineup["event_date"],"Event mismatch")
        reports[k]=d;files[k+"-source.json"]=b
    raw=reports["physical"];require(raw["mode"]=="legacy" and raw["physical_overrides_applied"] and raw["physical_observation_sha256"]==sha(ob),"Wrong physical source")
    expected={(x["regional_id"],k):x[k+"_in"] for x in o["fighters"] for k in ("height","reach") if x[k+"_in"] is not None}
    actual={(x["regional_id"],x["field"]):x["new"] for x in raw["physical_input_ledger"]}
    require(len(expected)==len(actual)==len(raw["physical_input_ledger"])==7 and actual==expected and all(x["old"] is None for x in raw["physical_input_ledger"]),"Physical ledger mismatch")
    rows=[]
    for i,(r,review,f) in enumerate(zip(raw["fights"],e["fights"],lineup["fights"],strict=True),1):
        ids=r["identities"];require(r["fight_no"]==review["fight_no"]==i and [x["regional_id"] for x in ids]==[f[k]["regional_id"] for k in ("a","b")],"Identity mismatch")
        require(r["scheduled_rounds"]==f["scheduled_rounds"],"Round mismatch")
        for d in reports.values():require(d["fights"][i-1]["identities"]==ids,"Comparison roster drift")
        z=assemble_row(r,provisional=False,research_reason=review["written_review"],manual_downgrade_reason=review["manual_downgrade_reason"])
        z["identities"]=ids;z["research_source_references"]=e["sources"];z["bet_authorized"]=False
        rows.append(z)
    counts=dict(Counter(x["stage_a_posture"] for x in rows));require(counts=={"PASS":7,"LEAN":6},"Unexpected posture drift")
    created=datetime.now(timezone.utc);require(now<=created<first,"Publication time")
    report=dict(schema="WSHLX_UFC335_INITIAL_STAGE_A_SNAPSHOT_V1",run_kind="INITIAL_STAGE_A_SNAPSHOT",event=lineup["event"],event_date=lineup["event_date"],first_fight_utc=first.isoformat(),snapshot_at_utc=created.isoformat(),runner_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),history_through=policy["history_through"],lineup_sha256=sha(lb),policy_sha256=sha(pb),raw_model_sha256=policy["source_sha256"]["physical"],stage_a_frozen=False,initial_snapshot_locked=True,external_publication_verified=False,odds_used=False,bet_authorized=False,physical_input_ledger=raw["physical_input_ledger"],weigh_in_review_pending=True,posture_counts=counts,fights=rows,limits="Initial immutable snapshot, not final official lock or registered prospective receipt. Source forecasts preserve their original classifications. No manual winner overrides, no wagers.")
    files["initial-stage-a.json"]=encode(report)
    files["receipt-candidate.json"]=encode(dict(schema="WSHLX_UFC335_INITIAL_SNAPSHOT_RECEIPT_CANDIDATE_V1",first_fight_utc=first.isoformat(),snapshot_at_utc=created.isoformat(),file_sha256={k:sha(v) for k,v in files.items()},external_publication_verified=False,stage_a_frozen=False,bet_authorized=False))
    a.output.mkdir(parents=True,exist_ok=False)
    for k,v in files.items():
        with (a.output/k).open("xb") as fp:fp.write(v)
    require(datetime.now(timezone.utc)<first,"Late output")
    print("UFC335_INITIAL_SNAPSHOT",json.dumps(dict(posture_counts=counts,stage_a_sha256=sha(files["initial-stage-a.json"]),receipt_sha256=sha(files["receipt-candidate.json"]),snapshot_at_utc=created.isoformat(),first_fight_utc=first.isoformat(),fights=13,official_stage_a_frozen=False,odds_used=False)))
if __name__=="__main__":main()
