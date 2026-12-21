"""UFC335 final Friday legacy Stage A lock. Preserve original snapshot and research."""
import argparse,json,hashlib,subprocess
from pathlib import Path
from datetime import datetime,timezone,timedelta
from collections import Counter
from wshlx_ufc.stage_a_assembly import assemble_row
from wshlx_ufc.double_chance_tracking import choose
from run_recovered_core_research import ROOT,require,gate
from publish_ufc335_initial_stage_a import sha,encode,POLICY
FRIDAY=ROOT/"research/lineups/ufc335_2026-12-12_friday_weigh_in_review.json"
LEGACY_SHA="d789de2454773d360752b04907f2992756d016928a311032284c84a40fc01013"
CORE_SHA="efc40ff7ca30a8fb74ca414aeba319027d8ca36a95f964183046f2a4dfc20973"
INITIAL_SHA="3cf771b19dd1562c0e4df23b9580cdd9c81b4e882d8d6a98bf771276066e5817"
def stamp(x):return datetime.fromisoformat(x.replace("Z","+00:00"))
def main():
    p=argparse.ArgumentParser()
    for k in ("initial","legacy","core","output"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();now=datetime.now(timezone.utc)
    require(not a.output.exists() and not a.output.resolve().is_relative_to(ROOT),"Exclusive external output")
    require(not subprocess.check_output(["git","status","--porcelain","--untracked-files=no"],cwd=ROOT,text=True).strip(),"Tracked source drift")
    policy=json.loads(POLICY.read_bytes());fb=FRIDAY.read_bytes();review=json.loads(fb)
    require(review["schema"]=="WSHLX_UFC335_FRIDAY_REVIEW_V1" and not review["odds_used"],"Friday review scope")
    observed=stamp(review["observed_at_utc"])
    first=stamp(review["first_fight_utc"])
    require(observed<=now<first and first-now<=timedelta(hours=72),"Friday deadline")
    ib=(a.initial/"initial-stage-a.json").read_bytes()
    require(sha(ib)==INITIAL_SHA,"Initial snapshot drift")
    initial=json.loads(ib)
    prior=json.loads((a.initial/"receipt-candidate.json").read_bytes())
    for k,h in prior["file_sha256"].items():require(sha((a.initial/k).read_bytes())==h,"Initial file digest "+k)
    require(initial["initial_snapshot_locked"] and not initial["stage_a_frozen"] and not initial["odds_used"],"Initial scope")
    lb=(a.initial/"lineup.json").read_bytes();lineup=json.loads(lb)
    old_lineup=json.loads(lb)
    require(lineup["event_date"]==review["event_date"]=="2026-12-12","Event")
    require(len(review["fights"])==len(lineup["fights"])==len(initial["fights"])==13,"Roster size")
    lineup["verified_at_utc"]=review["observed_at_utc"]
    for i,(f,w) in enumerate(zip(lineup["fights"],review["fights"],strict=True),1):
        require(w["fight_no"]==i and [f[s]["regional_id"] for s in ("a","b")]==w["regional_ids"] and f["scheduled_rounds"]==w["scheduled_rounds"] and f["weight_class"]==w["original_weight_class"],"Roster change")
        require(w["updated_weight_class"]==("Catchweight Bout" if i==8 else f["weight_class"]),"Unexpected contract")
        f["weight_class"]=w["updated_weight_class"]
    require(gate(lineup,now,policy["history_through"])==first,"Lineup deadline")
    require(review["fights"][7]["contracted_catchweight_lb"]==222,"Catchweight")
    rawb=a.legacy.read_bytes();cb=a.core.read_bytes()
    require(sha(rawb)==LEGACY_SHA and sha(cb)==CORE_SHA,"Friday model digest")
    raw=json.loads(rawb);core=json.loads(cb)
    oldraw=json.loads((a.initial/"physical-source.json").read_bytes())
    for d,mode in ((raw,"legacy"),(core,"core")):
        require(d["schema"]=="WSHLX_UFC335_FRIDAY_CATCHWEIGHT_SENSITIVITY_V1" and d["mode"]==mode and not d["odds_used"] and not d["official_stage_a_frozen"] and d["friday_review_sha256"]==sha(fb),"Friday source scope")
        require(observed<=stamp(d["generated_at_utc"])<first and len(d["fights"])==13,"Friday source timing")
        require(d["physical_input_ledger"]==oldraw["physical_input_ledger"] and d["dataset_hashes"]==oldraw["dataset_hashes"],"Source drift")
    require(raw["model_hashes"]==oldraw["model_hashes"],"Legacy model drift")
    e=json.loads((a.initial/"written-review.json").read_bytes())
    rows=[];props=[]
    for i,(r,old,c,w,ev,prev) in enumerate(zip(raw["fights"],oldraw["fights"],core["fights"],review["fights"],e["fights"],initial["fights"],strict=True),1):
        require(r["identities"]==old["identities"]==c["identities"]==prev["identities"] and r["fight_no"]==i and r["weight_class"]==w["updated_weight_class"]==c["weight_class"],"Identity or division")
        require(r["scheduled_rounds"]==w["scheduled_rounds"]==c["scheduled_rounds"],"Rounds")
        notes=[x for x in review["notes"] if x["fight_no"]==i]
        reason=ev["written_review"]+" Friday review: both made revised contracted weight. "+" ".join(x["evidence"] for x in notes)
        z=assemble_row(r,provisional=False,research_reason=reason,manual_downgrade_reason=ev["manual_downgrade_reason"])
        require(z["official_reference_pick"]==prev["official_reference_pick"] and z["stage_a_posture"]==prev["stage_a_posture"],"Unexpected posture change")
        z["identities"]=r["identities"];z["research_source_references"]=e["sources"]+review["source_urls"]+[u for n in notes for u in n["source_urls"]]
        z["weigh_in"]=w;z["bet_authorized"]=False
        rows.append(z)
        v=r["historical_shadow"];u=r["oof_unified_shadow"]
        props.append(dict(fight_no=i,dc=[choose(p,j) for p,j in ((r["winner_reference_p_a"],r["joint_calibrated"]),(v["winner_p_a"],v["joint_method"]),(u["winner_p_a"],u["joint_method"]))],timing=[r["timing_v033_direct"],v["timing_direct"],u["timing_direct"]]))
    counts=dict(Counter(x["stage_a_posture"] for x in rows))
    require(counts=={"PASS":7,"LEAN":6},"Posture drift")
    frozen=datetime.now(timezone.utc);require(observed<=frozen<first,"Deadline")
    updated=encode(lineup)
    request=encode(dict(schema="WSHLX_UFC335_FRIDAY_FINAL_POLICY_V1",lineup_sha256=sha(updated),friday_review_sha256=sha(fb),initial_snapshot_sha256=INITIAL_SHA,raw_source_sha256=LEGACY_SHA,core_sensitivity_sha256=CORE_SHA,decision="Continue established Stage A workflow after Friday review; preserve primary legacy Reference, use verified physical fields and revised catchweight category only. No unsupported scale-weight or injury adjustment. Registered research remains fixed. No manual winner flips or wager approval.",authorization_basis="User requested Friday review and continuation of existing Stage A workflow; exact implementation policy selected by assistant.",bet_authorized=False))
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    final=encode(dict(schema="WSHLX_UFC335_FINAL_STAGE_A_V1",run_kind="OFFICIAL_STAGE_A",event=lineup["event"],event_date=lineup["event_date"],first_fight_utc=first.isoformat(),frozen_at_utc=frozen.isoformat(),runner_commit=commit,history_through="2026-12-05",lineup_sha256=sha(updated),request_sha256=sha(request),raw_model_sha256=LEGACY_SHA,initial_snapshot_sha256=INITIAL_SHA,friday_review_sha256=sha(fb),stage_a_frozen=True,external_publication_verified=False,odds_used=False,bet_authorized=False,registered_research_preserved=True,physical_input_ledger=raw["physical_input_ledger"],posture_counts=counts,fights=rows,limits="Friday freeze candidate. No promotion or price analysis. Subsequent verified lineup change requires separate version; never overwrite. Existing older event receipt tooling does not certify this schema."))
    files={"stage_a_final_selection.json":final,"stage_a_model_raw_three_view.json":rawb,"lineup.json":updated,"request.json":request,"friday-review.json":fb,"initial-stage-a.json":ib,"friday-core-sensitivity.json":cb,"props-direct.json":encode(props)}
    files["receipt-candidate.json"]=encode(dict(schema="WSHLX_UFC335_FINAL_RECEIPT_CANDIDATE_V1",runner_commit=commit,first_fight_utc=first.isoformat(),file_sha256={k:sha(v) for k,v in files.items()},external_publication_verified=False,bet_authorized=False))
    a.output.mkdir(parents=True,exist_ok=False)
    for n,b in files.items():
        with (a.output/n).open("xb") as f:f.write(b)
    require(datetime.now(timezone.utc)<first,"Late output")
    print("UFC335_FINAL_STAGE_A",json.dumps(dict(stage_a_sha256=sha(final),raw_sha256=sha(rawb),receipt_sha256=sha(files["receipt-candidate.json"]),frozen_at_utc=frozen.isoformat(),first_fight_utc=first.isoformat(),posture_counts=counts,fights=13,odds_used=False,bet_authorized=False,external_publication_verified=False)))
if __name__=="__main__":main()
