"""Draft Stage A assembly using existing posture logic; not a freeze."""
import argparse,json,hashlib
from pathlib import Path
from datetime import datetime,timezone
from collections import Counter
from wshlx_ufc.stage_a_assembly import assemble_row
from run_recovered_core_research import ROOT,require,sha
REVIEW=ROOT/"research/lineups/ufc335_2026-12-12_written_review_draft.json"
HASHES={"original":"04ff83eb948a4a910ffefb278ea1bf012ed9338de72ef1ece6383ed8ee3224a8","physical":"cba47829957c0a22f896202130494877c39d0c7c0896f10297b987e7a9a795d6"}
def main():
    p=argparse.ArgumentParser()
    for k in (*HASHES,"output"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();e=json.loads(REVIEW.read_bytes());require(e["status"]=="PRE_FREEZE_REVIEW_NOT_AUTHORIZATION" and len(e["fights"])==13,"Evidence scope")
    out={}
    for k,h in HASHES.items():
        path=getattr(a,k);require(sha(path)==h,"Archived input drift")
        d=json.loads(path.read_bytes())
        require(d["mode"]=="legacy" and d["run_kind"]=="PRELIMINARY_NOT_FROZEN" and not d["odds_used"] and not d["official_stage_a_frozen"],"Not preliminary legacy source")
        require(d["physical_overrides_applied"]==(k=="physical") and len(d["fights"])==13,"Input variant")
        require(datetime.now(timezone.utc)<datetime.fromisoformat(d["first_fight_utc"]),"Event already started")
        assembled=[]
        for r,n in zip(d["fights"],e["fights"],strict=True):
            require(r["fight_no"]==n["fight_no"],"Review order")
            # Evaluate conditional posture assuming the already audited roster is accepted.
            # This does not attest to an official request, or publish a frozen forecast.
            z=assemble_row(r,provisional=False,research_reason=n["written_review"],manual_downgrade_reason=n["manual_downgrade_reason"])
            z["identities"]=r["identities"];z["research_source_references"]=e["sources"]
            z["draft_only"]=True;z["bet_authorized"]=False
            assembled.append(z)
        out[k]=assembled
    require(all(a0["identities"]==b0["identities"] for a0,b0 in zip(out["original"],out["physical"],strict=True)),"Identity drift")
    report=dict(schema="WSHLX_UFC335_STAGE_A_DRAFT_ASSEMBLY_V1",run_kind="DRAFT_NOT_FROZEN",source_hashes=HASHES,review_sha256=sha(REVIEW),variants=out,odds_used=False,stage_a_frozen=False,bet_authorized=False,limits="Conditional posture assessment, provisional=False solely to show policy results if audited roster accepted; no official approval implied. Both input versions kept, neither adopted as official. No visual tape review.")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x") as f:json.dump(report,f,indent=2,allow_nan=False)
    print("UFC335_DRAFT_POSTURE",json.dumps({k:[dict(fight_no=x["fight_no"],pick=x["official_reference_pick"],p=x["official_reference_probability"],confidence=x["confidence_10_model_raw"],posture=x["stage_a_posture"],tier=x["confidence_tier_after_research"],reasons=x["posture_reasons"]) for x in v] for k,v in out.items()},allow_nan=False))
if __name__=="__main__":main()
