"""Prepare a NEW odds-blind Stage A bundle using legacy trained binaries.

The explicit request attests to verified lineup/evidence and corrected feature
history. A successful local bundle is NOT independent publication evidence.
No odds, bets, refreshed research refits or historical lock overwrites.
"""
from datetime import datetime,timezone
from pathlib import Path
import argparse,hashlib,json,subprocess,tempfile
import pandas as pd
from run_refreshed_three_view_card import gate,resolve,DB,SHA,a,source,prepare,batch_historical,FILES
from smoke_legacy_stage_a_refreshed_history import models,infer_row,ARTIFACTS
from wshlx_ufc.nonperformance import activity_dates_from_raw
from wshlx_ufc.stage_a_assembly import assemble_row
from riyadh_user_physical_overlay import APPROVAL, APPROVAL_BLOB, blob
from riyadh_complete_physical_overlay import prepare as prepare_physical, OFFICIAL, OFFICIAL_BLOB

ROOT=Path(__file__).resolve().parents[1]
LINEAGE="LEGACY_QATAR_BINARIES_CORRECTED_NOV21_COMPLETE_PHYSICAL_V3"

def sha(b):return hashlib.sha256(b).hexdigest()
def encode(d):return (json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
def require(ok,msg):
    if not ok:raise ValueError(msg)

def validate_request(lineup_bytes,request_bytes,now):
    d=json.loads(lineup_bytes);r=json.loads(request_bytes)
    first=gate(d,now)
    require(set(r)=={"schema","lineup_sha256","feature_policy","authorize_stage_a_freeze","matchup_evidence","physical_approval_git_blob_sha1","official_physical_git_blob_sha1"},"Exact authorization schema required")
    require(r["schema"]=="WSHLX_LEGACY_STAGE_A_REQUEST_V3" and r["lineup_sha256"]==sha(lineup_bytes),"Lineup digest mismatch")
    require(r["feature_policy"]==LINEAGE and r["authorize_stage_a_freeze"] is True,"Explicit corrected history policy authorization required")
    require(r["physical_approval_git_blob_sha1"]==APPROVAL_BLOB and blob(APPROVAL.read_bytes())==APPROVAL_BLOB,"User physical approval binding required")
    require(r["official_physical_git_blob_sha1"]==OFFICIAL_BLOB and blob(OFFICIAL.read_bytes())==OFFICIAL_BLOB,"Official physical source binding required")
    e=r["matchup_evidence"]
    require(isinstance(e,list) and len(e)==len(d["fights"]),"Complete matchup evidence required")
    bypair={}
    for x in e:
        require(set(x)=={"regional_ids","written_review","source_references","manual_downgrade_reason"},"Exact evidence schema")
        ids=x["regional_ids"]
        require(isinstance(ids,list) and len(ids)==2 and all(type(i) is int and i>0 for i in ids) and ids[0]!=ids[1],"Invalid evidence identities")
        key=tuple(sorted(ids))
        require(key not in bypair,"Duplicate evidence")
        require(isinstance(x["written_review"],str) and x["written_review"].strip(),"Written evidence required")
        refs=x["source_references"]
        require(isinstance(refs,list) and refs and all(isinstance(s,str) and s.strip() for s in refs),"Evidence source references required")
        m=x["manual_downgrade_reason"]
        require(m is None or isinstance(m,str) and m.strip(),"Document downgrade reason")
        bypair[key]=x
    require(set(bypair)=={tuple(sorted((f["a"]["regional_id"],f["b"]["regional_id"]))) for f in d["fights"]},"Evidence must match verified roster")
    return d,first,bypair

def relabel(row,pair):
    # Model uses source identities; market outputs use exact verified display names.
    require([row["a"],row["b"]]==[x["source_name"] for x in pair],"Source fighter orientation mismatch")
    names={x["source_name"]:x["display_name"] for x in pair}
    require(len(names)==2 and len(set(names.values()))==2,"Distinct source/display names required")
    row["a"],row["b"]=[x["display_name"] for x in pair]
    for k in ("winner_reference_pick","winner_v033_pick"):row[k]=names[row[k]]
    for k in ("historical_shadow","oof_unified_shadow"):
        row[k]["winner_pick"]=names[row[k]["winner_pick"]]
    row["identities"]=pair
    return row

def build_bundle(lb,rbq,*,clock,synthetic):
    """Shared inference and serialization; synthetic bundles never publish."""
    d,first,evidence=validate_request(lb,rbq,clock())
    require(type(synthetic) is bool and d['event'].startswith('SYNTHETIC ') == synthetic,'Synthetic/live separation required')
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    require(not subprocess.check_output(["git","status","--porcelain","--untracked-files=no"],cwd=ROOT,text=True).strip(),"Clean tracked code required")
    require(sha(DB.read_bytes())==SHA,"Regional identity source fingerprint mismatch")
    mods=models();t=source();_,static,history,coverage=prepare(t)
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)
        for k,v in FILES.items():t[k].to_csv(path/v,index=False)
        activity=activity_dates_from_raw(path)
    require(max(activity.values())<=pd.Timestamp("2026-11-21",tz="UTC"),"Activity source drift")
    con=a.get_tables(DB)
    try:pairs=resolve(t,d['fights'],con)
    finally:con.close()
    rows=[dict(names=tuple(z["source_name"] for z in pair),rounds=f["scheduled_rounds"],weight_class=f["weight_class"]) for f,pair in zip(d["fights"],pairs,strict=True)]
    day=pd.Timestamp(d["event_date"],tz="UTC")
    static,overrides,physical_ledger,official_physical_ledger=prepare_physical(pairs,static,day)
    hv=batch_historical(t,rows,day,{k:mods["historical_"+k] for k in ("winner","method","timing")},physical_overrides=overrides)
    raw=[];final=[]
    for i,(x,h,pair) in enumerate(zip(rows,hv,pairs,strict=True),1):
        row=relabel(infer_row(i,x,day,history,static,activity,mods,h),pair)
        ev=evidence[tuple(sorted(z["regional_id"] for z in pair))]
        f=assemble_row(row,provisional=synthetic,research_reason=ev["written_review"],manual_downgrade_reason=ev["manual_downgrade_reason"])
        f["identities"]=pair;f["research_source_references"]=ev["source_references"]
        raw.append(row);final.append(f)
    require(len(raw)==len(d["fights"]),"Card incomplete")
    now=clock();gate(d,now)
    common=dict(event=d["event"],event_date=d["event_date"],first_fight_utc=first.isoformat(),odds_used=False,runner_commit=commit,model_history_through="2026-11-21",feature_policy=LINEAGE,lineup_sha256=sha(lb),request_sha256=sha(rbq),bet_authorized=False,refreshed_research_promoted=False,physical_approval_git_blob_sha1=APPROVAL_BLOB,physical_input_ledger=physical_ledger,official_physical_git_blob_sha1=OFFICIAL_BLOB,official_physical_input_ledger=official_physical_ledger,physical_measurements_provisional=True)
    raw_bytes=encode({**common,"run_kind":("SYNTHETIC_STAGE_A_RAW" if synthetic else "OFFICIAL_STAGE_A_RAW"),"stage_a_frozen":False,"artifact_git_blob_sha1":{k:v[1] for k,v in ARTIFACTS.items()},"source_coverage":coverage,"fights":raw})
    final_bytes=encode({**common,"run_kind":("SYNTHETIC_STAGE_A" if synthetic else "OFFICIAL_STAGE_A"),"stage_a_frozen":True,"frozen_at_utc":now.isoformat(),"raw_model_sha256":sha(raw_bytes),"external_publication_verified":False,"simulation":{"joint_trials":10000,"timing_trials":10000},"governance":{"official_reference_coefficients_unchanged":True,"corrected_feature_history_explicitly_authorized":True,"historical_and_unified_shadow_only":True,"no_method_or_timing_bets_approved":True,"no_visual_tape_review_claim":True},"fights":final})
    files={"stage_a_model_raw_three_view.json":raw_bytes,"stage_a_final_selection.json":final_bytes,"lineup.json":lb,"request.json":rbq}
    files["receipt-candidate.json"]=encode({"schema":"WSHLX_STAGE_A_RECEIPT_CANDIDATE_V1","runner_commit":commit,"first_fight_utc":first.isoformat(),"file_sha256":{k:sha(v) for k,v in files.items()},"external_publication_verified":False})
    require(clock()<first,"Event began before bundle creation")
    return files,first

def main():
    raise RuntimeError("V3 CLI not registered; synthetic validation only")
    ap=argparse.ArgumentParser()
    for k in ("lineup","request","output"):ap.add_argument("--"+k,type=Path,required=True)
    args=ap.parse_args()
    require(not args.output.exists(),"Never overwrite Stage A")
    require(not args.output.resolve().is_relative_to(ROOT),"Output must be a fresh directory outside repository")
    lb,rbq=args.lineup.read_bytes(),args.request.read_bytes()
    files,first=build_bundle(lb,rbq,clock=lambda:datetime.now(timezone.utc),synthetic=False)
    require(datetime.now(timezone.utc)<first,"Event began before bundle creation")
    args.output.mkdir(parents=True,exist_ok=False)
    for name,data in files.items():
        with (args.output/name).open("xb") as out:out.write(data)
    require(datetime.now(timezone.utc)<first,"Event started during bundle creation; do not publish or grade")
    print(json.dumps({"status":"LOCAL_BUNDLE_ONLY_EXTERNAL_PUBLICATION_REQUIRED","fights":len(json.loads(files["stage_a_final_selection.json"])["fights"]),"stage_a_sha256":sha(files["stage_a_final_selection.json"]),"bet_authorized":False}))

if __name__=="__main__":main()
