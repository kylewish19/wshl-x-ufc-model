"""Validate independent GitHub publication metadata AND downloaded ZIP bytes.

Pure verification contract: the caller must retrieve unmodified API responses
and archive bytes from authenticated GitHub. A fabricated local metadata object
is not external proof. No prediction or betting approval.
"""
from datetime import datetime,timezone,timedelta
from io import BytesIO
import hashlib,json,re,zipfile

REPO="kylewish19/wshl-x-ufc-model"
RUNNER="5d8ef9750aa7cbe176ca20cc9f3ee33a549c2803"
RUNNER_V2="370e66578bf8eab731a8937c0ed8ee44273feb49"
RUNNER_V3="4fb2554201dca0d6ede4bf60c8b19263f799d36f"
FEATURE_V3="LEGACY_QATAR_BINARIES_CORRECTED_NOV21_COMPLETE_PHYSICAL_V3"
OFFICIAL_PHYSICAL="a0e85208f72aa8efe3bdcbbdfb1d5bf436a8ac5c"
OFFICIAL_VALUES={66342:(72.,75.),144783:(69.,69.),140692:(67.,66.5),133556:(69.5,71.5),146940:(75.,77.5),166491:(77.,None),107541:(65.,None)}
PHYSICAL_APPROVAL="660bcff3f0453b09ad4c6d93b76cc4049aa832f7"
FEATURE_V2="LEGACY_QATAR_BINARIES_CORRECTED_NOV21_USER_PHYSICAL_V2"
PHYSICAL_VALUES={117690:(70.,73.),107541:(65.,67.),121393:(73.,185/2.54),166491:(77.,78.),138491:(69.,70.)}
WORKFLOW=".github/workflows/ufc-legacy-stage-a-publication.yml"
NAMES={"stage_a_model_raw_three_view.json","stage_a_final_selection.json","lineup.json","request.json","receipt-candidate.json"}

def require(ok,msg):
    if not ok:raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def stamp(s):
    d=datetime.fromisoformat(s.replace("Z","+00:00"))
    require(d.tzinfo is not None,"Timezone required")
    return d.astimezone(timezone.utc)

def verify_archive(archive,artifact,run,*,retrieved_at,synthetic=False):
    require(type(synthetic) is bool,"Explicit fixture flag")
    require(run["repository"]["full_name"]==REPO and run["head_branch"]=="feature/historical-conditional-rates","Wrong repository or branch")
    require(run["path"]==WORKFLOW and run["event"]=="push","Wrong publication workflow")
    require(run["status"]=="completed" and run["conclusion"]=="success","Publication workflow did not finish successfully")
    require(type(run["id"]) is int and type(run["run_attempt"]) is int and type(artifact["id"]) is int,"Invalid GitHub identifiers")
    require(run["run_attempt"]==1,"Repeated publication attempt rejected")
    require(artifact["workflow_run"]["id"]==run["id"],"Artifact run mismatch")
    require(artifact["workflow_run"]["head_sha"]==run["head_sha"],"Artifact source commit mismatch")
    require(artifact["name"]==f'riyadh-legacy-stage-a-{run["id"]}-{run["run_attempt"]}',"Unexpected artifact name")
    require(artifact["expired"] is False,"Artifact expired")
    require(artifact["digest"]=="sha256:"+sha(archive),"Downloaded archive digest mismatch")
    require(artifact["size_in_bytes"]==len(archive),"Downloaded archive size mismatch")
    require(len(archive)<=25_000_000,"Unexpected archive size")
    with zipfile.ZipFile(BytesIO(archive)) as z:
        info=z.infolist()
        require(len(info)==len(NAMES) and {i.filename for i in info}==NAMES,"Unexpected archive entries")
        require(sum(i.file_size for i in info)<=50_000_000,"Unexpected expanded archive size")
        files={i.filename:z.read(i) for i in info}
    stage=json.loads(files["stage_a_final_selection.json"]);raw=json.loads(files["stage_a_model_raw_three_view.json"])
    receipt=json.loads(files["receipt-candidate.json"]);lineup=json.loads(files["lineup.json"]);request=json.loads(files["request.json"])
    require(receipt["schema"]=="WSHLX_STAGE_A_RECEIPT_CANDIDATE_V1","Wrong receipt schema")
    require(receipt["file_sha256"]=={k:sha(v) for k,v in files.items() if k!="receipt-candidate.json"},"Bundle fingerprint mismatch")
    require(synthetic or not stage["event"].startswith("SYNTHETIC"),"Synthetic event rejected in live receipt")
    require(stage["run_kind"]=="OFFICIAL_STAGE_A" and raw["run_kind"]=="OFFICIAL_STAGE_A_RAW","Wrong bundle kind")
    require(stage["stage_a_frozen"] is True and raw["stage_a_frozen"] is False and stage["odds_used"] is False and raw["odds_used"] is False,"Invalid frozen state")
    require(stage["bet_authorized"] is False and raw["bet_authorized"] is False,"Unexpected wager approval")
    runner=stage["runner_commit"]
    require(runner==raw["runner_commit"]==receipt["runner_commit"],"Runner mismatch")
    require(runner==RUNNER_V3 or (synthetic and runner in (RUNNER,RUNNER_V2)),"Unregistered runner")
    if runner in (RUNNER_V2,RUNNER_V3):
        require(request["schema"]==("WSHLX_LEGACY_STAGE_A_REQUEST_V3" if runner==RUNNER_V3 else "WSHLX_LEGACY_STAGE_A_REQUEST_V2") and request["authorize_stage_a_freeze"] is True,"Wrong V2 authorization")
        require(stage["feature_policy"]==raw["feature_policy"]==request["feature_policy"]==(FEATURE_V3 if runner==RUNNER_V3 else FEATURE_V2),"Wrong V2 feature policy")
        require(stage["physical_approval_git_blob_sha1"]==raw["physical_approval_git_blob_sha1"]==request["physical_approval_git_blob_sha1"]==PHYSICAL_APPROVAL,"Wrong physical approval")
        require(stage["physical_measurements_provisional"] is True and raw["physical_measurements_provisional"] is True,"Physical source classification missing")
        ledger=stage["physical_input_ledger"]
        require(ledger==raw["physical_input_ledger"] and len(ledger)==10,"Physical ledger mismatch")
        seen=set()
        for row in ledger:
            fid,field=row["regional_id"],row["field"]
            require(fid in PHYSICAL_VALUES and field in ("height","reach") and (fid,field) not in seen,"Unexpected physical ledger key")
            seen.add((fid,field))
            require(abs(row["approved"]-PHYSICAL_VALUES[fid][field=="reach"])<1e-9 and row["provisional"] is True,"Physical value mismatch")
            require((row["existing"] is None and row["action"]=="FILL_MISSING" and row["effective"]==row["approved"]) or (row["existing"] is not None and row["action"]=="PRESERVE_EXISTING" and row["existing"]==row["effective"]),"Physical overwrite or unsupported action")
    if runner==RUNNER_V3:
        require(stage["official_physical_git_blob_sha1"]==raw["official_physical_git_blob_sha1"]==request["official_physical_git_blob_sha1"]==OFFICIAL_PHYSICAL,"Official physical fingerprint mismatch")
        ol=stage["official_physical_input_ledger"]
        require(ol==raw["official_physical_input_ledger"] and len(ol)==12,"Official physical ledger mismatch")
        expected={(fid,field):v for fid,vals in OFFICIAL_VALUES.items() for field,v in zip(("height","reach"),vals) if v is not None}
        observed={}
        for row in ol:
            k=(row["regional_id"],row["field"])
            require(k in expected and k not in observed and row["old"] is None and row["new"]==expected[k],"Invalid official physical field")
            observed[k]=row["new"]
        require(observed==expected,"Incomplete official physical fields")
        for row in ledger:
            k=(row["regional_id"],row["field"])
            if k in expected:
                require(row["existing"]==row["effective"]==expected[k] and row["action"]=="PRESERVE_EXISTING","Official field overwritten")
            else:
                require(row["existing"] is None and row["action"]=="FILL_MISSING","Unexpected physical source drift")
    require(stage["raw_model_sha256"]==sha(files["stage_a_model_raw_three_view.json"]),"Raw forecast mismatch")
    require(stage["lineup_sha256"]==raw["lineup_sha256"]==request["lineup_sha256"]==sha(files["lineup.json"]),"Lineup fingerprint mismatch")
    require(stage["request_sha256"]==raw["request_sha256"]==sha(files["request.json"]),"Request fingerprint mismatch")
    require(stage["event"]==raw["event"]==lineup["event"] and stage["event_date"]==raw["event_date"]==lineup["event_date"]=="2026-12-05","Event mismatch")
    first=stamp(stage["first_fight_utc"]);frozen=stamp(stage["frozen_at_utc"]);published=stamp(artifact["created_at"]);completed=stamp(run["updated_at"]);retrieved=stamp(retrieved_at)
    require(first==stamp(raw["first_fight_utc"])==stamp(receipt["first_fight_utc"])==stamp(lineup["first_fight_utc"]),"Schedule mismatch")
    require(stamp(run["run_started_at"])<=frozen<=published<=completed<first and completed<=retrieved,"Publication not independently pre-event")
    require(first-frozen<=timedelta(hours=72),"Lock too early")
    return {"schema":"WSHLX_GITHUB_STAGE_A_RECEIPT_V1","run_kind":"SYNTHETIC_FIXTURE" if synthetic else "EXTERNAL_METADATA_CHECK","repository":REPO,"run_id":run["id"],"run_attempt":run["run_attempt"],"artifact_id":artifact["id"],"archive_sha256":sha(archive),"stage_a_sha256":sha(files["stage_a_final_selection.json"]),"raw_sha256":sha(files["stage_a_model_raw_three_view.json"]),"runner_commit":runner,"publication_commit":run["head_sha"],"published_at_utc":published.isoformat(),"completed_at_utc":completed.isoformat(),"first_fight_utc":first.isoformat(),"retrieved_at_utc":retrieved.isoformat(),"evidence_url":f"https://github.com/{REPO}/actions/runs/{run['id']}","caller_must_authenticate_github_response":True,"bet_authorized":False}
