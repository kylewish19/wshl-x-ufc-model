"""Verify authentic GitHub API metadata + downloaded archive before grading research.
The workflow retrieves the source files with its read-only GitHub token.
"""
import argparse,json,hashlib,zipfile
from pathlib import Path
from datetime import datetime,timezone,timedelta
from io import BytesIO
REPO="kylewish19/wshl-x-ufc-model"
RUN=48441062163
ARTIFACT=16351711680
HEAD="90479f4dbc811aec14c18b8b79cad34f1aaea06d"
NAMES={"recovered-core.json","strike-style.json","lineup.json","receipt-candidate.json"}
def sha(b):return hashlib.sha256(b).hexdigest()
def stamp(x):return datetime.fromisoformat(x.replace("Z","+00:00"))
def require(ok,msg):
    if not ok:raise ValueError(msg)
def main():
    p=argparse.ArgumentParser()
    for k in ("run","artifact","archive","output"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();run=json.loads(a.run.read_bytes());art=json.loads(a.artifact.read_bytes());archive=a.archive.read_bytes()
    require(run["id"]==RUN and run["repository"]["full_name"]==REPO and run["head_sha"]==HEAD and run["head_branch"]=="feature/historical-conditional-rates","Run identity")
    require(run["run_attempt"]==1 and run["event"]=="push" and run["path"]==".github/workflows/ufc335-registered-research-publication.yml" and run["status"]=="completed" and run["conclusion"]=="success","Run status")
    require(art["id"]==ARTIFACT and art["name"]==f"ufc335-registered-research-{RUN}-1" and art["workflow_run"]["id"]==RUN and art["workflow_run"]["head_sha"]==HEAD and not art["expired"],"Artifact identity")
    require(art["digest"]=="sha256:"+sha(archive) and art["size_in_bytes"]==len(archive) and len(archive)<25_000_000,"Archive digest")
    with zipfile.ZipFile(BytesIO(archive)) as z:
        info=z.infolist();require(len(info)==len(NAMES) and {i.filename for i in info}==NAMES and sum(i.file_size for i in info)<50_000_000,"Archive members")
        files={i.filename:z.read(i) for i in info}
    proof=json.loads(files["receipt-candidate.json"]);lineup=json.loads(files["lineup.json"]);first=stamp(lineup["first_fight_utc"])
    require(proof["schema"]=="WSHLX_UFC335_RESEARCH_PUBLICATION_CANDIDATE_V1" and proof["file_sha256"]=={k:sha(v) for k,v in files.items() if k!="receipt-candidate.json"},"File fingerprints")
    require(proof["matches_preliminary_within_absolute_1e_12"] is True and proof["max_absolute_difference"]<=1e-12 and stamp(proof["first_fight_utc"])==first,"Reproduction")
    published=stamp(art["created_at"]);completed=stamp(run["updated_at"]);retrieved=datetime.now(timezone.utc)
    require(stamp(run["run_started_at"])<=published<=completed<first and completed<=retrieved,"Independent timestamp")
    receipts={}
    for k in ("recovered-core.json","strike-style.json"):
        d=json.loads(files[k]);created=stamp(d["generated_at_utc"])
        require(d["run_kind"]=="PROSPECTIVE_RESEARCH" and d["research_only"] and not d["odds_used"] and not d["bet_authorized"] and not d["production_migrated"],"Scope")
        require(d["event_date"]==lineup["event_date"]=="2026-12-12" and stamp(d["first_fight_utc"])==first and d["lineup_sha256"]==sha(files["lineup.json"]),"Event lineage")
        require(stamp(run["run_started_at"])<=created<=published and first-created<=timedelta(hours=72),"Forecast timestamp")
        require(len(d["fights"])==len(lineup["fights"])==13,"Card coverage")
        for f,l in zip(d["fights"],lineup["fights"],strict=True):
            require([x["regional_id"] for x in f["identities"]]==[l[s]["regional_id"] for s in ("a","b")] and f["scheduled_rounds"]==l["scheduled_rounds"],"Roster")
        receipts[k]=dict(sha256=sha(files[k]),published_at_utc=published.isoformat(),externally_verified_by_caller=True,evidence_url=f"https://github.com/{REPO}/actions/runs/{RUN}")
    result=dict(schema="WSHLX_UFC335_RESEARCH_VERIFIED_RECEIPTS_V1",source_run_id=RUN,artifact_id=ARTIFACT,archive_sha256=sha(archive),retrieved_at_utc=retrieved.isoformat(),published_at_utc=published.isoformat(),completed_at_utc=completed.isoformat(),first_fight_utc=first.isoformat(),receipts=receipts,external_publication_verified=True,verification_method="Authenticated GitHub REST metadata and original downloaded archive bytes; SHA256 and timestamps verified by separate workflow.",graded_fights=0,official_stage_a_frozen=False,bet_authorized=False)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x") as f:json.dump(result,f,indent=2)
    print("UFC335_RESEARCH_RECEIPTS",json.dumps(result))
if __name__=="__main__":main()
