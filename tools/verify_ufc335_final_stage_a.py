"""Independent verification of UFC335 final Friday Stage A publication."""
import argparse,hashlib,json,zipfile
from pathlib import Path
from io import BytesIO
from datetime import datetime,timezone,timedelta
REPO="kylewish19/wshl-x-ufc-model"
RUN=48888982823
ARTIFACT=16575482907
HEAD="8d1b12506796c1be8d57a0b8627173a2b00c79db"
RUNNER="f5d6ea6cabddd8115626542b5c9d6b85cdabdbef"
FINAL="d7dd314a56c43fda3654a0f79bfd4d9d33c0afda30bbe2653501684b9cf2e583"
RAW="d789de2454773d360752b04907f2992756d016928a311032284c84a40fc01013"
RECEIPT="44e4dce2aaf3bfd861424d39b75b2ea0d01dd2005b1ee0c6b45e388f40ebdb74"
INITIAL="3cf771b19dd1562c0e4df23b9580cdd9c81b4e882d8d6a98bf771276066e5817"
CORE="efc40ff7ca30a8fb74ca414aeba319027d8ca36a95f964183046f2a4dfc20973"
NAMES={"stage_a_final_selection.json","stage_a_model_raw_three_view.json","lineup.json","request.json","friday-review.json","initial-stage-a.json","friday-core-sensitivity.json","props-direct.json","receipt-candidate.json"}
def require(ok,msg):
    if not ok:raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def stamp(x):
    d=datetime.fromisoformat(x.replace("Z","+00:00"))
    require(d.tzinfo is not None,"Timezone required")
    return d
def verify(run,art,archive,retrieved):
    require(run["id"]==RUN and run["repository"]["full_name"]==REPO and run["head_sha"]==HEAD and run["head_branch"]=="feature/historical-conditional-rates","Run identity")
    require(run["run_attempt"]==1 and run["event"]=="push" and run["path"]==".github/workflows/ufc335-final-stage-a-publication.yml" and run["status"]=="completed" and run["conclusion"]=="success","Run status")
    require(art["id"]==ARTIFACT and art["name"]==f"ufc335-final-stage-a-{RUN}-1" and art["workflow_run"]["id"]==RUN and art["workflow_run"]["head_sha"]==HEAD and not art["expired"],"Artifact identity")
    require(art["digest"]=="sha256:"+sha(archive) and art["size_in_bytes"]==len(archive) and len(archive)<25_000_000,"Archive digest")
    with zipfile.ZipFile(BytesIO(archive)) as z:
        info=z.infolist();require(len(info)==len(NAMES) and {i.filename for i in info}==NAMES and sum(i.file_size for i in info)<50_000_000,"Archive members")
        files={i.filename:z.read(i) for i in info}
    for k,h in {"stage_a_final_selection.json":FINAL,"stage_a_model_raw_three_view.json":RAW,"receipt-candidate.json":RECEIPT,"initial-stage-a.json":INITIAL,"friday-core-sensitivity.json":CORE}.items():require(sha(files[k])==h,"Pinned digest "+k)
    d={k:json.loads(v) for k,v in files.items()}
    s=d["stage_a_final_selection.json"];r=d["stage_a_model_raw_three_view.json"];l=d["lineup.json"];q=d["request.json"];f=d["friday-review.json"];c=d["receipt-candidate.json"];i=d["initial-stage-a.json"];core=d["friday-core-sensitivity.json"];props=d["props-direct.json"]
    require(c["schema"]=="WSHLX_UFC335_FINAL_RECEIPT_CANDIDATE_V1" and c["runner_commit"]==s["runner_commit"]==RUNNER,"Runner")
    require(c["file_sha256"]=={k:sha(v) for k,v in files.items() if k!="receipt-candidate.json"},"File hashes")
    require(s["schema"]=="WSHLX_UFC335_FINAL_STAGE_A_V1" and s["run_kind"]=="OFFICIAL_STAGE_A" and s["stage_a_frozen"] is True and not s["odds_used"] and not s["bet_authorized"] and not s["external_publication_verified"],"Lock state")
    require(s["raw_model_sha256"]==RAW and s["initial_snapshot_sha256"]==INITIAL and s["lineup_sha256"]==q["lineup_sha256"]==sha(files["lineup.json"]) and s["request_sha256"]==sha(files["request.json"]) and s["friday_review_sha256"]==q["friday_review_sha256"]==sha(files["friday-review.json"]),"Lock lineage")
    require(q["raw_source_sha256"]==RAW and q["core_sensitivity_sha256"]==CORE and q["initial_snapshot_sha256"]==INITIAL and not q["bet_authorized"],"Policy lineage")
    require(s["event_date"]==l["event_date"]==f["event_date"]=="2026-12-12" and s["history_through"]=="2026-12-05","Event")
    first=stamp(s["first_fight_utc"]);frozen=stamp(s["frozen_at_utc"]);published=stamp(art["created_at"]);completed=stamp(run["updated_at"])
    require(first==stamp(c["first_fight_utc"])==stamp(l["first_fight_utc"])==stamp(f["first_fight_utc"]),"Schedule")
    require(stamp(f["observed_at_utc"])<=stamp(r["generated_at_utc"])<=frozen and stamp(run["run_started_at"])<=frozen<=published<=completed<first and completed<=retrieved and first-frozen<=timedelta(hours=72),"Pre-event timing")
    require(not r["odds_used"] and not r["bet_authorized"] and not core["odds_used"] and not core["bet_authorized"] and not i["stage_a_frozen"] and i["initial_snapshot_locked"],"Preserved scope")
    require(len(s["fights"])==len(r["fights"])==len(core["fights"])==len(i["fights"])==len(l["fights"])==len(f["fights"])==len(props)==13,"Coverage")
    counts={"PASS":0,"LEAN":0}
    ids=set()
    for n,(sf,rf,cf,old,lf,w,p) in enumerate(zip(s["fights"],r["fights"],core["fights"],i["fights"],l["fights"],f["fights"],props,strict=True),1):
        ri=[z["regional_id"] for z in sf["identities"]]
        require(ri==[lf[k]["regional_id"] for k in ("a","b")]==w["regional_ids"] and sf["identities"]==rf["identities"]==cf["identities"]==old["identities"],"Identity")
        require(len(set(ri))==2 and not ids.intersection(ri),"Repeated fighter");ids.update(ri)
        require(sf["fight_no"]==rf["fight_no"]==cf["fight_no"]==p["fight_no"]==n,"Row order")
        require(sf["scheduled_rounds"]==lf["scheduled_rounds"]==w["scheduled_rounds"]==rf["scheduled_rounds"]==cf["scheduled_rounds"],"Rounds")
        require(sf["weight_class"]==lf["weight_class"]==w["updated_weight_class"]==rf["weight_class"]==cf["weight_class"],"Division")
        require(sf["official_reference_pick"]==old["official_reference_pick"] and sf["stage_a_posture"]==old["stage_a_posture"] and not sf["bet_authorized"],"Preserved posture")
        counts[sf["stage_a_posture"]]+=1
    require(len(ids)==26 and counts==s["posture_counts"]=={"PASS":7,"LEAN":6} and f["fights"][7]["contracted_catchweight_lb"]==222,"Final coverage")
    return dict(schema="WSHLX_UFC335_FINAL_VERIFIED_RECEIPT_V1",source_run_id=RUN,artifact_id=ARTIFACT,archive_sha256=sha(archive),stage_a_sha256=FINAL,raw_sha256=RAW,runner_commit=RUNNER,publication_commit=HEAD,frozen_at_utc=frozen.isoformat(),published_at_utc=published.isoformat(),completed_at_utc=completed.isoformat(),first_fight_utc=first.isoformat(),retrieved_at_utc=retrieved.isoformat(),evidence_url=f"https://github.com/{REPO}/actions/runs/{RUN}",externally_verified_by_caller=True,external_publication_verified=True,stage_a_frozen=True,posture_counts=counts,fights=13,odds_used=False,bet_authorized=False)
def main():
    p=argparse.ArgumentParser()
    for k in ("run","artifact","archive","output"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    result=verify(json.loads(a.run.read_bytes()),json.loads(a.artifact.read_bytes()),a.archive.read_bytes(),datetime.now(timezone.utc))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x") as f:json.dump(result,f,indent=2)
    print("UFC335_FINAL_RECEIPT",json.dumps(result))
if __name__=="__main__":main()
