"""Synthetic GitHub publication receipt contract; not authentic evidence."""
from io import BytesIO
import json,zipfile
import pytest
from wshlx_ufc.stage_a_publication_receipt import verify_archive,sha,REPO,RUNNER,WORKFLOW
FIRST="2026-12-05T15:00:00+00:00"
FROZEN="2026-12-04T15:00:00+00:00"
PUBLISHED="2026-12-04T15:01:00+00:00"
RETRIEVED="2026-12-04T15:05:00+00:00"

def fixture():
    def enc(d):return json.dumps(d).encode()
    lineup=enc(dict(event="SYNTHETIC",event_date="2026-12-05",first_fight_utc=FIRST))
    request=enc(dict(lineup_sha256=sha(lineup)))
    common=dict(event="SYNTHETIC",event_date="2026-12-05",first_fight_utc=FIRST,
       runner_commit=RUNNER,lineup_sha256=sha(lineup),request_sha256=sha(request),odds_used=False,bet_authorized=False)
    raw=enc(dict(common,run_kind="OFFICIAL_STAGE_A_RAW",stage_a_frozen=False))
    stage=enc(dict(common,run_kind="OFFICIAL_STAGE_A",stage_a_frozen=True,frozen_at_utc=FROZEN,raw_model_sha256=sha(raw)))
    files={"stage_a_final_selection.json":stage,"stage_a_model_raw_three_view.json":raw,"lineup.json":lineup,"request.json":request}
    files["receipt-candidate.json"]=enc(dict(schema="WSHLX_STAGE_A_RECEIPT_CANDIDATE_V1",runner_commit=RUNNER,first_fight_utc=FIRST,file_sha256={k:sha(v) for k,v in files.items()}))
    archive=BytesIO()
    with zipfile.ZipFile(archive,"w") as z:
        for k,v in files.items():z.writestr(k,v)
    b=archive.getvalue()
    run=dict(repository={"full_name":REPO},head_branch="feature/historical-conditional-rates",head_sha="a"*40,path=WORKFLOW,event="push",status="completed",conclusion="success",id=123,run_attempt=1,run_started_at="2026-12-04T14:59:00+00:00",updated_at="2026-12-04T15:02:00+00:00")
    artifact=dict(id=456,name="riyadh-legacy-stage-a-123-1",expired=False,digest="sha256:"+sha(b),size_in_bytes=len(b),created_at=PUBLISHED,workflow_run={"id":123,"head_sha":"a"*40})
    return b,artifact,run,stage

def test_valid_fixture():
    b,a,r,s=fixture()
    d=verify_archive(b,a,r,retrieved_at=RETRIEVED,synthetic=True)
    assert d["stage_a_sha256"]==sha(s)
    assert d["published_at_utc"]==PUBLISHED
    assert d["run_kind"]=="SYNTHETIC_FIXTURE" and not d["bet_authorized"]

@pytest.mark.parametrize("field,value",[("expired",True),("digest","sha256:"+"0"*64),("name","other"),("size_in_bytes",1),("created_at",FIRST),("workflow_run",{"id":124,"head_sha":"a"*40})])
def test_artifact_rejections(field,value):
    b,a,r,_=fixture();a[field]=value
    with pytest.raises(ValueError):verify_archive(b,a,r,retrieved_at=RETRIEVED,synthetic=True)

@pytest.mark.parametrize("field,value",[("conclusion","failure"),("status","in_progress"),("path","other.yml"),("head_branch","main"),("head_sha","b"*40),("updated_at",FIRST),("run_started_at",PUBLISHED)])
def test_run_rejections(field,value):
    b,a,r,_=fixture();r[field]=value
    with pytest.raises(ValueError):verify_archive(b,a,r,retrieved_at=RETRIEVED,synthetic=True)

def test_tampered_bytes():
    b,a,r,_=fixture()
    with pytest.raises(ValueError):verify_archive(b+b" ",a,r,retrieved_at=RETRIEVED,synthetic=True)
def test_retrieval_before_completion():
    b,a,r,_=fixture()
    with pytest.raises(ValueError):verify_archive(b,a,r,retrieved_at=PUBLISHED,synthetic=True)

def test_live_rejects_synthetic_fixture():
    b,a,r,_=fixture()
    with pytest.raises(ValueError,match="Synthetic event rejected"):
        verify_archive(b,a,r,retrieved_at=RETRIEVED)

def test_repeated_publication_rejected():
    b,a,r,_=fixture()
    r["run_attempt"]=2;a["name"]="riyadh-legacy-stage-a-123-2"
    with pytest.raises(ValueError,match="Repeated publication"):
        verify_archive(b,a,r,retrieved_at=RETRIEVED,synthetic=True)
