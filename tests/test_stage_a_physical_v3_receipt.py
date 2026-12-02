"""Synthetic receipt test only; no publication or forecast."""
from io import BytesIO
import json,zipfile
import pytest
from test_stage_a_publication_receipt import fixture,RETRIEVED
from wshlx_ufc.stage_a_publication_receipt import verify_archive,sha,RUNNER_V3,PHYSICAL_APPROVAL,FEATURE_V3,PHYSICAL_VALUES,OFFICIAL_PHYSICAL,OFFICIAL_VALUES

def v3_fixture(change=None):
    b,a,r,_=fixture()
    with zipfile.ZipFile(BytesIO(b)) as z:files={n:json.loads(z.read(n)) for n in z.namelist()}
    lineup=files["lineup.json"]
    lineup["event"]="UFC Fight Night: Adesanya vs Magomedov"
    enc=lambda x:json.dumps(x).encode()
    req=files["request.json"]
    req.update(schema="WSHLX_LEGACY_STAGE_A_REQUEST_V3",feature_policy=FEATURE_V3,authorize_stage_a_freeze=True,physical_approval_git_blob_sha1=PHYSICAL_APPROVAL,lineup_sha256=sha(enc(lineup)))
    req["official_physical_git_blob_sha1"]=OFFICIAL_PHYSICAL
    official=[dict(regional_id=fid,field=f,old=None,new=v) for fid,vals in OFFICIAL_VALUES.items() for f,v in zip(("height","reach"),vals) if v is not None]
    ledger=[dict(regional_id=fid,field=f,approved=v,existing=None,effective=v,action="FILL_MISSING",provisional=True) for fid,vals in PHYSICAL_VALUES.items() for f,v in zip(("height","reach"),vals)]
    for row in ledger:
        for o in official:
            if (o["regional_id"],o["field"])==(row["regional_id"],row["field"]):row.update(existing=o["new"],effective=o["new"],action="PRESERVE_EXISTING")
    if change:change(ledger,req)
    for name in ("stage_a_final_selection.json","stage_a_model_raw_three_view.json"):
        files[name].update(event=lineup["event"],runner_commit=RUNNER_V3,lineup_sha256=sha(enc(lineup)),request_sha256=sha(enc(req)),feature_policy=FEATURE_V3,physical_approval_git_blob_sha1=PHYSICAL_APPROVAL,physical_input_ledger=ledger,physical_measurements_provisional=True,official_physical_git_blob_sha1=OFFICIAL_PHYSICAL,official_physical_input_ledger=official)
    files["stage_a_final_selection.json"]["raw_model_sha256"]=sha(enc(files["stage_a_model_raw_three_view.json"]))
    rec=files["receipt-candidate.json"];rec["runner_commit"]=RUNNER_V3
    rec["file_sha256"]={k:sha(enc(v)) for k,v in files.items() if k!="receipt-candidate.json"}
    out=BytesIO()
    with zipfile.ZipFile(out,"w") as z:
        for k,v in files.items():z.writestr(k,enc(v))
    b=out.getvalue();a.update(digest="sha256:"+sha(b),size_in_bytes=len(b))
    return b,a,r

def test_valid_v3_contract():
    b,a,r=v3_fixture()
    assert verify_archive(b,a,r,retrieved_at=RETRIEVED,synthetic=True)["runner_commit"]==RUNNER_V3

@pytest.mark.parametrize("change",[
    lambda l,r:l[0].update(approved=71.,effective=71.),
    lambda l,r:l[0].update(existing=71.),
    lambda l,r:l[0].update(effective=69.),
    lambda l,r:l[1].update(field=l[0]["field"]),
    lambda l,r:r.update(physical_approval_git_blob_sha1="0"*40),
    lambda l,r:r.update(official_physical_git_blob_sha1="0"*40),
    lambda l,r:next(x for x in l if x["existing"] is not None).update(existing=None,action="FILL_MISSING"),
])
def test_invalid_v3_contract(change):
    b,a,r=v3_fixture(change)
    with pytest.raises(ValueError):verify_archive(b,a,r,retrieved_at=RETRIEVED,synthetic=True)
