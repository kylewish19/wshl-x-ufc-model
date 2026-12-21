"""Synthetic recovered-core lock/grade/cumulative contract, no actual results."""
import copy,hashlib,json
import pytest
from test_combined_research_grade import fixture as original
from wshlx_ufc.recovered_core_grade import grade,CORE,VARIANTS
from wshlx_ufc.recovered_core_cumulative import summarize

def fixture():
    b,a,e=original();d=json.loads(b)
    d.update(schema="WSHLX_RECOVERED_CORE_PROSPECTIVE_RESEARCH_V1",scope="THREE_VIEW_RESEARCH_SIDECAR_ONLY",production_migrated=False,official_stage_a_frozen=False,history_through="2026-11-21",registration_sha256="1"*64,lineup_sha256="2"*64,identity_db_sha256="3"*64,dataset_hashes={"fixture":"4"*64},model_hashes={"fixture":"5"*64})
    for r in d["fights"]:
        r.pop("challengers");r.pop("regional_status")
    b=json.dumps(d).encode();e["sha256"]=hashlib.sha256(b).hexdigest()
    return b,a,e

def test_nine_variants():
    b,a,e=fixture();g=grade(b,a,e,synthetic=True)
    assert g["unique_decisive_bouts"]==2
    assert set(g["models"])=={n+":"+v for n in CORE for v in VARIANTS}
    assert g["models"]["reference:raw"]["exact_hits"]==1
    assert len(g["non_gradeable"])==1
    assert g["timing_gtd"]["reference"]["n"]==2
    assert len(g["double_chance_accuracy"])==9
    s=summarize([g],synthetic=True)
    assert s["unique_decisive_bouts"]==2 and s["graded_events"]==1
    assert s["registration_sha256"]=="1"*64
    assert not s["prospective_promotion_authorized"]
    with pytest.raises(ValueError,match="run kind"):grade(b,a,e)
    with pytest.raises(ValueError,match="run kind"):summarize([g])
    with pytest.raises(ValueError,match="Duplicate"):summarize([g,g],synthetic=True)
    h=copy.deepcopy(g);h["registration_sha256"]="a"*64
    with pytest.raises(ValueError,match="registrations"):summarize([g,h],synthetic=True)
def test_proof_and_identity():
    b,a,e=fixture()
    with pytest.raises(ValueError,match="proof"):grade(b+b" ",a,e,synthetic=True)
    late={**e,"published_at_utc":"2026-12-05T15:00:00Z"}
    with pytest.raises(ValueError,match="publication"):grade(b,a,late,synthetic=True)
    a["fights"][0]["regional_ids"]=[1,99]
    with pytest.raises(ValueError,match="identity"):grade(b,a,e,synthetic=True)
def test_all_nondecisive():
    b,a,e=fixture()
    for r in a["fights"]:r["status"]="NC"
    g=grade(b,a,e,synthetic=True)
    assert g["unique_decisive_bouts"]==0 and not g["models"]
    assert summarize([g],synthetic=True)["unique_decisive_bouts"]==0
