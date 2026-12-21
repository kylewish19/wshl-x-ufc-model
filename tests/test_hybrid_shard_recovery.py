"""Recovery contract fixtures; no historical labels or model downloads."""
import copy
from pathlib import Path
import pytest

@pytest.fixture
def recovery(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"tools"))
    import recover_hybrid_ai_v01_sharded as mod
    return mod

def fixture(mod):
    q=dict.fromkeys(mod.OUTCOMES,1/6)
    rows=[dict(id=f"fixture-{i}",A={},B={},rounds=3,baseline=q) for i in range(24)]
    parts=[]
    for i in range(4):
        scores=mod.infer_rows(rows[i*6:(i+1)*6],lambda *args:(dict(q),.8))
        parts.append(dict(**mod.common(),schema="WSHLX_HYBRID_DIAGNOSTIC_SHARD_V1",
                          shard=i,rows=scores,runtime_seconds=1.0))
    return rows,parts

def test_merge_is_complete_and_ordered(recovery):
    rows,parts=fixture(recovery)
    result=recovery.combine(rows,parts[::-1])
    assert [r["id"] for r in result["rows"]]==[r["id"] for r in rows]
    assert result["schema"]=="WSHLX_HYBRID_DIAGNOSTIC_PREDICTIONS_V1"
    assert result["bet_authorized"] is False
    assert result["runtime_seconds"]==4

@pytest.mark.parametrize("failure",["duplicate","missing","wrong_id","wrong_hash","changed_baseline","bad_mass"])
def test_rejects_invalid_shards(recovery,failure):
    rows,parts=fixture(recovery)
    parts=copy.deepcopy(parts)
    if failure=="duplicate":parts[1]["shard"]=0
    if failure=="missing":parts.pop()
    if failure=="wrong_id":parts[0]["rows"][0]["id"]="wrong"
    if failure=="wrong_hash":parts[0]["inputs_sha256"]="wrong"
    if failure=="changed_baseline":parts[0]["rows"][0]["baseline"]=dict(zip(recovery.OUTCOMES,[1,0,0,0,0,0]))
    if failure=="bad_mass":parts[0]["rows"][0]["label_mass"]=[2,0]
    with pytest.raises(ValueError):
        recovery.combine(rows,parts)
