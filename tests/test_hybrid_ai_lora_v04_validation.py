import copy
from pathlib import Path
import pytest

@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"tools"))
    import validate_hybrid_ai_lora_v04 as mod
    return mod

def test_paired_metrics(runner):
    def result(q):
        return dict(forward=q,reverse=q,q=q,mass=[.8,.8],tv=0.0)
    rows=[]
    for method in runner.METHODS:
        base=dict(KO=.8,SUB=.1,DEC=.1)
        adapted={k:.8 if k==method else .1 for k in runner.METHODS}
        rows.append(dict(method=method,base=result(base),adapted=result(adapted)))
    b=runner.metrics(rows,"base")
    a=runner.metrics(rows,"adapted")
    assert b["correct"]==1 and a["correct"]==3
    assert a["corrected"]==2 and a["regressed"]==0
    assert b["by_method"]["SUB"]["precision"] is None
    assert a["by_method"]["SUB"]["recall"]==1
    assert a["log_loss"]<b["log_loss"]

def test_shard_merge_provenance(runner,monkeypatch):
    monkeypatch.setattr(runner,"N",8)
    rows=[dict(id=str(i),prompts=["p1","p2"]) for i in range(8)]
    score=lambda p,a:(dict(KO=.2,SUB=.5,DEC=.3),.8)
    parts=[]
    for i in range(2):
        parts.append(dict(**runner.provenance(),schema="WSHLX_LORA_V04_SCREEN_SHARD_V1",index=i,
            inputs_sha256="fixture",rows=runner.infer_rows(rows[i*4:(i+1)*4],score)))
    assert [x["id"] for x in runner.combine(rows,parts[::-1],"fixture")["rows"]]==[x["id"] for x in rows]
    bad=copy.deepcopy(parts);bad[0]["adapter_sha256"]="wrong"
    with pytest.raises(ValueError):runner.combine(rows,bad,"fixture")
    bad=copy.deepcopy(parts);bad[1]["index"]=0
    with pytest.raises(ValueError):runner.combine(rows,bad,"fixture")
    bad=copy.deepcopy(parts);bad[0]["rows"][0]["adapted"]["q"]["SUB"]=0
    with pytest.raises(ValueError):runner.combine(rows,bad,"fixture")
