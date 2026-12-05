import copy
from pathlib import Path
import pytest

@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"tools"))
    import run_hybrid_ai_v02_benchmark as mod
    return mod

def test_tied_winner_uses_baseline_and_method_changes(runner):
    p=dict(zip(runner.OUTCOMES,[.3,.1,.1,.2,.2,.1]))
    ai=dict(zip(runner.OUTCOMES,[.01,.48,.01,.1,.2,.2]))
    row=dict(baseline=p,ai=ai,hybrid=runner.blend(p,ai),method_only=runner.method_only_blend(p,ai),label="A_KO")
    assert runner.selections(row,"method_only")[0]==runner.selections(row,"baseline")[0]
    assert runner.metrics([row],"method_only")["paired"]["winner"]["changed"]==0

def test_shards_cover_short_final_batch_and_reject_duplicates(runner):
    p=dict.fromkeys(runner.OUTCOMES,1/6)
    rows=[dict(id=str(i),A={},B={},rounds=3,baseline=p) for i in range(7)]
    parts=[]
    for i in range(2):
        pred=runner.infer_rows(rows[i*6:(i+1)*6],lambda *args:(p,.8))
        for r in pred:r["method_only"]=runner.method_only_blend(r["baseline"],r["ai"])
        parts.append(dict(**runner.provenance("development"),schema="WSHLX_HYBRID_V02_SHARD_V1",index=i,rows=pred))
    assert [r["id"] for r in runner.combine("development",rows,parts[::-1])["rows"]]==[r["id"] for r in rows]
    bad=copy.deepcopy(parts);bad[1]["index"]=0
    with pytest.raises(ValueError):runner.combine("development",rows,bad)
    bad=copy.deepcopy(parts);bad[1]["rows"][0]["method_only"]["A_KO"]+=.01
    with pytest.raises(ValueError):runner.combine("development",rows,bad)
