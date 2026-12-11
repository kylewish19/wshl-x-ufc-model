import copy
from pathlib import Path
import pytest

@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"tools"))
    import run_hybrid_ai_v03_benchmark as mod
    return mod

def test_direct_merge_and_grade_fixture(runner):
    p=dict(zip(runner.OUTCOMES,[.3,.1,.2,.2,.1,.1]))
    rows=[dict(id=str(i),A={},B={},rounds=3,baseline=p) for i in range(4)]
    parts=[]
    for i in range(2):
        scores=runner.prev.infer_rows(rows[i*3:(i+1)*3],lambda *args:(p,.8))
        for r in scores:
            r["method_only"]=runner.prev.method_only_blend(p,r["ai"])
            r["direct_raw"]=runner.score_both_winners(lambda *args:(dict(KO=.1,SUB=.8,DEC=.1),.8),{},{},3)
            r["direct"]=runner.direct_method_blend(p,r["direct_raw"]["A"]["symmetric"],r["direct_raw"]["B"]["symmetric"])
        parts.append(dict(**runner.provenance(),schema="WSHLX_HYBRID_V02_SHARD_V1",index=i,rows=scores))
    merged=runner.combine(rows,parts[::-1])
    assert [r["id"] for r in merged["rows"]]==[r["id"] for r in rows]
    graded=runner.metrics([dict(r,label="A_SUB") for r in merged["rows"]],"direct")
    assert graded["paired"]["winner"]["changed"]==0
    corrupt=copy.deepcopy(parts);corrupt[0]["rows"][0]["direct_raw"]["A"]["symmetric"]["SUB"]=0
    with pytest.raises(ValueError):runner.combine(rows,corrupt)
