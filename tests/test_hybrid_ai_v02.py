import math
import pytest
from wshlx_ufc.hybrid_ai_v01 import OUTCOMES, derive
from wshlx_ufc.hybrid_ai_v02 import method_only_blend

def q(v):
    return dict(zip(OUTCOMES,v))

def swap(p):
    return {k:p[("B" if k[0]=="A" else "A")+k[1:]] for k in OUTCOMES}

def test_winner_marginal_is_preserved_even_with_conflicting_ai():
    p=q([.25,.10,.25,.15,.10,.15])
    ai=q([.01,.02,.02,.01,.93,.01])
    r=method_only_blend(p,ai)
    assert derive(r)["winner"]==derive(p)["winner"]=="A"
    assert derive(r)["winner_p_a"]==pytest.approx(.6,abs=1e-12)
    assert r["B_SUB"]>p["B_SUB"]
    assert sum(r.values())==pytest.approx(1)

def test_formula():
    p=q([.3,.1,.2,.2,.1,.1])
    ai=q([.05,.15,.1,.3,.2,.2])
    r=method_only_blend(p,ai)
    for k in OUTCOMES:
        side=k[0]
        pm=sum(p[j] for j in OUTCOMES if j[0]==side)
        qm=sum(ai[j] for j in OUTCOMES if j[0]==side)
        assert r[k]==pytest.approx(.85*p[k]+.15*pm*ai[k]/qm)

def test_zero_ai_side_fallback():
    p=q([.3,.1,.2,.2,.1,.1])
    r=method_only_blend(p,q([0,0,0,0,1,0]))
    assert all(r[k]==p[k] for k in OUTCOMES[:3])
    assert derive(r)["winner_p_a"]==pytest.approx(.6)

def test_zero_baseline_side():
    r=method_only_blend(q([0,0,0,.3,.3,.4]),q([.3,.3,.4,0,0,0]))
    assert r==q([0,0,0,.3,.3,.4])

def test_swap_equivariance():
    p=q([.15,.1,.2,.2,.1,.25]); ai=q([.1,.2,.2,.3,.1,.1])
    assert method_only_blend(swap(p),swap(ai))==pytest.approx(swap(method_only_blend(p,ai)))

def test_identity():
    p=q([.15,.1,.2,.2,.1,.25])
    assert method_only_blend(p,p)==pytest.approx(p)

def test_invalid_inputs():
    with pytest.raises(ValueError):
        method_only_blend(q([.15,.1,.2,.2,.1,.25]),q([1,1,1,1,1,1]))
