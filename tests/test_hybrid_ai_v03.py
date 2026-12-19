import json
import pytest
from wshlx_ufc.hybrid_ai_v01 import OUTCOMES,derive
from wshlx_ufc.hybrid_ai_v03 import (
    conditional_prompt, direct_conditional_joint, direct_method_blend,
    score_both_winners, symmetric_methods,
)

def methods(a,b,c):
    return dict(KO=a,SUB=b,DEC=c)

def test_prompt_designated_winner_anonymity():
    p=conditional_prompt({"name":"SECRET","prior_bouts":3,"odds":-200},{},3,"B")
    assert "Assume Fighter B wins" in p
    assert "SECRET" not in p
    data=json.loads(p.split("\n")[-1])
    assert data["A"]["prior_bouts"]==3 and data["B"]["prior_bouts"] is None
    assert "odds" not in data["A"]

def test_call_orientations():
    a,b={"prior_bouts":1},{"prior_bouts":2}
    calls=[]
    def score(a,b,r,w):
        calls.append((a["prior_bouts"],b["prior_bouts"],w))
        return methods(.2,.5,.3),.6
    raw=score_both_winners(score,a,b,3)
    assert calls==[(1,2,"A"),(2,1,"B"),(1,2,"B"),(2,1,"A")]
    assert raw["A"]["symmetric"]==methods(.2,.5,.3)
    assert raw["A"]["orientation_tv"]==0

def test_preserve_winner_marginal_and_use_sub_score():
    p=dict(zip(OUTCOMES,[.3,.1,.2,.2,.1,.1]))
    r=direct_method_blend(p,methods(.1,.8,.1),methods(.3,.4,.3))
    assert derive(r)["winner_p_a"]==pytest.approx(.6)
    assert r["A_SUB"]>p["A_SUB"]
    assert sum(r.values())==pytest.approx(1)

def test_direct_joint_equal_side_mass_is_not_winner_forecast():
    q=direct_conditional_joint(methods(.1,.8,.1),methods(.2,.1,.7))
    assert sum(q[k] for k in OUTCOMES[:3])==pytest.approx(.5)
    assert q["A_SUB"]==pytest.approx(.4)

def test_invalid_method_scores():
    with pytest.raises(ValueError):symmetric_methods(methods(1,1,1),methods(.2,.5,.3))
    with pytest.raises(ValueError):conditional_prompt({}, {}, 4,"A")

def test_swap_invariance():
    p=dict(zip(OUTCOMES,[.3,.1,.2,.2,.1,.1]))
    a,b=methods(.2,.3,.5),methods(.4,.5,.1)
    swap=lambda q:{k:q[("B" if k[0]=="A" else "A")+k[1:]] for k in OUTCOMES}
    assert direct_method_blend(swap(p),b,a)==pytest.approx(swap(direct_method_blend(p,a,b)))
