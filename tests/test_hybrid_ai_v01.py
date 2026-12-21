import json
import math
import pytest
from wshlx_ufc.hybrid_ai_v01 import (OUTCOMES, anonymous_profile, prompt, validate,
    symmetric_scores, blend, derive)

def test_anonymization_and_missing():
    p = anonymous_profile({"name":"Fighter Name","odds":-200,"result":"KO",
                           "prior_bouts":3,"reach_inches":float("nan")})
    assert p["prior_bouts"] == 3 and p["reach_inches"] is None
    assert "name" not in p and "odds" not in p and "result" not in p
    assert "Fighter Name" not in prompt({"name":"Fighter Name"},{},3)
    with pytest.raises(ValueError):
        anonymous_profile({"win_rate":"not numeric"})
    with pytest.raises(ValueError):
        prompt({},{},4)

def test_symmetric_and_blend():
    f = dict(zip(OUTCOMES,[.3,.1,.2,.1,.1,.2]))
    r = dict(zip(OUTCOMES,[.05,.05,.1,.5,.2,.1]))
    q = symmetric_scores(f,r)
    assert q["A_KO"] == pytest.approx(.4)
    assert q["B_KO"] == pytest.approx(.075)
    swapped = symmetric_scores(r,f)
    for k in OUTCOMES:
        assert swapped[k] == q[("A" if k[0]=="B" else "B")+k[1:]]
    p = blend(f,q)
    assert p["A_KO"] == pytest.approx(.315)
    assert derive(p)["winner"] == "A"
    assert math.isclose(sum(p.values()),1)

@pytest.mark.parametrize("bad", [{}, {k:float("nan") for k in OUTCOMES},
                               dict.fromkeys(OUTCOMES,1),
                               dict(zip(OUTCOMES,[-.1,.1,.2,.3,.3,.2]))])
def test_bad_distribution(bad):
    with pytest.raises(ValueError):
        validate(bad)
