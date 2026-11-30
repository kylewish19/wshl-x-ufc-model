import numpy as np
import pytest
from wshlx_ufc.competing_risk_timing import mirror,design,probability_mass,score

@pytest.mark.parametrize("s",[900,1500])
def test_probability_mass(s):
    h=np.tile([.8,.1,.05,.03,.02],(s//150,1))
    sv,r,d=probability_mass(h,.6)
    assert np.allclose(sv,.8**np.arange(1,s//150+1))
    assert np.isclose(r.sum()+d.sum(),1)
    assert np.isclose(d.sum(),sv[-1])
    assert np.allclose(r[0],[.18,.09,.054,.036])
    sv2,r2,d2=probability_mass(h[:,[0,3,4,1,2]],.4)
    assert np.allclose(sv,sv2)
    assert np.allclose(r,r2[:,[2,3,0,1]])
    assert np.allclose(d,d2[::-1])

def test_mirror_and_round_specific_features():
    x=np.arange(158,dtype=float)
    assert np.array_equal(mirror(mirror(x)),x)
    assert design(x,900).shape==(6,179)
    d=design(x,1500,True)
    assert d.shape==(10,193)
    assert np.array_equal(d[0,179:184],x[108:113])
    assert np.array_equal(d[2,179:184],x[113:118])

def test_joint_outcome_score_and_invalid_mass():
    h=np.tile([1.,0,0,0,0],(6,1));h[3]=[0,0,0,0,1]
    sv,r,d=probability_mass(h,.4)
    g=score(dict(a_win=0,method="SUB",elapsed=600),sv,r,d)
    assert g["joint_hit"]==g["round_hit"]==g["winner_method_hit"]==1
    assert g["predicted_round"]=="2"
    with pytest.raises(ValueError):probability_mass(h*.9,.4)
