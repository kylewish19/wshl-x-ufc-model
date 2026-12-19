import pytest
from wshlx_ufc.double_chance_tracking import choose,score,one_unit,by_type
from wshlx_ufc.joint_coherence_shadow import JOINT_KEYS
from test_combined_research_grade import fixture
from wshlx_ufc.combined_research_grade import grade
from wshlx_ufc.combined_research_cumulative import summarize

def test_selected_winner_only_and_tie():
    j={"A_KO":.1,"A_SUB":.1,"A_DEC":.1,"B_KO":.4,"B_SUB":.2,"B_DEC":.1}
    s=choose(.6,j)
    assert s["selected_side"]=="A" and s["pair"]=="KO_OR_DEC"
    assert score(s,"B","KO")["hit"]==0
    assert score(s,"A","KO_TKO")["hit"]==1
    assert score(s,"A","SUB")["hit"]==0
    assert choose(.4,j)["pair"]=="KO_OR_SUB"
def test_units_and_missing_quotes():
    assert one_unit(1,150)==1.5
    assert one_unit(1,-200)==.5
    assert one_unit(0,500)==-1
    with pytest.raises(ValueError):one_unit(1,0)
    r={"pair":"SUB_OR_DEC","hit":1,"winner_correct":1}
    x=by_type([r,{**r,"price_status":"SETTLED_HYPOTHETICAL","american_odds":150}])["overall"]
    assert x["W"]==2 and x["priced_fights"]==1 and x["net_units"]==1.5
    assert by_type([r])["overall"]["net_units"] is None
def test_future_grades_and_cumulative():
    b,a,e=fixture();g=grade(b,a,e,synthetic=True)
    assert g["double_chance_accuracy"]["reference:raw"]["overall"]["fights"]==2
    assert g["double_chance_accuracy"]["reference:raw"]["overall"]["net_units"] is None
    assert summarize([g],synthetic=True)["double_chance_accuracy"]==g["double_chance_accuracy"]
