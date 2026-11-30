"""Pure legacy assembly parity against the immutable Qatar card."""
from copy import deepcopy
import json
from pathlib import Path
import pytest
from wshlx_ufc.stage_a_assembly import assemble_row

ROOT=Path(__file__).resolve().parents[1]/"data/locks/ufcqatar_2026-11-21"

def test_archived_assembly():
    raw=(ROOT/"stage_a_model_raw_three_view.json").read_bytes()
    frozen=(ROOT/"stage_a_final_selection.json").read_bytes()
    orig=json.loads(raw)["fights"]
    final=json.loads(frozen)["fights"]
    assert len(orig)==len(final)==12
    for r,f in zip(orig,final,strict=True):
        before=deepcopy(r)
        x=assemble_row(r,provisional=r["fight_no"]==12,
            research_reason=f["research_reason"],
            manual_downgrade_reason="Qatar documented finishing variance" if r["fight_no"] in (5,11) else None)
        for k in ("fight_no","a","b","weight_class","scheduled_rounds","official_reference_pick","official_reference_probability","official_reference_probability_a","confidence_10_model_raw","confidence_tier_after_research","stage_a_posture","winner_views","shadow_disagreement","primary_timing_forecast","method_timing_coherence","evidence_density","sparse_ufc_evidence"):
            assert x[k]==f[k],k
        assert x["double_chance_current"]==pytest.approx(f["double_chance_current"])
        for k,v in f["method"].items():
            if isinstance(v,dict) and all(isinstance(z,(float,int)) and not isinstance(z,bool) for z in v.values()):
                assert x["method"][k]==pytest.approx(v),k
            else:assert x["method"][k]==v,k
        assert x["timing_current"]["direct"]==f["timing_current"]["direct"]
        assert x["timing_current"]["sim_10000"]==f["timing_current"]["sim_10000"]
        assert x["timing_current"]["exact_finish_round_from_sim_10000"]==pytest.approx(f["timing_current"]["exact_finish_round_from_sim_10000"])
        assert x["timing_oof_unified_shadow"]==f["timing_oof_unified_shadow"]
        assert x["bet_authorized"] is False and x["method"]["official_method_if_any"] is None
        assert r==before
    assert (ROOT/"stage_a_model_raw_three_view.json").read_bytes()==raw
    assert (ROOT/"stage_a_final_selection.json").read_bytes()==frozen

def test_inconsistent_comparator_rejected():
    r=json.loads((ROOT/"stage_a_model_raw_three_view.json").read_bytes())["fights"][0]
    v=r["historical_shadow"]
    v["winner_pick"]=r["b"] if v["winner_pick"]==r["a"] else r["a"]
    with pytest.raises(ValueError,match="Comparator"):
        assemble_row(r,provisional=False,research_reason="synthetic test")

def test_requires_research_reason():
    with pytest.raises(ValueError,match="evidence"):
        assemble_row({},provisional=False,research_reason="")

def test_research_schema_not_accepted_as_legacy():
    with pytest.raises(KeyError):
        assemble_row({"models":{},"challengers":{}},provisional=False,research_reason="synthetic test")
