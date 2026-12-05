"""Synthetic policy boundaries and archived Qatar reproduction; no live picks."""
import hashlib
import json
from pathlib import Path

import pytest

from wshlx_ufc.stage_a_posture import stage_a_posture

ROOT=Path(__file__).resolve().parents[1]
QATAR=ROOT/"data/locks/ufcqatar_2026-11-21"

def inputs(**kw):
    return dict(a="Fixture A", b="Fixture B", reference_p_a=.70,
                reference_pick="Fixture A", historical_pick="Fixture A",
                unified_pick="Fixture A", a_prior_ufc_bouts=5,
                b_prior_ufc_bouts=5, a_days_since_last=60,
                b_days_since_last=60, sparse_ufc_evidence=False,
                provisional=False) | kw

@pytest.mark.parametrize("changes,expected", [
    ({},("B","SIDE")),
    ({"reference_p_a":.66},("B","SIDE")),
    ({"reference_p_a":.659999},("C","LEAN")),
    ({"reference_p_a":.56},("C","LEAN")),
    ({"reference_p_a":.559999},("PASS","PASS")),
    ({"a_prior_ufc_bouts":4},("C","LEAN")),
    ({"a_prior_ufc_bouts":2},("C","LEAN")),
    ({"a_prior_ufc_bouts":1},("PASS","PASS")),
    ({"a_prior_ufc_bouts":0},("PASS","PASS")),
    ({"a_days_since_last":730},("B","SIDE")),
    ({"a_days_since_last":731},("PASS","PASS")),
    ({"sparse_ufc_evidence":True},("C","LEAN")),
    ({"provisional":True},("PASS","PASS")),
    ({"historical_pick":"Fixture B"},("PASS","PASS")),
    ({"historical_pick":"Fixture B","unified_pick":"Fixture B"},("PASS","PASS")),
    ({"manual_downgrade_reason":"documented uncertainty"},("C","LEAN")),
    ({"manual_downgrade_reason":"documented uncertainty","provisional":True},("PASS","PASS")),
    ({"reference_p_a":.2,"reference_pick":"Fixture B","historical_pick":"Fixture B","unified_pick":"Fixture B"},("B","SIDE")),
])
def test_policy(changes,expected):
    d=inputs(**changes)
    p=stage_a_posture(**d)
    assert (p.tier,p.status)==expected
    assert p.reference_pick==d["reference_pick"]
    assert p.reference_probability==max(d["reference_p_a"],1-d["reference_p_a"])
    assert p.bet_authorized is False

@pytest.mark.parametrize("changes",[
    {"reference_p_a":float("nan")}, {"reference_p_a":1.01},
    {"reference_pick":"Fixture B"}, {"historical_pick":"Other"},
    {"a_prior_ufc_bouts":None}, {"a_prior_ufc_bouts":-1},
    {"a_prior_ufc_bouts":True}, {"a_days_since_last":-1},
    {"a_days_since_last":float("inf")}, {"provisional":1},
    {"manual_downgrade_reason":""},
])
def test_invalid(changes):
    with pytest.raises(ValueError):
        stage_a_posture(**inputs(**changes))

def test_missing_layoff_flagged_not_invented():
    p=stage_a_posture(**inputs(a_days_since_last=None))
    assert p.missing_layoff_evidence
    assert "layoff_evidence_missing" in p.reasons
    assert p.status=="SIDE"  # matches prior policy; not proof of recent activity

def test_debutant_outlier_quarantine():
    p=stage_a_posture(**inputs(reference_p_a=.964,a_prior_ufc_bouts=0,
        b_prior_ufc_bouts=0,a_days_since_last=None,b_days_since_last=None,provisional=True))
    assert p.status=="PASS" and p.model_extrapolation_quarantine

def blob(raw):
    return hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()

def test_qatar_frozen_card_reproduction():
    raw=(QATAR/"stage_a_model_raw_three_view.json").read_bytes()
    final=(QATAR/"stage_a_final_selection.json").read_bytes()
    assert blob(raw)=="f38095e62e9212b080d88c9e027ac862c3d5077a"
    assert blob(final)=="3983afe2d2786ace986164cb16581526d999a07c"
    original=json.loads(raw)["fights"]
    archived=json.loads(final)["fights"]
    assert len(original)==len(archived)==12
    for r,f in zip(original,archived,strict=True):
        assert (r["fight_no"],r["a"],r["b"])==(f["fight_no"],f["a"],f["b"])
        e=r["evidence_density"]
        p=stage_a_posture(a=r["a"],b=r["b"],reference_p_a=r["winner_reference_p_a"],
            reference_pick=r["winner_reference_pick"],historical_pick=r["historical_shadow"]["winner_pick"],
            unified_pick=r["oof_unified_shadow"]["winner_pick"],
            a_prior_ufc_bouts=e["a_prior_ufc_bouts"],b_prior_ufc_bouts=e["b_prior_ufc_bouts"],
            a_days_since_last=e["a_days_since_last"],b_days_since_last=e["b_days_since_last"],
            sparse_ufc_evidence=r["sparse_ufc_evidence"],provisional=r["fight_no"]==12,
            manual_downgrade_reason="Qatar documented finishing variance" if r["fight_no"] in (5,11) else None)
        assert (p.tier,p.status)==(f["confidence_tier_after_research"],f["stage_a_posture"])
        assert p.reference_pick==f["official_reference_pick"]
        assert p.reference_probability==f["official_reference_probability"]
        assert p.model_extrapolation_quarantine==bool(f.get("model_extrapolation_quarantine",False))
    assert (QATAR/"stage_a_model_raw_three_view.json").read_bytes()==raw
    assert (QATAR/"stage_a_final_selection.json").read_bytes()==final
