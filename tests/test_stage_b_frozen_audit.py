"""Fictional quotes only; not predictions, actual prices or prospective grades."""
import json
from copy import deepcopy
import pytest
from wshlx_ufc.stage_b_frozen_audit import audit,digest,market_probabilities

START="2026-12-05T15:00:00+00:00"
NOW="2026-12-05T14:00:00+00:00"
FREEZE="2026-12-04T14:00:00+00:00"
def fixture():
    j=dict(A_KO=.25,A_SUB=.1,A_DEC=.3,B_KO=.1,B_SUB=.05,B_DEC=.2)
    u=dict(A_KO=.2,A_SUB=.15,A_DEC=.2,B_KO=.15,B_SUB=.1,B_DEC=.2)
    raw=dict(event="SYNTHETIC",event_date="2026-12-05",odds_used=False,fights=[dict(
        fight_no=1,a="Fixture A",b="Fixture B",scheduled_seconds=900,winner_reference_p_a=.65,joint_calibrated=j,
        timing_v033_sim_10000={"GTD_YES":.5,"OVER_1.5":.7,"ROUND_3_STARTS_YES":.6},
        oof_unified_shadow=dict(winner_p_a=.55,joint_method=u,timing_sim_10000={"GTD_YES":.4,"OVER_1.5":.6,"ROUND_3_STARTS_YES":.5}))])
    rb=json.dumps(raw).encode()
    stage=dict(event=raw["event"],event_date=raw["event_date"],stage_a_frozen=True,odds_used=False,
        raw_model_sha256=digest(rb),frozen_at_utc=FREEZE,fights=[dict(fight_no=1,a="Fixture A",b="Fixture B",scheduled_rounds=3,
        stage_a_posture="PASS",evidence_density=dict(a_prior_ufc_bouts=1,b_prior_ufc_bouts=5),
        method_timing_coherence=dict(method_market_blocked_if_discrepancy_over_15pp=True))])
    sb=json.dumps(stage).encode()
    q=dict(event_date=stage["event_date"],stage_a_sha256=digest(sb),sportsbook="FanDuel",prices_verified_before_fight=True,synthetic_fixture=True,
        candidates=[dict(candidate_id="synthetic1",fight_no=1,fighter_a="Fixture A",fighter_b="Fixture B",
        market_spec=dict(kind="double_chance",side="a",methods=["KO_TKO","SUB"]),american_odds=200,
        quoted_at_utc=NOW,source_reference="FICTIONAL QUOTE")])
    return sb,rb,q

def test_synthetic_price_audit():
    s,r,q=fixture()
    out=audit(s,r,q,first_fight_utc=START,now=NOW,synthetic=True)
    x=out["quotes"][0]
    assert x["reference_probability"]==pytest.approx(.35)
    assert x["unified_probability"]==pytest.approx(.35)
    assert x["approved_official"] is False
    assert x["calibrated_conservative_probability"] is None
    assert set(x["block_reasons"])=={"independent_calibrated_conservative_probability_not_established","stage_a_pass","sparse_ufc_sample","method_timing_inconsistency"}
    assert out["official_approved_wagers"]==0

@pytest.mark.parametrize("spec,expected",[
    (dict(kind="moneyline",side="b"),(.35,.45)),
    (dict(kind="method",side="a",method="KO_TKO"),(.25,.2)),
    (dict(kind="fight_end_method",method="SUB"),(.15,.25)),
    (dict(kind="goes_distance",outcome="YES"),(.5,.4)),
    (dict(kind="total_rounds",direction="OVER",threshold=1.5),(.7,.6)),
    (dict(kind="round_to_start",round=3,outcome="YES"),(.6,.5)),
])
def test_market_mapping(spec,expected):
    _,r,_=fixture()
    assert market_probabilities(json.loads(r)["fights"][0],spec)==pytest.approx(expected)

@pytest.mark.parametrize("field,value",[
    ("quoted_at_utc","2026-12-05T15:00:00+00:00"),
    ("quoted_at_utc","2026-12-04T13:59:59+00:00"),
    ("quoted_at_utc","2026-12-05T14:01:00+00:00"),
    ("fighter_a","Fixture B"),
    ("model_probability",.99),
    ("gates",{}),
])
def test_invalid_quote(field,value):
    s,r,q=fixture();q["candidates"][0][field]=value
    with pytest.raises(ValueError):audit(s,r,q,first_fight_utc=START,now=NOW,synthetic=True)

def test_clock_digest_and_fixture_protection():
    s,r,q=fixture()
    with pytest.raises(ValueError):audit(s,r,q,first_fight_utc=START,now=START,synthetic=True)
    with pytest.raises(ValueError):audit(s,r,q,first_fight_utc=START,now=NOW)
    with pytest.raises(ValueError):audit(s,r+b" ",q,first_fight_utc=START,now=NOW,synthetic=True)
    q["sportsbook"]="Other"
    with pytest.raises(ValueError):audit(s,r,q,first_fight_utc=START,now=NOW,synthetic=True)

def test_live_cannot_use_local_lock_alone():
    s,r,q=fixture()
    f=json.loads(s)
    f.update(run_kind="OFFICIAL_STAGE_A",first_fight_utc=START)
    s=json.dumps(f).encode()
    q.update(synthetic_fixture=False,stage_a_sha256=digest(s))
    with pytest.raises(ValueError,match="Independent publication evidence required"):
        audit(s,r,q,first_fight_utc=START,now=NOW)

def test_live_receipt_digest_and_quote_time(monkeypatch):
    import wshlx_ufc.stage_b_frozen_audit as mod
    s,r,q=fixture()
    f=json.loads(s)
    f.update(run_kind="OFFICIAL_STAGE_A",first_fight_utc=START)
    s=json.dumps(f).encode()
    q.update(synthetic_fixture=False,stage_a_sha256=digest(s))
    receipt=dict(stage_a_sha256=digest(s),raw_sha256=digest(r),first_fight_utc=START,published_at_utc="2026-12-04T15:00:00+00:00")
    # Mock only the already-tested archive verifier; this is not actual proof.
    monkeypatch.setattr(mod,"verify_archive",lambda *a,**k:receipt)
    def run():
        return audit(s,r,q,first_fight_utc=START,now=NOW,publication_archive=b"fictional",publication_artifact={},publication_run={})
    assert run()["publication_receipt"]==receipt
    receipt["stage_a_sha256"]="0"*64
    with pytest.raises(ValueError,match="does not match"):run()
    receipt["stage_a_sha256"]=digest(s)
    q["candidates"][0]["quoted_at_utc"]="2026-12-04T14:59:00+00:00"
    with pytest.raises(ValueError,match="predates external"):run()
