"""Synthetic only: pre-event lineup gate boundary and leakage regression tests."""
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from run_refreshed_three_view_card import gate, SCHEMA, CUTOFF

FIRST = datetime(2026, 12, 5, 15, tzinfo=timezone.utc)
NOW = FIRST - timedelta(hours=48)

def fixture(now=NOW):
    def fighter(name, ident, profile):
        return dict(name=name, regional_id=ident, ufcstats_profile_id=profile,
                    identity_source_url="https://www.ufc.com/athlete/test-fixture")
    return dict(schema=SCHEMA, event="SYNTHETIC ONLY", event_date="2026-12-05",
                first_fight_utc=FIRST.isoformat(),
                lineup_source_url="https://www.ufc.com/event/test-fixture",
                lineup_verified_by_caller=True, identity_verification_complete=True,
                verified_at_utc=now.isoformat(),
                UFC_history_current_through_last_completed_event_verified=True,
                last_completed_event_date=CUTOFF,
                fights=[dict(a=fighter("Fixture A", 1, "0"*16),
                             b=fighter("Fixture B", 2, "1"*16),
                             scheduled_rounds=3, weight_class="Middleweight Bout")])

@pytest.mark.parametrize("delta,accepted", [
    (timedelta(hours=72, microseconds=1), False),
    (timedelta(hours=72), True),
    (timedelta(hours=48), True),
    (timedelta(microseconds=1), True),
    (timedelta(0), False),
    (-timedelta(seconds=1), False),
])
def test_lock_window(delta, accepted):
    now = FIRST - delta
    d = fixture(now)
    if accepted:
        assert gate(d, now) == FIRST
    else:
        with pytest.raises(ValueError):
            gate(d, now)

@pytest.mark.parametrize("age,accepted", [
    (timedelta(hours=72), True),
    (timedelta(hours=72, microseconds=1), False),
    (timedelta(0), True),
    (-timedelta(microseconds=1), False),
])
def test_attestation_age(age, accepted):
    d = fixture()
    d["verified_at_utc"] = (NOW-age).isoformat()
    if accepted:
        assert gate(d, NOW) == FIRST
    else:
        with pytest.raises(ValueError, match="verification"):
            gate(d, NOW)

@pytest.mark.parametrize("field,value", [
    ("schema", "WSHLX_ROSTER_OBSERVATION_NOT_LOCK_V1"),
    ("lineup_verified_by_caller", False),
    ("identity_verification_complete", False),
    ("UFC_history_current_through_last_completed_event_verified", False),
    ("last_completed_event_date", "2026-11-28"),
    ("lineup_source_url", "https://www.ufc.com.example.org/event/fake"),
    ("lineup_source_url", "http://www.ufc.com/event/fake"),
    ("first_fight_utc", "2026-12-05T15:00:00"),
    ("event_date", "2026-12-06"),
])
def test_root_rejections(field, value):
    d = fixture()
    d[field] = value
    with pytest.raises(ValueError):
        gate(d, NOW)

@pytest.mark.parametrize("field,value", [
    ("odds", {"A": -110}),
    ("result", "A_KO"),
    ("scheduled_rounds", None),
    ("scheduled_rounds", True),
    ("scheduled_rounds", 4),
    ("weight_class", "Middleweight Title Bout"),
    ("weight_class", "Unknown"),
])
def test_fight_rejections(field, value):
    d = fixture()
    d["fights"][0][field] = value
    with pytest.raises(ValueError):
        gate(d, NOW)

def test_valid_five_round_co_main_and_title():
    d = fixture()
    d["fights"][0]["scheduled_rounds"] = 5
    assert gate(d, NOW) == FIRST
    d["fights"][0]["weight_class"] = "Middleweight Title Bout"
    assert gate(d, NOW) == FIRST

@pytest.mark.parametrize("field,value", [
    ("regional_id", 1),
    ("regional_id", True),
    ("ufcstats_profile_id", "bad"),
    ("identity_source_url", "https://unknown.example/fighter"),
    ("odds", -110),
])
def test_identity_rejections(field, value):
    d = fixture()
    d["fights"][0]["b"][field] = value
    with pytest.raises(ValueError):
        gate(d, NOW)

def test_input_unchanged_and_offset_normalized():
    d = fixture()
    d["first_fight_utc"] = "2026-12-05T10:00:00-05:00"
    old = deepcopy(d)
    assert gate(d, NOW) == FIRST
    assert d == old

def test_naive_clock_and_extra_root_market_rejected():
    d = fixture()
    with pytest.raises(ValueError, match="Aware clock"):
        gate(d, NOW.replace(tzinfo=None))
    d["fanduel_prices"] = {}
    with pytest.raises(ValueError):
        gate(d, NOW)
