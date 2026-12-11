"""No actual lineup, odds or forecasts. Test new Stage A preparation contract."""
from datetime import datetime,timezone,timedelta
import json,sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from prepare_legacy_stage_a import validate_request,relabel,sha,LINEAGE
from run_refreshed_three_view_card import SCHEMA,CUTOFF
NOW=datetime(2026,12,4,15,tzinfo=timezone.utc)
FIRST=NOW+timedelta(days=1)
def fixture():
    def f(n,i):return dict(name=n,regional_id=i,ufcstats_profile_id=None,identity_source_url="https://www.ufc.com/athlete/fixture")
    d=dict(schema=SCHEMA,event="SYNTHETIC ONLY",event_date="2026-12-05",first_fight_utc=FIRST.isoformat(),
       lineup_source_url="https://www.ufc.com/event/fixture",lineup_verified_by_caller=True,identity_verification_complete=True,verified_at_utc=NOW.isoformat(),
       UFC_history_current_through_last_completed_event_verified=True,last_completed_event_date=CUTOFF,
       fights=[dict(a=f("Display A",1),b=f("Display B",2),scheduled_rounds=5,weight_class="Middleweight Bout")])
    b=json.dumps(d).encode()
    r=dict(schema="WSHLX_LEGACY_STAGE_A_REQUEST_V1",lineup_sha256=sha(b),feature_policy=LINEAGE,
        authorize_stage_a_freeze=True,matchup_evidence=[dict(regional_ids=[2,1],written_review="Fictional evidence",
        source_references=["SYNTHETIC"],manual_downgrade_reason=None)])
    return b,r
def test_valid_request():
    b,r=fixture()
    d,first,e=validate_request(b,json.dumps(r).encode(),NOW)
    assert first==FIRST and e[(1,2)]==r["matchup_evidence"][0]
@pytest.mark.parametrize("k,v",[("lineup_sha256","0"*64),("feature_policy","refreshed research"),("authorize_stage_a_freeze",False),("matchup_evidence",[]),("odds",{})])
def test_request_rejection(k,v):
    b,r=fixture();r[k]=v
    with pytest.raises(ValueError):validate_request(b,json.dumps(r).encode(),NOW)
@pytest.mark.parametrize("k,v",[("regional_ids",[1,3]),("written_review",""),("source_references",[]),("manual_downgrade_reason","")])
def test_evidence_rejection(k,v):
    b,r=fixture();r["matchup_evidence"][0][k]=v
    with pytest.raises(ValueError):validate_request(b,json.dumps(r).encode(),NOW)
def test_clock_rejection():
    b,r=fixture()
    with pytest.raises(ValueError):validate_request(b,json.dumps(r).encode(),FIRST)
def test_relabel_preserves_probabilities_and_orientation():
    r=dict(a="Source A",b="Source B",winner_reference_pick="Source A",winner_v033_pick="Source B",winner_reference_p_a=.8,
        historical_shadow=dict(winner_pick="Source B",winner_p_a=.4),oof_unified_shadow=dict(winner_pick="Source A",winner_p_a=.6))
    p=[dict(source_name="Source A",display_name="Display A",regional_id=1),dict(source_name="Source B",display_name="Display B",regional_id=2)]
    with pytest.raises(ValueError):relabel(r,p[::-1])
    x=relabel(r,p)
    assert (x["a"],x["b"],x["winner_reference_pick"],x["winner_v033_pick"])==("Display A","Display B","Display A","Display B")
    assert x["historical_shadow"]["winner_pick"]=="Display B" and x["oof_unified_shadow"]["winner_pick"]=="Display A"
    assert x["winner_reference_p_a"]==.8 and x["historical_shadow"]["winner_p_a"]==.4
