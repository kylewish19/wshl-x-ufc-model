"""Archived Qatar market policy parity, synthetic boundaries, no live forecasts."""
import json
from pathlib import Path
import pytest
from wshlx_ufc.stage_a_markets import method_summary,primary_timing,timing_consistency,exact_rounds,TIMING
ROOT=Path(__file__).resolve().parents[1]/"data/locks/ufcqatar_2026-11-21"

def test_archived_qatar_markets():
    raw=(ROOT/"stage_a_model_raw_three_view.json").read_bytes()
    final=(ROOT/"stage_a_final_selection.json").read_bytes()
    for r,f in zip(json.loads(raw)["fights"],json.loads(final)["fights"],strict=True):
        m=method_summary(r)
        for k,v in m.items():
            if k=="double_chance_current":assert v==pytest.approx(f[k])
            elif k=="bet_authorized":assert v is False
            elif k.startswith("winner_plus") or "conditional_if" in k:assert v==pytest.approx(f["method"][k])
            else:assert v==f["method"][k],k
        c=r["timing_v033_sim_10000"]
        u=r["oof_unified_shadow"]["timing_sim_10000"]
        assert primary_timing(c,u)==f["primary_timing_forecast"]
        assert timing_consistency(r["joint_calibrated"],c,u)==f["method_timing_coherence"]
        assert exact_rounds(c,r["scheduled_seconds"])==pytest.approx(f["timing_current"]["exact_finish_round_from_sim_10000"])
    assert (ROOT/"stage_a_model_raw_three_view.json").read_bytes()==raw
    assert (ROOT/"stage_a_final_selection.json").read_bytes()==final

def test_primary_timing_tie_break_and_r2_exclusion():
    c={k:.5 for k,_,_ in TIMING};u=c.copy()
    c["ROUND_2_STARTS_YES"]=u["ROUND_2_STARTS_YES"]=.99
    assert primary_timing(c,u)["market_key"]=="GTD_NO"
    c["GTD_YES"]=.6
    assert primary_timing(c,u)["market_key"]=="GTD_YES"
    u["OVER_1.5"]=c["OVER_1.5"]=.7
    assert primary_timing(c,u)["market_key"]=="OVER_1.5"

@pytest.mark.parametrize("n",[3,5])
def test_exact_round_partition(n):
    t={f"ROUND_{i}_STARTS_YES":1-(i-1)*.1 for i in range(2,n+1)}
    t["GTD_YES"]=.2
    out=exact_rounds(t,300*n)
    assert len(out)==n+1 and sum(out.values())==pytest.approx(1)
    assert all(x>=0 for x in out.values())

def test_invalid_rounds_and_timing():
    with pytest.raises(ValueError):exact_rounds({},1200)
    with pytest.raises(ValueError):exact_rounds({"ROUND_2_STARTS_YES":.5,"ROUND_3_STARTS_YES":.7,"GTD_YES":.4},900)
    c={k:.5 for k,_,_ in TIMING};u=c.copy();u["GTD_NO"]=float("nan")
    with pytest.raises(ValueError):primary_timing(c,u)
