"""Pre-freeze audit of actual roster only, NO models, forecasts, or fake clocks."""
from pathlib import Path
import hashlib,json
import pandas as pd
import rebuild_v027 as rb
from run_refreshed_three_view_card import DB,SHA,a,source,prepare,resolve
from riyadh_user_physical_overlay import blob
from riyadh_complete_physical_overlay import prepare as physical
ROOT=Path(__file__).resolve().parents[1]
DRAFT=ROOT/"research/lineups/ufcriyadh_2026-12-05_legacy_v2_input_draft_rounds_confirmed_2026-11-30.json"

def main():
    raw=DRAFT.read_bytes();d=json.loads(raw)
    assert d["schema"]=="WSHLX_STAGE_A_V2_INPUT_DRAFT_NOT_AUTHORIZATION"
    assert d["authorize_stage_a_freeze"] is False and d["odds_used"] is False
    assert d["actual_forecasts"]==0 and not d["stage_a_frozen"]
    fs=d["fights"];assert len(fs)==14 and [x["fight_no"] for x in fs]==list(range(1,15))
    assert [f["scheduled_rounds_candidate"] for f in fs]==[3]*12+[5,5]
    assert fs[12]["rounds_verified"] is True
    assert hashlib.sha256(DB.read_bytes()).hexdigest()==SHA
    t=source();_,static,history,coverage=prepare(t)
    con=a.get_tables(DB)
    try:pairs=resolve(t,fs,con)
    finally:con.close()
    day=pd.Timestamp(d["event_date"],tz="UTC")
    effective,overrides,ledger,official_ledger=physical(pairs,static,day)
    rows=[]
    for f,pair in zip(fs,pairs,strict=True):
        for z in pair:
            k=rb.norm_name(z["source_name"]);st=effective.get(k,{})
            h=history.get(k,[])
            rows.append({**z,"fight_no":f["fight_no"],"scheduled_rounds_candidate":f["scheduled_rounds_candidate"],
                         "prior_decisive_ufc_bouts":len(h),"prior_paired_stats_bouts":sum(x["paired_stats_available"] for x in h),
                         "height_inches":None if pd.isna(st.get("height_inches")) else float(st["height_inches"]),
                         "reach_inches":None if pd.isna(st.get("reach_inches")) else float(st["reach_inches"]),
                         "dob_known":bool(pd.notna(st.get("dob")))})
    assert len(rows)==28 and len({x["regional_id"] for x in rows})==28
    assert len(ledger)==10 and len(official_ledger)==12
    required={tuple(sorted(x["regional_ids"])) for x in d["matchup_evidence"]}
    assert required=={tuple(sorted(z["regional_id"] for z in p)) for p in pairs}
    missing=[r["display_name"] for r in rows if r["height_inches"] is None or r["reach_inches"] is None]
    assert not missing, 'Missing effective physical measurements: '+str(missing)
    report=dict(schema="WSHLX_RIYADH_COMPLETE_INPUT_READINESS_NOT_FORECAST",draft_blob_sha1=blob(raw),database_sha256=SHA,
        history_coverage=coverage,fights=14,identities=28,physical_complete=28-len(missing),missing_physical=missing,
        sparse_prior_under_two=[r["display_name"] for r in rows if r["prior_decisive_ufc_bouts"]<2],
        physical_ledger=ledger,official_physical_ledger=official_ledger,rows=rows,actual_forecasts=0,simulations=0,stage_a_frozen=False,odds_used=False,
        limitations="Pinned archive identity and coverage only. Actual bout contracts, event start, and current lineup not attested. No visual tape reviewed.")
    print("RIYADH_COMPLETE_READINESS",json.dumps(report,allow_nan=False))
    Path("riyadh_complete_input_readiness.json").write_text(json.dumps(report,indent=2,allow_nan=False))
if __name__=="__main__":main()
