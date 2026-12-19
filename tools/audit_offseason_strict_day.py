"""Audit strict-day state against legacy and row order; no model fitting."""
import argparse,hashlib,json
from collections import Counter
from pathlib import Path
import pandas as pd
from wshlx_ufc.historical_data import build_prefight_perspective_rows as legacy
from wshlx_ufc.historical_strict_day_shadow import build_strict_day_perspective_rows as strict
from refit_ufc335_research_heads import load
ROOT=Path(__file__).resolve().parents[1]
KEY=["fight_id","fighter"]
LABELS=["win","fight_method"]
def build(fn,t):
    f=fn(t["events"],t["results"],t["stats"],t["fighters"])
    assert not f.duplicated(KEY).any()
    return f.set_index(KEY).sort_index()
def compare(x,y):
    assert x.index.equals(y.index) and list(x)==list(y)
    pd.testing.assert_frame_equal(x[LABELS],y[LABELS],check_dtype=False)
    z=(x.eq(y)|(x.isna()&y.isna())).fillna(False)
    changed=~z.all(axis=1)
    years=pd.to_datetime(x["date"]).dt.year
    return dict(rows=len(x),changed_rows=int(changed.sum()),changed_fights=int(x.loc[changed].index.get_level_values(0).nunique()),by_year={str(k):int(v) for k,v in years[changed].value_counts().sort_index().items()},changed_fields={k:int(v) for k,v in (~z).sum().items() if v},modern_changed=int((changed&(years>=2001)).sum()),test_2022_plus_changed=int((changed&(years>=2022)).sum()))
def synthetic():
    ev=pd.DataFrame({"EVENT":["one","two"],"DATE":["2020-01-01","2020-01-02"]})
    rr=pd.DataFrame([dict(EVENT=e,BOUT=b,OUTCOME=o,METHOD="Decision",ROUND=3,TIME="5:00",WEIGHTCLASS="Lightweight Bout",**{"TIME FORMAT":"3 Rnd"}) for e,b,o in [("one","A vs. B","W/L"),("one","A vs. C","W/L"),("two","A vs. D","W/L")]])
    t={"events":ev,"results":rr,"stats":pd.DataFrame(columns=["EVENT","BOUT","FIGHTER"]),"fighters":pd.DataFrame({"FIGHTER":["A","B","C","D"]})}
    base=build(strict,t)
    flipped={**t,"results":rr.copy()};flipped["results"].loc[0,"OUTCOME"]="L/W"
    other=build(strict,flipped)
    later=base["date"]==pd.Timestamp("2020-01-02")
    pd.testing.assert_frame_equal(base.loc[~later].drop(columns=LABELS),other.loc[~later].drop(columns=LABELS))
    assert not base.loc[later].drop(columns=LABELS).equals(other.loc[later].drop(columns=LABELS))
    native=build(legacy,t);alt=build(legacy,flipped)
    assert not native.loc[~later].drop(columns=LABELS).equals(alt.loc[~later].drop(columns=LABELS))
def main():
    p=argparse.ArgumentParser()
    for k in ("dataset","inventory","output"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();assert not a.output.exists()
    rec=json.loads((ROOT/"reports/model_health/2026-12-15_OFFSEASON_INVENTORY_VERIFIED_V1.json").read_text())
    inv=json.loads(a.inventory.read_text())
    assert inv["summary"]==rec["inventory"]["summary"]
    r=json.loads((ROOT/"reports/model_health/2026-12-15_UFC335_REFERENCE_HEADS_VERIFIED.json").read_text())
    t,_=load(a.dataset,r["dataset_manifest_sha256"])
    synthetic()
    x=build(legacy,t);y=build(strict,t)
    assert len(x)==len(y)==17764
    rev={**t,"results":t["results"].iloc[::-1].reset_index(drop=True)}
    xr=build(legacy,rev);yr=build(strict,rev)
    ab=compare(x,y);lr=compare(x,xr);sr=compare(y,yr)
    # Only fields on dates with repeated fighters (including NC/draw) should differ
    # between strict and native with identical original order; no future rows changed.
    # Quantify rather than assert on a Reference-only repeated-fighter inventory.
    missing=[]
    for f in inv["missing_fights"]:
        b=f.get("canonical_bout",{});rr=f.get("round_rows",[])
        missing.append(dict(fight_key=f["fight_key"],date=f["date"],source_rounds=len(rr),canonical_date=b.get("event_date"),canonical_end_round=b.get("end_round"),null_fields=dict(Counter(k for row in rr for k,v in row.items() if v is None))))
    out=dict(schema="WSHLX_STRICT_DAY_ASOF_AUDIT_V1",legacy_vs_strict=ab,legacy_reverse_order=lr,strict_reverse_order=sr,synthetic_same_day_outcome_invariance=True,synthetic_next_day_history_updates=True,legacy_synthetic_same_day_dependency=True,missing_raw_details=missing,training_changes=0,production_migrated=False,prospective_credit=0,limits="Date-level lock, no intraday timestamps. Same-day outcome dependence in legacy can be legitimate for documented tournament order but not pre-card predictions. Strict builder preserves archived order for later-day updates; reverse-order differences quantify unresolved order dependence. No model refit.")
    with a.output.open("x") as f:json.dump(out,f,indent=2,allow_nan=False)
    print("STRICT_DAY_AUDIT",json.dumps(out,allow_nan=False))
if __name__=="__main__":main()
