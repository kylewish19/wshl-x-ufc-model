"""UFC335 artifact-bound three-view compatibility smoke; no live forecasts."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import rebuild_v027 as rb
from refit_ufc335_research_heads import load,ref_rows
from refit_reference_identity_corrected import rebuild,summarize
from smoke_refreshed_three_view import checked_load,reference_view,historical_view
from wshlx_ufc.refreshed_unified import compose,pinned_weights
from wshlx_ufc.models import fighter_double_chance
from wshlx_ufc.simulation import simulate_joint_outcomes

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser()
    for k in ("dataset","reference","historical","offsets","output"):
        ap.add_argument("--"+k,type=Path,required=True)
    a=ap.parse_args()
    assert not a.output.exists()
    reports=ROOT/"reports/model_health"
    d=read(reports/"2026-12-15_UFC335_DATASET_VERIFIED_DECISION.json")
    r=read(reports/"2026-12-15_UFC335_REFERENCE_HEADS_VERIFIED.json")
    z=read(reports/"2026-12-15_UFC335_HISTORICAL_AND_OFFSETS_VERIFIED.json")
    h,o=z["historical"],z["offsets"]
    for root,receipt in ((a.dataset,d),(a.reference,r),(a.historical,h),(a.offsets,o)):
        assert read(root/"manifest.json")==receipt["report"],str(root)
    t,hashes=load(a.dataset,r["dataset_manifest_sha256"])
    for receipt in (r,h,o):
        assert receipt["report"]["input_hashes"]==hashes
        assert receipt["report"]["history_through"]=="2026-12-12"
        assert receipt["report"]["production_migrated"] is False
    assert o["report"]["reference_manifest_sha256"]==sha(a.reference/"manifest.json")
    assert o["report"]["reference_baseline_sha256"]==r["report"]["model_sha256"]["method_baseline"]
    ref={**{k:checked_load(a.reference,k,v) for k,v in r["report"]["model_sha256"].items()},**{k:checked_load(a.offsets,k,v) for k,v in o["report"]["artifacts"].items()}}
    hist={k.removeprefix("historical_"):checked_load(a.historical,k,v) for k,v in h["report"]["model_sha256"].items()}
    assert len(ref)==5 and len(hist)==3
    assert all(str(pd.Timestamp(x.history_end).date())=="2026-12-12" for x in hist.values())
    rb.TRAINING_CUTOFF=pd.Timestamp("2026-12-13",tz="UTC")
    f,s,static=rb.load_fights(a.dataset)
    _,history,cov=rebuild(f,rb.aggregate_fight_stats(f,s),static)
    assert len(f)==8857 and cov=={"paired":8836,"missing":21}
    assert str(f.event_date.max().date())=="2026-12-12"
    # Check all newly admitted fighters have a measured Dec12 history entry.
    for b in d["report"]["identity_ledger"]:
        for n in b["names"]:
            items=history[rb.norm_name(n)]
            assert len([x for x in items if x["event_date"].date().isoformat()=="2026-12-12" and x["paired_stats_available"]])==1,n
    day=pd.Timestamp("2026-12-16",tz="UTC")
    cases=[(("Bruno Silva [Bulldog]","Amir Albazi"),"Flyweight Bout",900),
           (("Dan Hooker","Mateusz Gamrot"),"Lightweight Bout",1500)]
    checks=0;coherence_checks=0;simulations=0
    for names,wc,seconds in cases:
        assert all(rb.norm_name(n) in history and rb.norm_name(n) in static for n in names)
        sa,sb=(summarize(n,history,static,day) for n in names)
        rv=reference_view(sa,sb,wc,seconds,ref)
        hv=historical_view(t,names,wc,seconds,day,hist)
        # historical_view checks counterfactual outcome label invariance for all three heads.
        views=compose(rv,hv,scheduled_seconds=seconds)
        assert views["weights_current"]==pinned_weights() and not views["weights_refitted"]
        for name in ("reference","historical","unified"):
            v=views[name];p=v["winner_p_a"]
            assert 0<p<1
            assert len(v["hazards_30s"])==seconds//30
            assert all(0<x<1 for x in v["hazards_30s"])
            assert np.isclose(v["timing_direct"]["GTD_YES"]+v["timing_direct"]["GTD_NO"],1)
            for arm,j in v["coherence"].items():
                assert np.isclose(sum(j.values()),1) and all(0<x<1 for x in j.values())
                assert all(0<=x<=1 for x in fighter_double_chance(j).values())
                if arm!="raw":assert np.isclose(sum(j[k] for k in j if k.startswith("A_")),p)
                if arm=="winner_and_timing_aligned":assert np.isclose(sum(j[k] for k in j if not k.endswith("_DEC")),v["timing_direct"]["GTD_NO"])
                sim=simulate_joint_outcomes(j,trials=10000,seed=1125)
                assert np.isclose(sum(sim.values()),1) and all(0<=x<=1 for x in sim.values())
                coherence_checks+=1;simulations+=10000
            checks+=1
    report=dict(schema="WSHLX_UFC335_THREE_VIEW_COMPATIBILITY_V1",history_through="2026-12-12",dataset_manifest_sha256=r["dataset_manifest_sha256"],input_hashes=hashes,reference_hashes=r["report"]["model_sha256"],historical_hashes=h["report"]["model_sha256"],offset_hashes=o["report"]["artifacts"],weights_current=pinned_weights(),weights_refitted=False,coverage=cov,artifact_hashes_verified=8,hypothetical_matchups=len(cases),model_views_checked=checks,coherence_distributions_checked=coherence_checks,simulation_trials_per_distribution=10000,total_simulation_trials=simulations,historical_synthetic_outcome_invariance=True,ufc335_fighter_history_checked=24,real_card_predictions=0,prospective_credit=0,production_migrated=False,model_promoted=False)
    with a.output.open("x") as fp:json.dump(report,fp,indent=2,allow_nan=False)
    print("UFC335_INTEGRATION",json.dumps(report,allow_nan=False))
if __name__=="__main__":main()
