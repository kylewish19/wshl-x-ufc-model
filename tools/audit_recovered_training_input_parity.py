"""Compare serialized old/repaired inputs, and confirm recovered history affects future features only."""
import argparse,json
from pathlib import Path
import pandas as pd
import rebuild_v027 as rb
from refit_dec05_research_heads import load as old_load,ref_rows as old_rows
from refit_dec05_recovered_research_heads import load as new_load,ref_rows as new_rows
from refit_reference_identity_corrected import rebuild,summarize
from audit_identity_safe_csv import frame
from wshlx_ufc.historical_data import col

def require(ok,msg):
    if not ok:raise ValueError(msg)
def histories(root):
    rb.TRAINING_CUTOFF=pd.Timestamp("2026-12-06",tz="UTC")
    f,s,p=rb.load_fights(root)
    _,h,c=rebuild(f,rb.aggregate_fight_stats(f,s),p)
    return h,p,c
def future(t,names):
    event="__RECOVERED_STATS_SYNTHETIC_QUERY_ONLY__"
    day="2026-12-10"
    ev=pd.concat([t["events"],pd.DataFrame([{"EVENT":event,"DATE":day}])],ignore_index=True)
    tf=col(t["results"],"TIME FORMAT","TIME_FORMAT")
    query=pd.DataFrame([{"EVENT":event,"BOUT":n+" vs. RecoveryFixture"+str(i),"OUTCOME":"W/L","METHOD":"Decision - Unanimous","ROUND":3,"TIME":"5:00","WEIGHTCLASS":"Lightweight Bout",tf:"3 Rnd"} for i,n in enumerate(names)])
    u={**t,"events":ev,"results":pd.concat([t["results"],query],ignore_index=True)}
    f=frame(u);f=f[(f.event==event)&f.fighter.isin(names)].set_index("fighter").sort_index()
    require(len(f)==len(names),"Future query cardinality")
    return f
def main():
    p=argparse.ArgumentParser()
    for k in ("base","recovered","output"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    old=old_load(a.base);new,hashes=new_load(a.recovered,"6698de25c6d2456c5434d91ca5740e8a2562899ad1921a6e60177c73085b72e5")
    x,_=old_rows(a.base);y,_=new_rows(a.recovered)
    for u,v in zip(x,y,strict=True):pd.testing.assert_frame_equal(u,v,check_exact=True,check_dtype=False)
    pd.testing.assert_frame_equal(frame(old),frame(new),check_exact=True,check_dtype=False)
    ho,po,co=histories(a.base);hn,pn,cn=histories(a.recovered)
    require(ho.keys()==hn.keys(),"History identity drift")
    delta={k:sum(z["paired_stats_available"] for z in hn[k])-sum(z["paired_stats_available"] for z in ho[k]) for k in ho}
    require(sum(delta.values())==48 and all(v>=0 for v in delta.values()),"History recovery count")
    appended=new["stats"].iloc[len(old["stats"]):]
    names=sorted(set(appended["FIGHTER"]))
    require({rb.norm_name(n) for n in names}=={k for k,v in delta.items() if v},"Affected fighter coverage")
    day=pd.Timestamp("2026-12-10",tz="UTC")
    ref_changed=[]
    for n in names:
        s=summarize(n,ho,po,day);t=summarize(n,hn,pn,day)
        a0=pd.Series(s);a1=pd.Series(t)
        if not a0.equals(a1):ref_changed.append(n)
    f0,f1=future(old,names),future(new,names)
    require(f0.index.equals(f1.index),"Future identity drift")
    require((f1.stat_fights-f0.stat_fights).eq(pd.Series({n:delta[rb.norm_name(n)] for n in names})).all(),"Historical exposure delta")
    require(f0.ufc_fights.equals(f1.ufc_fights) and f0.ufc_win_pct.equals(f1.ufc_win_pct),"Outcome history drift")
    report=dict(schema="WSHLX_RECOVERED_INPUT_PARITY_V1",dataset_hashes=hashes,reference_training_frames_exact=True,historical_training_frame_exact=True,
        recovered_fighter_history_entries=48,affected_fighters=len(names),reference_future_summary_changed=len(ref_changed),historical_future_exposure_changed=len(names),
        previous_coverage=co,recovered_coverage=cn,synthetic_query_only=True,real_predictions=0,refit_needed_for_identical_inputs=False,production_migrated=False,
        limits="Exact equality of serialized input feature frames and unchanged results. Existing training artifacts retained; no claim of predictive improvement.")
    with a.output.open("x") as f:json.dump(report,f,indent=2)
    print("RECOVERED_PARITY",json.dumps(report))
if __name__=="__main__":main()
