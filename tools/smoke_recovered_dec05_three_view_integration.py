"""December 5 integration contract. Synthetic matchups only, not a card runner.
Uses checksum-pinned updated dataset and independently trained model artifacts.
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import rebuild_v027 as rb
from refit_dec05_research_heads import HASHES
from refit_dec05_recovered_research_heads import load
RECOVERED_SHA='6698de25c6d2456c5434d91ca5740e8a2562899ad1921a6e60177c73085b72e5'
from refit_reference_identity_corrected import rebuild
from smoke_refreshed_three_view import checked_load
from run_refreshed_three_view_card import evaluate
from wshlx_ufc.refreshed_unified import pinned_weights
from wshlx_ufc.joint_coherence_shadow import JOINT_KEYS

REF={"winner":"884d580503aaa75b4669754a660dd80d7722fc5f20dd57549906920533c5bd68","method_baseline":"48b30db33d9a50f786540cc3056ddd56a322396005039f540d563eca4f4b03ae","timing_30s":"3e684d79aeb40ab6ce16b126680a5ffcd9b5ed3df6907ef24cfe7cd1f55863bd"}
OFF={"method_calibrator":"1d40aebf37b90f36c1bd0bad2ddd1f65fe388700376427b53cf9d49274ed7511","method_residual":"c180ea7040d794defccf606ab064cd4e973e3e36c8fe6172639c0f20ea74d392"}
def require(ok,msg):
    if not ok:raise ValueError(msg)
def main():
    p=argparse.ArgumentParser()
    for k in ("dataset","reference","offsets","historical","historical-registration","output"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    t,recovered_hashes=load(a.dataset,RECOVERED_SHA)
    parity=json.loads((Path(__file__).resolve().parents[1]/'reports/model_health/2026-12-09_RECOVERED_TRAINING_PARITY_VERIFIED_DECISION.json').read_text())
    require(parity['run_id']==48404849137 and parity['report']['dataset_hashes']==recovered_hashes and parity['report']['reference_training_frames_exact'] and parity['report']['historical_training_frame_exact'],'Training parity registration')
    rm=json.loads((a.reference/"manifest.json").read_text())
    om=json.loads((a.offsets/"manifest.json").read_text())
    hm=json.loads((a.historical/"manifest.json").read_text())
    reg=json.loads(a.historical_registration.read_text())
    require(reg["schema"]=="WSHLX_DEC05_HISTORICAL_REGISTRATION_V1" and reg["run_id"]==47937027112,"Historical registration")
    hist=reg["model_sha256"]
    require(set(hist)=={"historical_winner","historical_method","historical_timing"},"Historical head names")
    for m in (rm,om,hm):require(m["history_through"]=="2026-12-05" and m["input_hashes"]==HASHES and not m["production_migrated"],"Manifest mismatch")
    require(rm["model_sha256"]==REF and om["artifacts"]==OFF and hm["model_sha256"]==hist,"Pinned artifact mismatch")
    require(om["reference_baseline_sha256"]==REF["method_baseline"] and om["feedback_rows"]==191,"Offset lineage")
    refs={**{n:checked_load(a.reference,n,h) for n,h in REF.items()},**{n:checked_load(a.offsets,n,h) for n,h in OFF.items()}}
    historical={n.removeprefix("historical_"):checked_load(a.historical,n,h) for n,h in hist.items()}
    require(all(str(pd.Timestamp(m.history_end).date())=="2026-12-05" for m in historical.values()),"Historical cutoff")
    rb.TRAINING_CUTOFF=pd.Timestamp("2026-12-06",tz="UTC")
    fights,stats,static=rb.load_fights(a.dataset)
    _,history,coverage=rebuild(fights,rb.aggregate_fight_stats(fights,stats),static)
    require(len(fights)==8845 and coverage=={"paired":8824,"missing":21},"History coverage")
    used=set();fixtures=[]
    existing={frozenset((rb.norm_name(x.fighter_a),rb.norm_name(x.fighter_b))) for x in fights.itertuples(index=False)}
    recovered_names=set(t["stats"].iloc[-130:]["FIGHTER"])
    require(len(recovered_names)==48,"Recovered fighter population")
    target=fights[fights.event_date.dt.strftime("%Y-%m-%d").isin(["2026-11-14","2026-11-21"])]
    for x in target.iloc[::-1].itertuples(index=False):
        names=(x.fighter_a,x.fighter_b);keys={rb.norm_name(n) for n in names}
        if len(keys)!=2 or keys&used or not keys.issubset(static):continue
        fixtures.append((names,x.weight_class));used.update(keys)
        if len(fixtures)==14:break
    require(len(fixtures)==14,"Fixture shortage")
    require(all(n in recovered_names for pair,_ in fixtures for n in pair),"Fixtures must exercise recovered history")
    for shift in range(1,14):
        rows=[{"names":(z[0][0],fixtures[(i+shift)%14][0][1]),"rounds":5 if i in (0,1) else 3,"weight_class":z[1].replace("Title ","")} for i,z in enumerate(fixtures)]
        if not any(frozenset(rb.norm_name(n) for n in x["names"]) in existing for x in rows):break
    else:raise ValueError("No nonhistorical fixture permutation")
    day=pd.Timestamp("2026-12-07",tz="UTC")
    result=evaluate(t,rows,day,static,history,refs,historical)
    require(len(result)==14,"Fixture count")
    for f in result:
        require(not f["bet_authorized"],"Unexpected authorization")
        for name in ("reference","historical","unified"):
            v=f["models"][name]
            require(set(v["coherence"])=={"raw","winner_aligned","winner_and_timing_aligned"},"Coherence missing")
            pa=v["winner_p_a"]
            for k,j in v["coherence"].items():
                require(set(j)==set(JOINT_KEYS) and all(np.isfinite(x) and x>0 for x in j.values()) and np.isclose(sum(j.values()),1),"Joint distribution")
                if k!="raw":require(np.isclose(sum(j[z] for z in JOINT_KEYS if z.startswith("A_")),pa),"Winner margin")
                if k=="winner_and_timing_aligned":require(np.isclose(sum(j[z] for z in JOINT_KEYS if not z.endswith("_DEC")),v["timing_direct"]["GTD_NO"]),"Finish margin")
                require(np.isclose(sum(v["joint_simulations_10000"][k].values()),1),"Simulation mass")
            require(len(v["hazards_30s"])==10*f["scheduled_rounds"],"Round schedule")
    report=dict(schema="WSHLX_RECOVERED_DEC05_INTEGRATION_SMOKE_V1",history_through="2026-12-05",dataset_hashes=recovered_hashes,training_dataset_hashes=HASHES,training_parity_run=48404849137,recovered_fighter_fixtures=28,reference_hashes=REF,offset_hashes=OFF,historical_hashes=hist,fixture_bouts=14,model_views=42,coherence_variants=126,simulation_trials_per_variant=10000,three_round_fixtures=12,five_round_fixtures=2,reversed_outcome_and_method_invariance=True,nonhistorical_fixtures=True,unified_weights_current=pinned_weights(),unified_weights_refitted=False,coverage=coverage,real_card_predictions=0,production_migrated=False,bet_authorized=False,prospective_accuracy_validated=False)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x") as f:json.dump(report,f,indent=2,allow_nan=False)
    print("RECOVERED_INTEGRATION",json.dumps(report,allow_nan=False))
if __name__=="__main__":main()
