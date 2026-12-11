"""Synthetic future query contract, never actual forecasts or published picks."""
import argparse,json
from datetime import date
from pathlib import Path
import numpy as np
from run_strike_style_research import registered_models,query_features,infer,registration,load,require
from wshlx_ufc.prefight_finish_resistance import _load_records
def main():
    p=argparse.ArgumentParser()
    for k in ("dataset","heads","output"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();r=registration();t,h=load(a.dataset,r["dataset_hashes"]["ufc_fight_stats.csv"])
    require(h==r["dataset_hashes"],"Source drift")
    models,priors,m=registered_models(a.heads,r)
    base=_load_records(a.dataset,date(2026,12,6))
    existing={frozenset((x["a"],x["b"])) for x in base}
    recent=set(t["stats"].iloc[-130:]["FIGHTER"])
    roster=sorted(recent);require(len(roster)==48,"Recovered roster drift")
    pairs=[];used=set()
    for u in roster:
        if u in used:continue
        v=next((n for n in reversed(roster) if n!=u and n not in used and frozenset((u,n)) not in existing),None)
        if v is None:continue
        pairs.append((u,v));used.update((u,v))
        if len(pairs)==14:break
    require(len(pairs)==14,"Synthetic fixture shortage")
    ff=query_features(a.dataset,"2026-12-10",pairs)
    require(len(ff)==14 and all(x[1][0]>0 and x[1][30]>0 for x in ff),"Recovered style exposure")
    for i,v in enumerate(ff,1):
        rounds=5 if i<=2 else 3
        result=infer(models,priors,v,rounds,i)
        require(set(result)=={"linear_joint","strike_style_joint"},"Model views")
        for z in result.values():
            require(len(z["survival_150s"])==2*rounds and np.isclose(sum(z["six_joint"].values()),1) and np.isclose(sum(z["joint_simulation_10000"].values()),1),"Inference mass")
    try:query_features(a.dataset,"2026-12-05",pairs)
    except ValueError:pass
    else:raise AssertionError("Same-day source leakage accepted")
    report=dict(schema="WSHLX_STRIKE_STYLE_QUERY_SMOKE_V1",training_fights=m["training_fights"],artifact_hashes=m["artifact_hashes"],fictional_bouts=14,recovered_fixture_fighters=28,model_views=28,three_round_fixtures=12,five_round_fixtures=2,simulation_trials_per_view=10000,mirror_checks=True,same_day_cutoff_rejected=True,actual_predictions=0,production_migrated=False,limits="Synthetic query helper test only; no external lineup or publication verification.")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x") as f:json.dump(report,f,indent=2,allow_nan=False)
    print("STRIKE_STYLE_QUERY",json.dumps(report,allow_nan=False))
if __name__=="__main__":main()
