"""Assess new grappling features and inventory overlap before any training."""
import argparse,json,hashlib,re
from pathlib import Path
import numpy as np
import pandas as pd
from refit_ufc335_research_heads import load
from wshlx_ufc.historical_strict_day_shadow import build_strict_day_perspective_rows
from wshlx_ufc.opponent_grappling_shadow import build,FIELDS
ROOT=Path(__file__).resolve().parents[1]
KEY=["fight_id","fighter","date"]
def synthetic():
    events=pd.DataFrame({"EVENT":["one","two"],"DATE":["2020-01-01","2020-01-02"]})
    results=pd.DataFrame([dict(EVENT=e,BOUT=b,OUTCOME=o,METHOD="Submission",ROUND=1,TIME="2:00",WEIGHTCLASS="Lightweight Bout",**{"TIME FORMAT":"3 Rnd"}) for e,b,o in [("one","A vs. B","W/L"),("one","A vs. C","W/L"),("two","A vs. D","W/L")]])
    stats=pd.DataFrame([dict(EVENT=r.EVENT,BOUT=r.BOUT,FIGHTER=n,ROUND="Round 1",TD="1 of 2",CTRL="0:30",**{"SUB.ATT":1}) for r in results.itertuples() for n in r.BOUT.split(" vs. ")])
    f,_=build(events,results,stats)
    changed=stats.copy();changed.loc[(changed.BOUT=="A vs. B")&(changed.FIGHTER=="A"),"TD"]="2 of 2"
    g,_=build(events,results,changed)
    first=f.date==pd.Timestamp("2020-01-01")
    pd.testing.assert_frame_equal(f.loc[first],g.loc[first])
    assert not f.loc[~first].equals(g.loc[~first])
    rev,_=build(events,results.iloc[::-1],stats.iloc[::-1])
    pd.testing.assert_frame_equal(f,rev)
    return True
def main():
    p=argparse.ArgumentParser()
    for k in ("dataset","inventory","output"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();assert not a.output.exists()
    inv=json.loads(a.inventory.read_text())
    receipt=json.loads((ROOT/"reports/model_health/2026-12-15_OFFSEASON_INVENTORY_VERIFIED_V1.json").read_text())
    assert inv["summary"]==receipt["inventory"]["summary"]
    r=json.loads((ROOT/"reports/model_health/2026-12-15_UFC335_REFERENCE_HEADS_VERIFIED.json").read_text())
    t,_=load(a.dataset,r["dataset_manifest_sha256"])
    assert synthetic()
    f,cov=build(t["events"],t["results"],t["stats"])
    base=build_strict_day_perspective_rows(t["events"],t["results"],t["stats"],t["fighters"])
    base=base[(base.date.dt.year>=2001)&base.fight_method.isin(["KO_TKO","SUB","DEC"])].copy()
    assert not base.duplicated(KEY).any() and not f.duplicated(KEY).any()
    z=base.merge(f,on=KEY,how="outer",validate="one_to_one",indicator=True)
    assert (z._merge=="both").all(),z._merge.value_counts().to_dict()
    features=[k for k in f if k.startswith("gr_")]
    assert len(features)==2*len(FIELDS)+3
    assert not any(k in base for k in features)
    assert not np.isinf(z[features].to_numpy(float)).any()
    groups={}
    for name,g in [("all_modern",z),("2022_plus",z[z.date.dt.year>=2022]),("2022_plus_both_measured",z[(z.date.dt.year>=2022)&(z.gr_measured_bouts>0)&(z.gr_opp_measured_bouts>0)])]:
        groups[name]=dict(perspectives=len(g),fights=g.fight_id.nunique(),nonmissing={k:int(g[k].notna().sum()) for k in features},both_measured=int(((g.gr_measured_bouts>0)&(g.gr_opp_measured_bouts>0)).sum()))
    # Inspect all inventoried research reports and feature declarations; flag potential overlap for manual review.
    terms=re.compile(r"opponent.adjust|opponent.condition|grappl|submission|takedown|spatial|strike.style|hybrid",re.I)
    overlap_files=[dict(path=x["path"],doc=x["doc"],feature_declarations=x["feature_declarations"]) for x in inv["source_files"] if terms.search(x["path"]+" "+x["doc"]+" "+str(x["feature_declarations"]))]
    overlap_reports=[x for x in inv["research_reports"] if terms.search(x["path"]+" "+x["decision"])]
    out=dict(schema="WSHLX_OPPONENT_GRAPPLING_FEASIBILITY_V1",source_coverage=cov,groups=groups,feature_names=features,synthetic_no_same_day_dependency=True,synthetic_next_day_update=True,synthetic_order_invariant=True,prior_report_review_inventory_count=len(inv["research_reports"]),overlap_reports=overlap_reports,overlap_files=overlap_files,limits="Measured complete paired TD/sub/control exposure only, 2001+; no inferred position/causal conversions. Fixed shrinkage defaults, no training or predictive comparison. Potential overlap must be reviewed before preregistration.",training_changes=0,production_migrated=False,prospective_credit=0)
    with a.output.open("x") as p:json.dump(out,p,indent=2,allow_nan=False)
    print("GRAPPLING_FEASIBILITY",json.dumps({k:v for k,v in out.items() if k not in ("overlap_files","overlap_reports")},allow_nan=False))
    print("GRAPPLING_PRIOR_REVIEW",json.dumps({"reports":[{"path":x["path"],"decision":x["decision"][:450]} for x in overlap_reports],"files":[x["path"] for x in overlap_files]},allow_nan=False))
if __name__=="__main__":main()
