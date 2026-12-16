"""Append disjoint career-progression windows to immutable V4 library."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from refit_ufc335_research_heads import load
from audit_offseason_baseline_reproducibility import matrix,digest
from build_offseason_comprehensive_matrix import merge,KEY
from wshlx_ufc.career_progression_shadow import build,synthetic,FIELDS
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def main():
    p=argparse.ArgumentParser()
    for k in ("dataset","matrix","output"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    cfg=ROOT/"research/config/2027_comprehensive_career_progression_block_v1.json";reg=read(cfg)
    receipt=read(ROOT/reg["source_receipt"]);m=read(a.matrix/"manifest.json")
    for k,v in receipt["report"].items():assert m[k]==v,k
    for k,v in m["files"].items():assert sha(a.matrix/k)==v
    t,_=load(a.dataset,m["dataset_manifest_sha256"])
    assert synthetic()
    g,coverage,duplicates,nonstandard_formats=build(t)
    assert coverage['measured_bouts']>0 and coverage['rated_bouts']==coverage['measured_bouts']+coverage.get('unmeasured_bouts',0)
    f=pd.read_csv(a.matrix/"features.csv",parse_dates=["date"],float_precision="round_trip")
    labels=pd.read_csv(a.matrix/"labels.csv",parse_dates=["date"])
    pd.testing.assert_frame_equal(f[KEY],labels[KEY]);prior=sum(m["blocks"].values(),[])
    assert digest(matrix(f,prior))==m["feature_matrix_sha256"]
    z=merge(f,g);assert digest(matrix(z,prior))==m["feature_matrix_sha256"]
    fields=[k for k in g if k not in KEY];assert len(fields)==110 and len(z)==17196
    assert not np.isinf(matrix(z,fields)).any()
    for k in FIELDS:
        np.testing.assert_allclose(z["cp_"+k].to_numpy()[::2],z["cp_opp_"+k].to_numpy()[1::2],equal_nan=True)
    pd.testing.assert_frame_equal(z[KEY],labels[KEY])
    test=z[z.date.dt.year>=2022];dev=z[z.date.dt.year<2022]
    groups={}
    for name,frame in [("all_evaluation",test)]+[(str(y),test[test.date.dt.year==y]) for y in range(2022,2027)]:
        both_recent=(frame.cp_recent_measured_bouts>0)&(frame.cp_opp_recent_measured_bouts>0)
        both_earlier=(frame.cp_earlier_measured_bouts>0)&(frame.cp_opp_earlier_measured_bouts>0)
        groups[name]=dict(fights=len(frame)//2,both_recent_measured=int(both_recent.sum()//2),both_earlier_measured=int(both_earlier.sum()//2),both_windows_both_fighters=int((both_recent&both_earlier).sum()//2))
    groups["evaluation_nonmissing"]={k:int(test[k].notna().sum()) for k in fields}
    z.to_csv(a.output/"features.csv",index=False,float_format="%.17g")
    labels.to_csv(a.output/"labels.csv",index=False)
    report=dict(schema="WSHLX_COMPREHENSIVE_CAREER_PROGRESSION_MATRIX_RESULT",config_sha256=sha(cfg),dataset_manifest_sha256=m["dataset_manifest_sha256"],prior_matrix_sha256=m["feature_matrix_sha256"],feature_matrix_sha256=digest(matrix(z,prior+fields)),blocks={**m["blocks"],"career_progression":fields},features=len(prior)+len(fields),fights=len(z)//2,rows=len(z),development_fights=len(dev)//2,evaluation_fights=len(test)//2,coverage=coverage,duplicate_source_round_keys=duplicates,nonstandard_formats=nonstandard_formats,groups=groups,synthetic_tests_passed=True,files={k:sha(a.output/k) for k in ("features.csv","labels.csv")},model_fit=False,production_migrated=False,prospective_credit=0,limits=reg["limits"])
    with (a.output/"manifest.json").open("x") as h:json.dump(report,h,indent=2,allow_nan=False)
    print("CAREER_PROGRESSION_MATRIX",json.dumps({k:v for k,v in report.items() if k!="blocks"},allow_nan=False))
if __name__=="__main__":main()
