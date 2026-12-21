"""Append division-specific history and interactions to immutable career matrix."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from refit_ufc335_research_heads import load
from audit_offseason_baseline_reproducibility import matrix,digest
from build_offseason_comprehensive_matrix import merge,KEY
from wshlx_ufc.division_history_shadow import build,synthetic,FIELDS,CLASSES,GAPS,interactions
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def main():
    p=argparse.ArgumentParser()
    for k in ("dataset","matrix","output"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    cfg=ROOT/"research/config/2027_comprehensive_division_block_v1.json";reg=read(cfg)
    receipt=read(ROOT/reg["source_receipt"]);m=read(a.matrix/"manifest.json")
    for k,v in receipt["report"].items():assert m[k]==v,k
    for k,v in m["files"].items():assert sha(a.matrix/k)==v
    t,_=load(a.dataset,m["dataset_manifest_sha256"])
    assert synthetic()
    g,coverage,class_counts,duplicates,unknown_classes=build(t)
    assert coverage['measured_bouts']>0 and coverage['rated_bouts']==coverage['measured_bouts']+coverage.get('unmeasured_bouts',0)
    f=pd.read_csv(a.matrix/"features.csv",parse_dates=["date"],float_precision="round_trip")
    labels=pd.read_csv(a.matrix/"labels.csv",parse_dates=["date"])
    pd.testing.assert_frame_equal(f[KEY],labels[KEY]);prior=sum(m["blocks"].values(),[])
    assert digest(matrix(f,prior))==m["feature_matrix_sha256"]
    z=merge(f,g);assert digest(matrix(z,prior))==m["feature_matrix_sha256"]
    extra=interactions(z);assert not set(extra)&set(z)
    z=pd.concat([z,extra],axis=1)
    fields=[k for k in g if k not in KEY]+list(extra);assert len(fields)==107 and len(z)==17196
    assert not np.isinf(matrix(z,fields)).any()
    for k in FIELDS:
        np.testing.assert_allclose(z["dv_"+k].to_numpy()[::2],z["dv_opp_"+k].to_numpy()[1::2],equal_nan=True)
    indicators=["dv_class_"+k for k in (*CLASSES,"unknown")]
    assert (z[indicators].sum(axis=1)==1).all()
    assert np.array_equal(z[indicators].to_numpy()[::2],z[indicators].to_numpy()[1::2])
    for k in CLASSES:
        active=z["dv_class_"+k]==1
        for gcol in GAPS:
            v=z["dv_x_"+k+"_"+gcol]
            assert (v[~active]==0).all()
            np.testing.assert_allclose(v[active],z.loc[active,gcol],equal_nan=True)
    assert sum(class_counts.values())==len(z)//2
    pd.testing.assert_frame_equal(z[KEY],labels[KEY])
    test=z[z.date.dt.year>=2022];dev=z[z.date.dt.year<2022]
    groups={}
    for name,frame in [("all_evaluation",test)]+[(str(y),test[test.date.dt.year==y]) for y in range(2022,2027)]:
        known=frame.dv_class_unknown==0
        both=(frame.dv_measured_bouts>0)&(frame.dv_opp_measured_bouts>0)
        either=(frame.dv_measured_bouts>0)|(frame.dv_opp_measured_bouts>0)
        moved=(frame.dv_last_division_same==0)|(frame.dv_opp_last_division_same==0)
        groups[name]=dict(fights=len(frame)//2,recognized_division=int(known.sum()//2),both_same_division_measured=int(both.sum()//2),either_same_division_measured=int(either.sum()//2),either_last_known_division_different=int(moved.sum()//2),class_counts={k:int(frame["dv_class_"+k].sum()//2) for k in (*CLASSES,"unknown")})
    groups["evaluation_nonmissing"]={k:int(test[k].notna().sum()) for k in fields}
    z.to_csv(a.output/"features.csv",index=False,float_format="%.17g")
    labels.to_csv(a.output/"labels.csv",index=False)
    report=dict(schema="WSHLX_COMPREHENSIVE_DIVISION_MATRIX_RESULT",config_sha256=sha(cfg),dataset_manifest_sha256=m["dataset_manifest_sha256"],prior_matrix_sha256=m["feature_matrix_sha256"],feature_matrix_sha256=digest(matrix(z,prior+fields)),blocks={**m["blocks"],"division_history":fields},features=len(prior)+len(fields),fights=len(z)//2,rows=len(z),development_fights=len(dev)//2,evaluation_fights=len(test)//2,coverage=coverage,duplicate_source_round_keys=duplicates,unknown_classes=unknown_classes,class_counts=class_counts,groups=groups,synthetic_tests_passed=True,files={k:sha(a.output/k) for k in ("features.csv","labels.csv")},model_fit=False,production_migrated=False,prospective_credit=0,limits=reg["limits"])
    with (a.output/"manifest.json").open("x") as h:json.dump(report,h,indent=2,allow_nan=False)
    print("DIVISION_HISTORY_MATRIX",json.dumps({k:v for k,v in report.items() if k!="blocks"},allow_nan=False))
if __name__=="__main__":main()
