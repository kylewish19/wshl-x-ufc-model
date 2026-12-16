"""Append direct opponent-quality features to immutable comprehensive V3 library."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from refit_ufc335_research_heads import load
from audit_offseason_baseline_reproducibility import matrix,digest
from build_offseason_comprehensive_matrix import merge,KEY
from wshlx_ufc.opponent_quality_shadow import records,build,synthetic,FIELDS
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def main():
    p=argparse.ArgumentParser()
    for k in ("dataset","matrix","output"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    cfg=ROOT/"research/config/2027_comprehensive_opponent_quality_matrix_v4.json";reg=read(cfg)
    receipt=read(ROOT/reg["previous_matrix"]);m=read(a.matrix/"manifest.json")
    for k,v in receipt["report"].items():assert m[k]==v,k
    for k,v in m["files"].items():assert sha(a.matrix/k)==v
    t,_=load(a.dataset,m["dataset_manifest_sha256"])
    assert synthetic()
    g,coverage,fighters=build(records(t))
    f=pd.read_csv(a.matrix/"features.csv",parse_dates=["date"],float_precision="round_trip")
    labels=pd.read_csv(a.matrix/"labels.csv",parse_dates=["date"])
    pd.testing.assert_frame_equal(f[KEY],labels[KEY]);prior=sum(m["blocks"].values(),[])
    assert digest(matrix(f,prior))==m["feature_matrix_sha256"]
    z=merge(f,g);assert digest(matrix(z,prior))==m["feature_matrix_sha256"]
    fields=[k for k in g if k not in KEY];assert len(fields)==45 and len(z)==17196
    assert not np.isinf(matrix(z,fields)).any()
    assert np.allclose(z.oq_elo.to_numpy()[::2],z.oq_opp_elo.to_numpy()[1::2])
    assert np.allclose(z.oq_elo_gap.to_numpy()[::2],-z.oq_elo_gap.to_numpy()[1::2])
    pd.testing.assert_frame_equal(z[KEY],labels[KEY])
    test=z[z.date.dt.year>=2022];dev=z[z.date.dt.year<2022]
    u=test.oq_rated_bouts>0;v=test.oq_opp_rated_bouts>0
    strong=test.oq_strong_opp_bouts>0;other=test.oq_opp_strong_opp_bouts>0
    groups=dict(both_prior_rated_fights=int((u&v).sum()//2),either_prior_rated_fights=int((u|v).sum()//2),both_strong_opponent_history=int((strong&other).sum()//2),either_strong_opponent_history=int((strong|other).sum()//2),evaluation_nonmissing={k:int(test[k].notna().sum()) for k in fields},elo_min=float(test.oq_elo.min()),elo_max=float(test.oq_elo.max()))
    z.to_csv(a.output/"features.csv",index=False,float_format="%.17g")
    labels.to_csv(a.output/"labels.csv",index=False)
    report=dict(schema="WSHLX_COMPREHENSIVE_OPPONENT_QUALITY_MATRIX_RESULT_V4",config_sha256=sha(cfg),dataset_manifest_sha256=m["dataset_manifest_sha256"],prior_matrix_sha256=m["feature_matrix_sha256"],feature_matrix_sha256=digest(matrix(z,prior+fields)),blocks={**m["blocks"],"opponent_quality":fields},features=len(prior)+len(fields),fights=len(z)//2,rows=len(z),development_fights=len(dev)//2,evaluation_fights=len(test)//2,coverage=coverage,fighters=fighters,groups=groups,synthetic_tests_passed=True,files={k:sha(a.output/k) for k in ("features.csv","labels.csv")},model_fit=False,production_migrated=False,prospective_credit=0,limits=reg["limits"])
    with (a.output/"manifest.json").open("x") as h:json.dump(report,h,indent=2,allow_nan=False)
    print("OPPONENT_QUALITY_MATRIX_V4",json.dumps({k:v for k,v in report.items() if k!="blocks"},allow_nan=False))
if __name__=="__main__":main()
