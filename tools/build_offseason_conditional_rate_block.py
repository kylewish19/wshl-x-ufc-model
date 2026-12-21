"""Build audited conditional-rate arrays aligned to immutable V4 feature rows.
Training as-of and frozen-year evaluation arrays intentionally separate.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from refit_ufc335_research_heads import load
from audit_offseason_baseline_reproducibility import matrix,digest,order
from build_offseason_comprehensive_matrix import KEY
from wshlx_ufc.historical_strict_day_shadow import build_strict_day_perspective_rows
from wshlx_ufc.conditional_rate_shadow import buckets,states,encoded,synthetic,FIELDS,STATES
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser()
    for k in ("dataset","matrix","output"):ap.add_argument("--"+k,type=Path,required=True)
    a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    cfg=ROOT/"research/config/2027_comprehensive_conditional_rate_block_v1.json";reg=read(cfg)
    receipt=read(ROOT/reg["matrix_receipt"]);m=read(a.matrix/"manifest.json")
    for k,v in receipt["report"].items():assert m[k]==v,k
    for k,v in m["files"].items():assert sha(a.matrix/k)==v
    t,_=load(a.dataset,m["dataset_manifest_sha256"])
    assert synthetic()
    f=build_strict_day_perspective_rows(t["events"],t["results"],t["stats"],t["fighters"])
    f=order(f[(f.date.dt.year>=2001)&f.fight_method.isin(("KO_TKO","SUB","DEC"))])
    x=pd.read_csv(a.matrix/"features.csv",parse_dates=["date"],float_precision="round_trip")
    labels=pd.read_csv(a.matrix/"labels.csv",parse_dates=["date"])
    pd.testing.assert_frame_equal(f[KEY+["event","opponent","win","fight_method"]],labels)
    pd.testing.assert_frame_equal(x[KEY],labels[KEY])
    assert digest(matrix(x,sum(m["blocks"].values(),[])))==m["feature_matrix_sha256"]
    assert digest(matrix(f,m["blocks"]["core_numeric"]))==digest(matrix(x,m["blocks"]["core_numeric"]))
    b=buckets(f);y=states(f)
    assert len(f)==17196 and len(b.columns)==57
    assert np.array_equal(f.fight_id.to_numpy()[::2],f.fight_id.to_numpy()[1::2])
    assert np.array_equal((y[::2]+3)%6,y[1::2])
    tr,te,ix=encoded(b,y,f.date)
    assert tr.shape==(17196,456) and te.shape==(5140,456)
    assert np.array_equal(ix,np.flatnonzero(f.date.dt.year.to_numpy()>=2022))
    cols=["cr_"+k+"_"+v for k in b for v in FIELDS]
    assert len(set(cols))==456
    # Full-year outcome perturbation must not affect that year's frozen rates.
    # Use the first fold for a dataset-wide test; later years may legitimately change.
    perm=y.copy();mask=f.date.dt.year.to_numpy()==2022;perm[mask]=(perm[mask]+3)%6
    tr2,te2,ix2=encoded(b,perm,f.date,years=(2022,))
    np.testing.assert_array_equal(tr[f.date.dt.year.to_numpy()<2022],tr2[f.date.dt.year.to_numpy()<2022])
    np.testing.assert_array_equal(te[:len(ix2)],te2)
    np.savez_compressed(a.output/"conditional_rates.npz",training_asof=tr,frozen_evaluation=te,evaluation_indices=ix)
    labels[KEY].to_csv(a.output/"keys.csv",index=False)
    fold={}
    for yr in range(2022,2027):
        q=f.date.dt.year.to_numpy();u=q<yr;v=q[ix]==yr
        z=te[v].reshape(int(v.sum()),57,8)
        fold[str(yr)]=dict(train_fights=int(u.sum()//2),test_fights=int(v.sum()//2),training_asof_sha256=digest(tr[u]),frozen_test_sha256=digest(te[v]),mean_missing_bucket=float(z[:,:,7].mean()),mean_unseen_or_missing_bucket=float((z[:,:,6]==0).mean()))
    report=dict(schema="WSHLX_CONDITIONAL_RATE_BLOCK_RESULT_V1",config_sha256=sha(cfg),dataset_manifest_sha256=m["dataset_manifest_sha256"],prior_matrix_sha256=m["feature_matrix_sha256"],prior_labels_sha256=m["files"]["labels.csv"],fights=len(f)//2,rows=len(f),evaluation_rows=len(te),feature_count=len(cols),combined_library_inputs=m["features"]+len(cols),columns=cols,states=STATES,folds=fold,training_asof_sha256=digest(tr),frozen_evaluation_sha256=digest(te),files={k:sha(a.output/k) for k in ("conditional_rates.npz","keys.csv")},synthetic_tests_passed=True,full_2022_outcome_perturbation_passed=True,model_fit=False,production_migrated=False,prospective_credit=0,limits=reg["limits"])
    with (a.output/"manifest.json").open("x") as h:json.dump(report,h,indent=2,allow_nan=False)
    print("CONDITIONAL_RATE_BLOCK",json.dumps({k:v for k,v in report.items() if k!="columns"},allow_nan=False))
if __name__=="__main__":main()
