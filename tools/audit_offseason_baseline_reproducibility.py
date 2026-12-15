"""Reproduce the common 95-feature baseline independently of feature joins.
Research only. Preserve immutable per-fight baseline forecasts for later ablations.
"""
import argparse,hashlib,json,platform
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits,threadpool_info
from refit_ufc335_research_heads import load
from wshlx_ufc.historical_strict_day_shadow import build_strict_day_perspective_rows
from wshlx_ufc.historical_data import METRICS
from wshlx_ufc.opponent_grappling_shadow import build as grappling
from audit_offseason_kd_head_exposure import build as kd
from benchmark_offseason_grappling_count_ablation import fit,predict,scores,METHODS,KEY
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def matrix(f,cols):
    a=np.array(f[cols].to_numpy(dtype=np.float64),dtype="<f8",order="C",copy=True)
    a[np.isnan(a)]=np.nan
    return a
def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def order(f):return f.sort_values(["date","fight_id","fighter"],kind="stable").reset_index(drop=True)
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--dataset",type=Path,required=True);ap.add_argument("--output",type=Path,required=True);a=ap.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    receipt=json.loads((ROOT/"reports/model_health/2026-12-15_UFC335_REFERENCE_HEADS_VERIFIED.json").read_text())
    t,_=load(a.dataset,receipt["dataset_manifest_sha256"])
    f=build_strict_day_perspective_rows(t["events"],t["results"],t["stats"],t["fighters"])
    f=order(f[(f.date.dt.year>=2001)&f.fight_method.isin(METHODS)])
    cols=[k for m in METRICS for k in (m,"opp_"+m,m+"_diff")]+["sig_str_diff","sig_str_diff_diff","scheduled_rounds","title_fight","rematch_number"]
    assert len(f)==17196 and len(cols)==95
    assert not f.duplicated(KEY).any() and (f.groupby("fight_id").win.sum()==1).all()
    gr,_=grappling(t["events"],t["results"],t["stats"])
    k,_=kd(t)
    k=k.rename(columns={c:'kdexp_'+c for c in k if c not in KEY})
    assert not (set(f)&set(k)-set(KEY)), 'Non-key column collision'
    # Different joins, and input permutations, must preserve identical baseline arrays.
    variants={"direct":f,"grappling_join":order(f.merge(gr,on=KEY,how="outer",validate="one_to_one")),
        "kd_join":order(f.merge(k,on=KEY,how="outer",validate="one_to_one")),
        "reversed_join":order(f.iloc[::-1].merge(gr.iloc[::-1],on=KEY,how="outer",validate="one_to_one"))}
    keys=f[KEY+["win","fight_method"]]
    hashes={}
    for name,z in variants.items():
        pd.testing.assert_frame_equal(keys,z[KEY+["win","fight_method"]],check_dtype=True)
        hashes[name]=digest(matrix(z,cols))
    assert len(set(hashes.values()))==1,hashes
    forecasts=[];folds={}
    with threadpool_limits(limits=1):
        for year in range(2022,2027):
            train=f[f.date.dt.year<year];test=f[f.date.dt.year==year]
            assert train.date.max()<test.date.min()
            assert np.array_equal(test.fight_id.to_numpy()[::2],test.fight_id.to_numpy()[1::2])
            win=train[train.win==1]
            y=((1-test.win.to_numpy()[::2])*3+np.array([METHODS.index(v) for v in test.fight_method.to_numpy()[::2]])).astype(int)
            def run(z):
                tr=z[z.date.dt.year<year];te=z[z.date.dt.year==year];w=tr[tr.win==1]
                # Force stable float64 C-order arrays for all estimators.
                W=fit(matrix(tr,cols),tr.win.to_numpy());M=fit(matrix(w,cols),w.fight_method.to_numpy())
                wp=predict(W,matrix(te,cols),[0,1])[:,1].reshape(-1,2)
                p=(wp[:,0]+1-wp[:,1])/2
                m=predict(M,matrix(te,cols),list(METHODS)).reshape(-1,2,3)
                q=np.c_[p[:,None]*m[:,0],(1-p[:,None])*m[:,1]]
                return p,q
            p,q=run(variants["direct"]);p2,q2=run(variants["kd_join"])
            assert np.array_equal(p,p2) and np.array_equal(q,q2),f"Nonreproducible {year}"
            assert np.allclose(q.sum(1),1) and np.allclose(q[:,:3].sum(1),p)
            z=test.iloc[::2][["fight_id","date","event","fighter","opponent"]].copy()
            z["actual_joint_class"]=y;z["p_a"]=p
            for i,n in enumerate(("A_KO","A_SUB","A_DEC","B_KO","B_SUB","B_DEC")):z[n]=q[:,i]
            forecasts.append(z)
            folds[str(year)]=dict(train_n=len(train)//2,test_n=len(y),train_sha256=digest(matrix(train,cols)),method_train_sha256=digest(matrix(win,cols)),test_sha256=digest(matrix(test,cols)),probability_sha256=digest(np.c_[p,q]),metrics=scores(y,p,q)[0])
    allf=pd.concat(forecasts,ignore_index=True)
    assert len(allf)==2570 and not allf.fight_id.duplicated().any()
    path=a.output/"baseline_forecasts.csv";allf.to_csv(path,index=False,float_format="%.17g")
    y=allf.actual_joint_class.to_numpy(int);p=allf.p_a.to_numpy();q=allf[["A_KO","A_SUB","A_DEC","B_KO","B_SUB","B_DEC"]].to_numpy()
    report=dict(schema="WSHLX_OFFSEASON_CANONICAL_BASELINE_V1",dataset_manifest_sha256=receipt["dataset_manifest_sha256"],input_hashes=hashes,features=cols,folds=folds,summary=scores(y,p,q)[0],forecast_sha256=sha(path),repeat_exact_probability_match=True,software=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,threadpools=threadpool_info()),production_migrated=False,prospective_credit=0,limits="Within-environment reproducibility; historical cohort previously examined; original discrepancy not proven resolved across environments. This is a fixed linear research comparator, not operational Reference or Historical.")
    with (a.output/"manifest.json").open("x") as h:json.dump(report,h,indent=2,allow_nan=False)
    print("OFFSEASON_CANONICAL_BASELINE",json.dumps({k:v for k,v in report.items() if k not in ("folds","features")},allow_nan=False))
if __name__=="__main__":main()
