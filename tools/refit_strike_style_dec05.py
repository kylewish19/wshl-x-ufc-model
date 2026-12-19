"""Fixed Strike Style and matched linear refit on registered Dec5 history.
No upcoming card, prediction publication, or production changes.
"""
import argparse,hashlib,json
from datetime import date
from pathlib import Path
import joblib,numpy as np
from run_recovered_core_research import registration,load,require,REG,sha
from wshlx_ufc.prefight_finish_resistance import _load_records,build_from_records
from wshlx_ufc.historical_feature_matrix import build_matrix
from wshlx_ufc.finish_v1_research import method_features
from wshlx_ufc.round_method_v10 import read_rounds,build_round_history,features as round_features
from wshlx_ufc.timing_round_history_research import schedules,eligible,build
from wshlx_ufc.strike_position_style import parse_rows,build as style_build,N
from wshlx_ufc.factorized_joint_timing import fit as factor_fit
from wshlx_ufc.competing_risk_timing import mirror
from benchmark_strike_style_joint import extra_fit
def cases_from(root):
    r=registration();t,h=load(root,r["dataset_hashes"]["ufc_fight_stats.csv"]);require(h==r["dataset_hashes"],"Source drift")
    cutoff="2026-12-06"
    base=_load_records(root,date.fromisoformat(cutoff))
    snaps,audit=build_from_records(base,as_of_exclusive=cutoff)
    feats,labs=build_matrix(base,snaps);labels={l["bout_id"]:l for l in labs}
    style,sa=style_build(base,parse_rows(root/"ufc_fight_stats.csv"))
    sched=schedules(root);lookup,ta=build(base,sched)
    rd,ra=read_rounds(root);rl,rc=build_round_history(base,rd)
    rec={(r["date"].isoformat(),r["event"],*sorted((r["a"],r["b"]))):r for r in base}
    require(len(rec)==len(base)==len(feats),"Record identity drift")
    cases=[];excluded=[]
    for f in feats:
        l=labels[f["bout_id"]]
        if f["event_date"]<"2021-01-01" or l["result_status"]!="DECISIVE":continue
        k=(f["event_date"],f["event"],*sorted((f["fighter_a"],f["fighter_b"])))
        row=rec[k];s=sched.get(k[1:])
        if not eligible(row,s):excluded.append(f["bout_id"]);continue
        a,b,va,vb=lookup[k]
        if f["fighter_a"]==b:va,vb=vb,va
        elif f["fighter_a"]!=a:raise ValueError("Timing identity mismatch")
        u,v,za,zb=style[k]
        if f["fighter_a"]==v:za,zb=zb,za
        elif f["fighter_a"]!=u:raise ValueError("Style identity mismatch")
        x=np.r_[method_features(f,"a"),method_features(f,"b"),round_features(f,"a",rl),va,vb]
        z=np.r_[za,zb]
        require(x.shape==(158,) and z.shape==(2*N,) and np.isfinite(x).all() and np.isfinite(z).all() and np.array_equal(mirror(mirror(x)),x),"Feature vector")
        cases.append(dict(bout_id=f["bout_id"],date=f["event_date"],event=f["event"],x=x,z=z,scheduled=s,elapsed=row["elapsed_seconds"],method=row["method"],a_win=int(l["label_a_win"])))
    cases.sort(key=lambda x:(x["date"],x["bout_id"]))
    require(len({x["bout_id"] for x in cases})==len(cases) and all(x["date"]<cutoff for x in cases),"Training chronology")
    return cases,dict(history=audit,style=sa,timing=ta,rounds={**ra,**rc},excluded=excluded,source_hashes=h)
def main():
    p=argparse.ArgumentParser();p.add_argument("--dataset",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    rows,audit=cases_from(a.dataset)
    require(len(rows)>=2985 and max(x["date"] for x in rows)=="2026-12-05","Updated training coverage")
    baseline,priors=factor_fit(rows,.005);extended=extra_fit(rows)
    require(baseline[-1].n_features_in_==159 and extended[-1].n_features_in_==219,"Model dimensions")
    a.output.mkdir(parents=True,exist_ok=False)
    for name,m in (("linear_joint",baseline),("strike_style_joint",extended)):
        joblib.dump(m,a.output/(name+".joblib"),compress=3)
    with (a.output/"timing_priors.json").open("x") as f:json.dump({str(k):v.tolist() for k,v in priors.items()},f,allow_nan=False)
    # Persist exact features and labels for reproducibility, not a forecast.
    matrix=a.output/"training_matrix.npz"
    np.savez_compressed(matrix,x=np.stack([x["x"] for x in rows]),z=np.stack([x["z"] for x in rows]),bout_id=np.array([x["bout_id"] for x in rows]),date=np.array([x["date"] for x in rows]),method=np.array([x["method"] for x in rows]),a_win=np.array([x["a_win"] for x in rows]),scheduled=np.array([x["scheduled"] for x in rows]),elapsed=np.array([x["elapsed"] for x in rows]))
    import sklearn
    report=dict(schema="WSHLX_STRIKE_STYLE_DEC05_REFIT_V1",history_through="2026-12-05",registration_sha256=sha(REG),training_fights=len(rows),feature_dimensions={"linear_joint":159,"strike_style_joint":219},C=.005,sklearn_version=sklearn.__version__,numpy_version=np.__version__,by_year={y:sum(x["date"][:4]==y for x in rows) for y in sorted({x["date"][:4] for x in rows})},method_counts={m:sum(x["method"]==m for x in rows) for m in ("KO_TKO","SUB","DEC")},audit=audit,artifact_hashes={x.name:sha(x) for x in a.output.iterdir()},prospective_fights=0,actual_predictions=0,production_migrated=False,limits="Fixed refit on identity-corrected recovered source; not matched historical evaluation or independent validation. Same learner and fixed coefficient; no search. Training matrix contains past labels, not deployable predictions.")
    with (a.output/"manifest.json").open("x") as f:json.dump(report,f,indent=2,allow_nan=False)
    print("STRIKE_STYLE_REFIT",json.dumps({**report,"audit":{k:v for k,v in audit.items() if k!="excluded"},"excluded_count":len(audit["excluded"])},allow_nan=False))
if __name__=="__main__":main()
