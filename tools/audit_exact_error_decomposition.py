"""Diagnostic only: decompose winner/method errors and model agreement.

Use archived chronological OOF predictions, fixed existing heads, no fit,
no new threshold tuning. Oracle rows are hindsight bounds, NEVER picks.
Previously examined 2022-26 period, not prospective validation.
"""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from wshlx_ufc.unified_ensemble import binary_logit_pool,multiclass_log_pool
ROOT=Path(__file__).resolve().parents[1]
PATH=ROOT/"data/unified/historical_oof/method_oof.csv"
KEYS=("A_KO","A_SUB","A_DEC","B_KO","B_SUB","B_DEC")
LABELS=("KO","SUB","DEC")
def fraction(k):
    return float(np.mean(k)) if len(k) else None
def metrics(y,pred):
    n=len(y);winner=pred//3==y//3;method=pred%3==y%3
    return dict(n=n,exact_hits=int((winner&method).sum()),exact_accuracy=fraction(winner&method),
        winner_accuracy=fraction(winner),method_accuracy=fraction(method),
        correct_winner_wrong_method=int((winner&~method).sum()),
        wrong_winner_correct_method=int((~winner&method).sum()),
        both_wrong=int((~winner&~method).sum()),
        method_accuracy_given_correct_winner=fraction(method[winner]))
def main():
    f=pd.read_csv(PATH)
    assert len(f)==7935 and not f.fight_key.duplicated().any()
    assert (pd.to_datetime(f.date).dt.year==f.year).all()
    f=f[f.year.between(2022,2026)].reset_index(drop=True)
    assert len(f)==2479
    y=f.actual_joint_class.to_numpy(int);assert np.isin(y,np.arange(6)).all()
    assert np.array_equal(y<3,f.actual_a_win.to_numpy()==1)
    p=[f[k+"_p_a"].to_numpy() for k in ("current","historical")]
    q=[f[[k+"_"+s for s in KEYS]].to_numpy() for k in ("current","historical")]
    p.append(binary_logit_pool(*p,.3));q.append(multiclass_log_pool(*q,.375))
    i=np.arange(len(f));pred=[];sides=[];methods=[];out={}
    for name,wp,j in zip(("current_style","historical","unified"),p,q,strict=True):
        assert np.isfinite(j).all() and np.allclose(j.sum(1),1) and (j>=0).all()
        assert np.isfinite(wp).all() and ((wp>=0)&(wp<=1)).all()
        side=(wp<.5).astype(int);own=j.reshape(-1,2,3)[i,side]
        m=own.argmax(1);pick=3*side+m
        pred.append(pick);sides.append(side);methods.append(m)
        oracle_method=j.reshape(-1,2,3)[i,y//3].argmax(1)
        out[name]=dict(own_head=metrics(y,pick),global_six_argmax=metrics(y,j.argmax(1)),
            oracle_true_winner_then_model_method_accuracy=fraction(oracle_method==y%3),
            oracle_true_method_then_model_winner_accuracy=fraction(side==y//3),
            joint_vs_winner_head_disagreement=int((j.argmax(1)//3!=side).sum()),
            by_actual_method={m:metrics(y[y%3==k],pick[y%3==k]) for k,m in enumerate(LABELS)})
    pred=np.stack(pred,1);sides=np.stack(sides,1);methods=np.stack(methods,1)
    allwinner=(sides==sides[:,:1]).all(1);allmethod=(methods==methods[:,:1]).all(1)
    agree=allwinner&allmethod
    # Unanimous and majority are fixed rules; never fill a missing consensus.
    count=(pred[:,:,None]==np.arange(6)).sum(1)
    majority=count.max(1)>=2
    consensus=count.argmax(1)
    hit=(pred==y[:,None])
    report=dict(schema="WSHLX_EXACT_ERROR_DECOMPOSITION_V1",research_only=True,prospective_count=0,
        source_sha256=hashlib.sha256(PATH.read_bytes()).hexdigest(),evaluation_years=list(range(2022,2027)),
        models=out,agreement={"unanimous_exact":metrics(y[agree],pred[agree,2]),
            "majority_exact":metrics(y[majority],consensus[majority]),
            "unanimous_winner_only_method_disagreement":metrics(y[allwinner&~allmethod],pred[allwinner&~allmethod,2]),
            "winner_disagreement":metrics(y[~allwinner],pred[~allwinner,2]),
            "no_exact_majority":metrics(y[~majority],pred[~majority,2])},
        oracle_panel={"at_least_one_exact":int(hit.any(1).sum()),"at_least_one_exact_rate":fraction(hit.any(1)),
            "no_model_exact":int((~hit.any(1)).sum()),"all_three_exact":int(hit.all(1).sum()),
            "warning":"Hindsight ceiling for choosing one of the three existing calls, not a usable forecast."})
    with Path("exact_error_decomposition_report.json").open("x") as fp:json.dump(report,fp,indent=2,allow_nan=False)
    print("EXACT_ERROR_DIAGNOSTIC",json.dumps(report,allow_nan=False))
if __name__=="__main__":main()
