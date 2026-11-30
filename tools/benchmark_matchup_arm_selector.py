"""Compare existing independent method arms on matched OOF fights.
No new model fitting or future forecasts. Select group-specific arm using
previous years' exact hits with shrinkage to global historical performance.
Previously inspected development years; not fresh prospective validation.
"""
from pathlib import Path
from collections import defaultdict
import hashlib,json,csv
import numpy as np
from wshlx_ufc.historical_feature_matrix import load_matrix
from wshlx_ufc.method_ensemble_v12 import group
from wshlx_ufc.finish_v1_research import score_six,aggregate,METHODS
from benchmark_winner_recent_form_v3 import event_paired_diff
ROOT=Path(__file__).resolve().parents[1]
NAMES=("regional_v5_fixed54","regional_bilateral70","round86","regional_round118","adjusted_full163","hierarchical_adjusted163")
KEYS=("A_KO","A_SUB","A_DEC","B_KO","B_SUB","B_DEC")
COUNTS={"2024":511,"2025":513,"2026":488}
BASE=NAMES[0]
def load():
    src=Path(".research_cache/v11")
    mf=list(src.rglob("opponent_v11_results.json"));fc=list(src.rglob("opponent_v11_paired_forecasts.csv"))
    assert len(mf)==len(fc)==1
    meta=json.loads(mf[0].read_bytes())
    digest=hashlib.sha256(fc[0].read_bytes()).hexdigest()
    assert digest==meta["forecast_sha256"] and meta["adjustment_audit"]["raw_missing_values_not_filled"]
    features,labels,manifest=load_matrix()
    assert manifest["source_stats_sha256"]==meta["source_sha256"]
    f={x["bout_id"]:x for x in features};y={x["bout_id"]:x for x in labels}
    paired=defaultdict(dict)
    with fc[0].open() as fp:
        for r in csv.DictReader(fp):
            name=r["model"];b=r["bout_id"]
            if name not in NAMES:continue
            assert name not in paired[b]
            paired[b][name]=r
    cohort=defaultdict(list)
    for b,rs in paired.items():
        assert set(rs)==set(NAMES)
        z=f[b];truth=y[b];date=z["event_date"]
        assert truth["result_status"]=="DECISIVE"
        side=0 if int(truth["label_a_win"]) else 1
        p=float(rs[BASE]["p_a"]);scores={}
        for name,r in rs.items():
            assert r["event_date"]==date and r["event"]==z["event"] and abs(float(r["p_a"])-p)<1e-12 and r["true_method"]==truth["label_method"]
            q=np.array([float(r[k]) for k in KEYS])
            assert np.isfinite(q).all() and (q>=0).all() and np.allclose(q.reshape(2,3).sum(1),[p,1-p],atol=1e-8,rtol=0)
            scores[name]={**score_six(q,side,truth["label_method"],p_a=p),"event_date":date,"event":z["event"],"bout_id":b}
        cohort[date[:4]].append(dict(bout_id=b,date=date,event=z["event"],group=group(z),scores=scores))
    assert {k:len(v) for k,v in cohort.items()}==COUNTS
    return cohort,digest
def choose(rows,prior):
    # Fixed 100-bout shrinkage; group must have >=80 earlier fights.
    if len(rows)<80:return max(NAMES,key=lambda n:(prior[n],-NAMES.index(n)))
    return max(NAMES,key=lambda n:((sum(r["scores"][n]["exact"] for r in rows)+100*prior[n])/(len(rows)+100),-NAMES.index(n)))
def summary(rows):
    return {n:aggregate([r["scores"][n] for r in rows]) for n in NAMES}
def compact(s):
    return dict(n=s["fights"],exact=s["exact_hits"],winner=s["winner_hits"],log_loss=s["six_log_loss"],sub_exact=s["methods"]["SUB"]["exact_hits"])
def main():
    cohort,digest=load()
    result=dict(schema="WSHLX_MATCHUP_ARM_SELECTOR_OOF_V1",research_only=True,prospective_count=0,source_run=45494717295,source_forecast_sha256=digest,group_rule="v12 pre-fight history and grappling activity proxies",shrinkage_prior_n=100,min_group_train=80,years={})
    for yr in ("2025","2026"):
        train=[r for k,v in cohort.items() if k<yr for r in v];test=cohort[yr]
        assert max(r["date"] for r in train)<min(r["date"] for r in test)
        prior={n:np.mean([r["scores"][n]["exact"] for r in train]) for n in NAMES}
        global_arm=choose([],prior)
        selected={g:choose([r for r in train if r["group"]==g],prior) for g in sorted({r["group"] for r in train+test})}
        a=[r["scores"][selected[r["group"]]] for r in test];b=[r["scores"][BASE] for r in test]
        glob=[r["scores"][global_arm] for r in test]
        grouped={}
        for g in selected:
            tt=[r for r in test if r["group"]==g]
            if not tt:continue
            grouped[g]=dict(n=len(tt),training_n=sum(r["group"]==g for r in train),selected_arm=selected[g],models={n:compact(s) for n,s in summary(tt).items()},selector=compact(aggregate([r["scores"][selected[g]] for r in tt])))
        d=dict(train_n=len(train),test_n=len(test),global_arm=global_arm,group_arms=selected,baseline=compact(aggregate(b)),global_selector=compact(aggregate(glob)),group_selector=compact(aggregate(a)),all_arms={n:compact(s) for n,s in summary(test).items()},groups=grouped,paired_vs_v5={m:event_paired_diff(a,b,m) for m in ("exact","six_log_loss")},oracle_any_exact=sum(any(r["scores"][n]["exact"] for n in NAMES) for r in test))
        result["years"][yr]=d
        print("ARM_SELECTOR_RESULT",yr,json.dumps(d,allow_nan=False))
    with Path("matchup_arm_selector_report.json").open("x") as fp:json.dump(result,fp,indent=2,allow_nan=False)
if __name__=="__main__":main()
