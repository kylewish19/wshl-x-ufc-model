"""Research-only exact-state unanimity and method-stratified abstention.
Distinct from ranking a fixed Unified pick using agreement on its chosen side.
Each native model chooses its OWN winner and method; require identical six-state
calls, then qualify each method only by earlier event-cluster reliability.
Previously inspected OOF population; no independent validation or price gate.
"""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from wshlx_ufc.unified_ensemble import binary_logit_pool,multiclass_log_pool

ROOT=Path(__file__).resolve().parents[1]
PATH=ROOT/"data/unified/historical_oof/method_oof.csv"
KEYS=("A_KO","A_SUB","A_DEC","B_KO","B_SUB","B_DEC")
METHODS=("KO","SUB","DEC")

def require(ok,msg):
    if not ok: raise ValueError(msg)

def cluster_lower(f):
    # Resample whole dated events, maintaining within-card dependence.
    ev=f.groupby(["date","event"]).hit.agg(["sum","count"]).to_numpy()
    if len(ev)<20 or len(f)<30: return None
    rng=np.random.default_rng(20261208)
    idx=rng.integers(0,len(ev),size=(10000,len(ev)))
    sampled=ev[idx].sum(axis=1)
    return float(np.quantile(sampled[:,0]/sampled[:,1],.05))

def summary(f):
    return dict(n=len(f),hits=int(f.hit.sum()),accuracy=float(f.hit.mean()) if len(f) else None,
                events=int(f.groupby(["date","event"]).ngroups),cluster_lower_95=cluster_lower(f))

def card_policy(f,allow):
    cards=[g for _,g in f.groupby(["date","event"]) if 11<=len(g)<=14]
    chosen=[g.loc[allow.loc[g.index]].sort_values(["min_joint","fight_key"],ascending=[False,True]).head(5) for g in cards]
    nonempty=[g for g in chosen if len(g)]
    n=sum(len(g) for g in chosen);h=int(sum(g.hit.sum() for g in chosen))
    multi=[g for g in chosen if len(g)>=2]
    return dict(cards=len(cards),picks=n,hits=h,accuracy=h/n if n else None,
                selection_sizes={str(k):sum(len(g)==k for g in chosen) for k in range(6)},
                cards_with_two_to_five=len(multi),perfect_two_to_five_cards=sum(bool(g.hit.all()) for g in multi),
                perfect_nonempty_cards=sum(bool(g.hit.all()) for g in nonempty))

def main():
    f=pd.read_csv(PATH)
    require(len(f)==7935 and not f.fight_key.duplicated().any(),"Source population drift")
    require((pd.to_datetime(f.date).dt.year==f.year).all(),"Date mismatch")
    y=f.actual_joint_class.to_numpy(int)
    require(np.isin(y,np.arange(6)).all(),"Invalid outcome")
    p=[f[k+"_p_a"].to_numpy(float) for k in ("current","historical")]
    j=[f[[k+"_"+s for s in KEYS]].to_numpy(float) for k in ("current","historical")]
    p.append(binary_logit_pool(*p,.3));j.append(multiclass_log_pool(*j,.375))
    require(all(np.isfinite(q).all() and (q>=0).all() and np.allclose(q.sum(1),1) for q in j),"Invalid joint")
    require(all(np.isfinite(v).all() and ((v>=0)&(v<=1)).all() for v in p),"Invalid winner probability")
    i=np.arange(len(f));sides=[(v<.5).astype(int) for v in p]
    calls=[s*3+q.reshape(-1,2,3)[i,s].argmax(1) for s,q in zip(sides,j)]
    # Unified is derived from two heads, not independent evidence.
    f["unanimous"]=(calls[0]==calls[1])&(calls[1]==calls[2])
    f["winner_agree"]=(sides[0]==sides[1])&(sides[1]==sides[2])
    f["method"]=[METHODS[k%3] for k in calls[2]]
    f["hit"]=(calls[2]==y).astype(int)
    f["min_joint"]=np.min([q[i,calls[2]] for q in j],axis=0)
    # Do not optimize thresholds on target years; fixed earlier two-year calibration.
    cal=f[f.year.between(2020,2021)].copy()
    test=f[f.year.between(2022,2026)].copy()
    require(len(test)==2479,"Test population drift")
    cal_groups={m:summary(cal[cal.unanimous&(cal.method==m)]) for m in METHODS}
    eligible=[m for m,r in cal_groups.items() if r["cluster_lower_95"] is not None and r["cluster_lower_95"]>=.60]
    def evaluate(t):
        return dict(all=summary(t),winner_only_agree=summary(t[t.winner_agree&~t.unanimous]),
            exact_unanimity=summary(t[t.unanimous]),winner_disagree=summary(t[~t.winner_agree]),
            unanimous_by_method={m:summary(t[t.unanimous&(t.method==m)]) for m in METHODS},
            diagnostic_unanimity_cards=card_policy(t,t.unanimous),
            strict_calibrated_cards=card_policy(t,t.unanimous&t.method.isin(eligible)))
    out=dict(schema="WSHLX_EXACT_UNANIMITY_METHOD_GATE_V1",research_only=True,prospective_credit=0,
        no_new_training=True,no_prices=True,no_model_promoted=True,source_sha256=hashlib.sha256(PATH.read_bytes()).hexdigest(),
        calibration_years=[2020,2021],test_years=list(range(2022,2027)),
        fixed_rule="Own winner+method unanimity across native current-style, historical and derived Unified; per-method earlier calibration >=30 bouts and >=20 events and one-sided 95% event-bootstrap lower bound >=60%; maximum five per card ranked by minimum joint probability; never force picks.",
        calibration=cal_groups,qualified_methods=eligible,calibration_diagnostic=evaluate(cal),test=evaluate(test),
        yearly={str(yr):evaluate(test[test.year==yr]) for yr in range(2022,2027)},
        limitations="Previously examined historical sample; bootstrap diagnostic, not guarantee or independent validation; three views correlated; method-stratum gate calibrates uncapped unanimous population, capped selection evaluated separately; no bet qualification.")
    print("SELECTIVE_EXACT",json.dumps({k:v for k,v in out.items() if k!="yearly"},allow_nan=False))
    with Path("selective_exact_unanimity.json").open("x") as fp:json.dump(out,fp,indent=2,allow_nan=False)
if __name__=="__main__":main()
