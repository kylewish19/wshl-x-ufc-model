"""Descriptive SUB/KO discrimination audit of archived chronological OOF forecasts.

No fitting, no tuning, no selection change. Answers: when the winner is right, does the
conditional method distribution *rank* actual submissions above non-submissions (discrimination),
is it *calibrated* (mean predicted vs observed), and how often could SUB ever be the argmax?
Inputs are hash-checked against research/config/2027_conditional_matchup_residual_v1.json.
"""
import hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ENS, OUT = Path(sys.argv[1]), Path(sys.argv[2])
EXPECT = "d39f9ff31e8bc778032b13dfb888ff19d5def1a986c1d899cc288a7b6256b65e"
assert hashlib.sha256((ENS/"forecasts.csv").read_bytes()).hexdigest() == EXPECT
f = pd.read_csv(ENS/"forecasts.csv", parse_dates=["date"])
M = ["KO", "SUB", "DEC"]
CELLS = ["A_KO","A_SUB","A_DEC","B_KO","B_SUB","B_DEC"]


def auc(score, positive):
    """Mann-Whitney AUC with midranks for ties."""
    s, y = np.asarray(score, float), np.asarray(positive, bool)
    r = pd.Series(s).rank(method="average").to_numpy()
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1*(n1+1)/2) / (n1*n0)) if n1 and n0 else None


def audit(g):
    g = g.sort_values(["date","fight_id"]).reset_index(drop=True)
    j = g[CELLS].to_numpy(float)
    j = j / j.sum(1, keepdims=True)
    side = (g.p_a.to_numpy() < .5).astype(int)                  # archived winner-first rule
    true_side, true_m = g.actual_joint_class.to_numpy() // 3, g.actual_joint_class.to_numpy() % 3
    q = j.reshape(-1,2,3)[np.arange(len(g)), side]
    q = q / q.sum(1, keepdims=True)                              # conditional method | picked side
    ok = side == true_side
    qc, mc = q[ok], true_m[ok]
    rank = (-qc).argsort(1).argsort(1)[np.arange(len(qc)), mc]   # 0=first .. 2=last
    out = dict(fights=len(g), winner_correct=int(ok.sum()))
    for i, m in enumerate(M):
        pos = mc == i
        dec = pd.qcut(qc[:, i], 5, labels=False, duplicates="drop")
        out[m] = dict(
            actual_when_winner_right=int(pos.sum()),
            argmax_hits=int(((qc.argmax(1) == i) & pos).sum()),
            argmax_picks=int((qc.argmax(1) == i).sum()),
            ranked_first=int((rank[pos] == 0).sum()), ranked_second=int((rank[pos] == 1).sum()),
            ranked_last=int((rank[pos] == 2).sum()),
            auc_conditional=round(auc(qc[:, i], pos), 4),
            mean_predicted=round(float(qc[:, i].mean()), 4),
            observed_rate=round(float(pos.mean()), 4),
            max_predicted=round(float(qc[:, i].max()), 4),
            share_fights_where_largest=round(float((qc.argmax(1) == i).mean()), 4),
            quintiles=[dict(mean_pred=round(float(qc[dec == k, i].mean()), 4),
                            observed=round(float(pos[dec == k].mean()), 4), n=int((dec == k).sum()))
                       for k in sorted(set(dec))])
    return out


report = dict(schema="WSHLX_SUB_DISCRIMINATION_AUDIT_V1", source_sha256=EXPECT,
              scope="Descriptive. Archived rolling OOF. Conditional method given the archived winner-first side, "
                    "restricted to fights where that side won. No fitting, tuning or selection change.",
              cohorts={})
for label, lo in (("2024_26", "2024-01-01"), ("2025_26", "2025-01-01")):
    report["cohorts"][label] = {arm: audit(g[g.date >= lo]) for arm, g in f.groupby("arm")}
report["production_changes"] = False
report["prospective_credit"] = 0
OUT.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")

for label in report["cohorts"]:
    print(f"\n== {label}")
    print(f"{'arm':24s} {'n':>5s} {'winOK':>5s} | SUB n  AUC   pred  obs  last first picks | KO AUC  DEC AUC")
    for arm, r in sorted(report["cohorts"][label].items(), key=lambda kv: -kv[1]["SUB"]["auc_conditional"]):
        s = r["SUB"]
        print(f"{arm:24s} {r['fights']:5d} {r['winner_correct']:5d} | {s['actual_when_winner_right']:5d} "
              f"{s['auc_conditional']:.3f} {s['mean_predicted']:.3f} {s['observed_rate']:.3f} "
              f"{s['ranked_last']:4d} {s['ranked_first']:5d} {s['argmax_picks']:5d} | "
              f"{r['KO']['auc_conditional']:.3f}  {r['DEC']['auc_conditional']:.3f}")
