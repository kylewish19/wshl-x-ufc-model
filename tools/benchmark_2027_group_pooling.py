"""Registered retrospective conditional method offsets by division and format."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from benchmark_2027_conditional_matchup import data, score
from benchmark_offseason_grappling_count_ablation import paired_ci
from benchmark_offseason_nested_architecture import JOINT, ROOT, read, sha


def groups(frame, train, arm):
    # Build vocabulary only from the training partition. Unknown divisions have no offset.
    design = {"pooled": np.ones(len(frame))}
    for field, name in (("division", "division"), ("scheduled_rounds", "format")):
        if arm in (name, "additive"):
            for value in sorted(frame.loc[train, field].unique()):
                if value != "dv_class_unknown":
                    design[f"{name}_{value}"] = (frame[field] == value).to_numpy(float)
    return list(design), np.column_stack(list(design.values()))


def estimate(x, log_base, y):
    # Fixed Gaussian shrinkage on symmetric three-class offsets, no reference category.
    precision = np.full((x.shape[1], 1), 1 / .20**2)
    precision[0] = 1 / .25**2
    truth = np.eye(3)[y]

    def objective(flat):
        beta = flat.reshape(-1, 3)
        logits = log_base + x @ beta
        loss = (logsumexp(logits, axis=1) - (truth * logits).sum(1)).sum()
        grad = x.T @ (softmax(logits, axis=1) - truth) + precision * beta
        return loss + .5 * np.sum(precision * beta**2), grad.ravel()

    fit = minimize(objective, np.zeros(x.shape[1]*3), jac=True, method="L-BFGS-B",
                   options={"ftol": 1e-13, "maxiter": 1000})
    assert fit.success, fit.message
    return fit.x.reshape(-1, 3)


def compare(frame, base, arm):
    r, ref = base
    s, hit = arm
    gain = s["accuracy"] - r["accuracy"]
    ci = paired_ci(frame, hit-ref)
    flags = dict(exact_gain=gain >= .01, paired_lower=ci[0] > 0,
                 logloss=s["logloss"] <= r["logloss"], brier=s["brier"] <= r["brier"],
                 winner=s["winner_hits"] >= r["winner_hits"] - .01*len(frame),
                 winner_logloss=s["winner_logloss"] <= r["winner_logloss"]+.005,
                 sub_recall=s["methods"]["SUB"]["exact_recall"] >= r["methods"]["SUB"]["exact_recall"]-.01,
                 dc=s["dc_hits"] >= r["dc_hits"] - .01*len(frame))
    return dict(gain=gain, ci=ci, checks=flags, passed=all(flags.values()))


def study(ensemble, matrix, output):
    cfg_path = ROOT/"research/config/2027_conditional_group_pooling_v1.json"
    cfg = read(cfg_path)
    columns = read(ROOT/"research/config/2027_conditional_matchup_residual_v1.json")
    f, _ = data(ensemble, matrix, columns)
    f["year"] = f.date.dt.year
    y = f.actual_joint_class.to_numpy(int)
    p, q = f.p_a.to_numpy(float), f[JOINT].to_numpy(float)
    sides = np.c_[p, 1-p]
    assert (q > 0).all() and f.year.value_counts().to_dict() == {2024:511, 2025:513, 2026:538}
    assert set(f.scheduled_rounds) == {3, 5}
    cond = q.reshape(-1, 2, 3)/sides[:, :, None]
    np.testing.assert_allclose(cond.sum(2), 1, rtol=0, atol=1e-10)
    log_m = np.log(cond)
    test = (f.year >= 2025).to_numpy()
    cohort = f.loc[test].reset_index(drop=True)
    results, parameters, forecasts = {}, {}, []
    for arm in cfg["arms"]:
        pred = q.copy()
        parameters[arm] = {}
        if arm != "unchanged":
            for year in (2025, 2026):
                tr, te = (f.year < year).to_numpy(), (f.year == year).to_numpy()
                assert f.date[tr].max() < f.date[te].min()
                names, x = groups(f, tr, arm)
                beta = estimate(x[tr], log_m[np.flatnonzero(tr), y[tr]//3], y[tr]%3)
                offset = (x[te] @ beta)[:, None, :]
                def apply(m, s):
                    return softmax(m + offset, axis=2)*s[:, :, None]
                joint = apply(log_m[te], sides[te])
                flip = apply(log_m[te, ::-1], sides[te, ::-1])
                np.testing.assert_allclose(joint, flip[:, ::-1], rtol=0, atol=1e-12)
                np.testing.assert_allclose(joint.sum(2), sides[te], rtol=0, atol=1e-12)
                pred[te] = joint.reshape(-1, 6)
                parameters[arm][str(year)] = dict(train=int(tr.sum()), test=int(te.sum()),
                    latest_train=str(f.date[tr].max().date()), first_test=str(f.date[te].min().date()),
                    offsets=dict(zip(names, beta.tolist(), strict=True)))
        results[arm] = score(cohort, y[test], p[test], pred[test])
        z = cohort[["fight_id","date","event","fighter","opponent","actual_joint_class",
                    "p_a","division","scheduled_rounds","sparse"]].copy()
        z["arm"] = arm
        z[JOINT] = pred[test]
        forecasts.append(z)
    base = results["unchanged"][0]
    assert (base["n"],base["exact_hits"],base["winner_hits"],base["dc_hits"],
            base["methods"]["SUB"]["exact_hits"]) == (1051,384,696,606,16)
    comparisons = {b: {arm: compare(cohort, results[b], results[arm]) for arm in results
                       if arm != b and arm != "unchanged"} for b in ("unchanged","pooled")}
    output.mkdir(parents=True, exist_ok=False)
    pd.concat(forecasts, ignore_index=True).to_csv(output/"forecasts.csv", index=False, float_format="%.17g")
    report = dict(schema="WSHLX_GROUP_POOLING_RESULTS_V1", config_sha256=sha(cfg_path),
        source=columns["ensemble_sha256"], feature_sha256=columns["feature_sha256"],
        predictions_sha256=sha(output/"forecasts.csv"), arms={k:r for k,(r,_) in results.items()},
        comparisons=comparisons, parameters=parameters, production_changes=False, timing_changed=False,
        prospective_credit=0, cohort="Previously examined 2025-26 OOF only")
    (output/"manifest.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print("GROUP_POOLING", json.dumps({k: [r["exact_hits"], r["methods"]["SUB"]["exact_hits"],
        r["logloss"], r["brier"]] for k,(r,_) in results.items()}), json.dumps(comparisons))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("ensemble", "matrix", "output"):
        cli.add_argument(arg, type=Path)
    study(**vars(cli.parse_args()))
