"""Paired retrospective decision comparison. No refitting or changes to odds-blind forecasts."""
import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_offseason_nested_architecture import ROOT, JOINT, read, sha, csv
from benchmark_offseason_grappling_count_ablation import paired_ci, scores


def ratio(a, b):
    return float(a/b) if b else None


def study(root):
    cfg = ROOT/"research/config/2027_exact_decision_study_v1.json"
    reg = read(cfg)
    protocol = read(ROOT/reg["protocol"])
    g = protocol["design"]["screening_gate"]
    rec, man = read(ROOT/reg["receipt"]), read(root/"manifest.json")
    assert rec["artifacts"][0]["digest"] == "sha256:"+reg["archive_sha256"]
    for k, v in rec["report"].items():
        assert man[k] == v, k
    assert sha(root/"forecasts.csv") == man["forecast_sha256"]
    all_rows = csv(root/"forecasts.csv")
    f = all_rows[all_rows.arm == reg["arm"]].sort_values(["date","fight_id"]).reset_index(drop=True)
    n = len(f)
    assert n == 1562 and not f.fight_id.duplicated().any() and set(f.date.dt.year) == {2024,2025,2026}
    y, p, q = f.actual_joint_class.to_numpy(int), f.p_a.to_numpy(float), f[JOINT].to_numpy(float)
    i = np.arange(n)
    assert np.isfinite(q).all() and (q >= 0).all()
    np.testing.assert_allclose(p, q[:,:3].sum(1), atol=1e-12)
    np.testing.assert_allclose(q.sum(1), 1, atol=1e-12)
    base, reference, _ = scores(y, p, q)
    for field in ("winner_hits", "exact_hits", "dc_hits", "logloss", "brier"):
        np.testing.assert_allclose(base[field], man["summary"][reg["arm"]][field], atol=1e-12)
    by_side = q.reshape(n,2,3)
    side = (p < .5).astype(int)
    original = side * 3 + by_side[i,side].argmax(1)
    alt = q.argmax(1)
    np.testing.assert_array_equal(reference, original == y)

    def describe(pick):
        chosen = pick//3
        hit, winner = pick == y, chosen == y//3
        dc = winner & (y%3 != by_side[i,chosen].argmin(1))
        confidence = q[i,pick]
        table = f.assign(confidence=confidence, hit=hit, winner=winner, dc=dc)
        sorted_table = table.sort_values(["confidence","fight_id"], ascending=[False,True])
        cards = [v for _,v in sorted_table.groupby(["date","event"]) if 11 <= len(v) <= 14]
        top = {}
        for k in (2,3,4,5):
            count = sum(int(v.hit.iloc[:k].sum()) for v in cards)
            top[str(k)] = dict(cards=len(cards), picks=k*len(cards), hits=count,
                accuracy=ratio(count,k*len(cards)), perfect=sum(int(v.hit.iloc[:k].all()) for v in cards))
        methods = {}
        for m, name in enumerate(("KO","SUB","DEC")):
            actual, tipped = y%3 == m, pick%3 == m
            hits = int(sum(hit & actual))
            methods[name] = dict(actual=int(actual.sum()), predicted=int(tipped.sum()), exact=hits,
                exact_precision=ratio(hits, tipped.sum()), exact_recall=ratio(hits, actual.sum()),
                method_precision=ratio((tipped & actual).sum(), tipped.sum()),
                method_recall=ratio((tipped & actual).sum(), actual.sum()),
                wrong_winner=int((actual & ~winner).sum()),
                right_winner_wrong_method=int((actual & winner & ~hit).sum()))
        def group(key):
            return {str(k):dict(n=len(v), exact=int(v.hit.sum()), winners=int(v.winner.sum()),
                    dc=int(v.dc.sum())) for k,v in table.groupby(key)}
        return dict(n=n, winner=int(winner.sum()), exact=int(hit.sum()), dc=int(dc.sum()),
            exact_accuracy=float(hit.mean()), top=top, methods=methods, by_year=group(f.date.dt.year),
            by_rounds=group("scheduled_rounds"), mean_chosen_probability=float(confidence.mean()),
            calibration_gap=float(confidence.mean()-hit.mean()))

    a, b = describe(original), describe(alt)
    assert (a["winner"],a["exact"],a["dc"],a["methods"]["SUB"]["exact"]) == (1022,578,891,27)
    diff = (alt == y).astype(int) - reference
    ci = paired_ci(f, diff)
    gap = float(diff.mean())
    checks = dict(exact_gain=100*gap >= g["exact_accuracy_gain_min_pp"],
        paired_lower=100*ci[0] > g["exact_gain_ci_lower_min_pp"],
        joint_logloss=0 <= g["logloss_delta_max"], brier=0 <= g["brier_delta_max"],
        winner_accuracy=100*(a["winner"]-b["winner"])/n <= g["winner_accuracy_loss_max_pp"],
        winner_logloss=0 <= g["winner_logloss_delta_max"],
        exact_sub_recall=100*(a["methods"]["SUB"]["exact_recall"]-b["methods"]["SUB"]["exact_recall"])
                         <= g["exact_sub_recall_loss_max_pp"],
        double_chance=100*(a["dc"]-b["dc"])/n <= g["double_chance_accuracy_loss_max_pp"])
    return dict(schema="WSHLX_EXACT_DECISION_RESULTS_V1", policy_sha256=sha(cfg),
        source_forecast_sha256=man["forecast_sha256"], n=n, winner_first=a, max_six=b,
        changed=int((original != alt).sum()), gained=int((diff > 0).sum()), lost=int((diff < 0).sum()),
        paired_ci95=ci, exact_gain=gap, shared_scores={k:base[k] for k in ("logloss","brier","winner_logloss")},
        checks=checks, passed=all(checks.values()), production_changes=False, prospective_credit=0,
        limits="Previously examined, overlapping historical folds. Same probabilities, changed decisions only.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("ensemble", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = study(args.ensemble)
    with args.output.open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)
    print("EXACT_DECISION_STUDY", json.dumps(report, allow_nan=False))
