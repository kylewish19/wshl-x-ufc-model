"""Registered screen: cause-specific discrete-time finish hazard vs archived compact timing.

research/config/2027_cause_specific_finish_hazard_v1.json. Retrospective only. Analytical
probabilities (no Monte Carlo), no odds, no production change, no prospective credit.
"""
import argparse, hashlib, json, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_offseason_grappling_count_ablation import fit, predict, scores, paired_ci, METHODS, KEY  # noqa: E402
from benchmark_offseason_comprehensive_timing import (STATES, summarize, fit_c, logloss,  # noqa: E402
                                                       synthetic, market_specs, possible)

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT/"research/config/2027_cause_specific_finish_hazard_v1.json"
CLASSES = ["none", "own_KO", "own_SUB", "opp_KO", "opp_SUB", "early_DEC"]
GRID = [0.0001, 0.001, 0.01, 0.1]
PERIOD = [f"per_round_{r}" for r in range(1, 6)] + ["per_second_half", "per_final_round", "per_five_round"]


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(matrix, refit, timing, cfg):
    assert sha(matrix/"features.csv") == "4a95260040fda74e1793c4e0ae171fa5d63a270f0069eda42540166740f4079d"
    assert sha(matrix/"labels.csv") == "bf33a26f4bb2950c57092ddd786037b1ee9fc368fdde2d44c588ce0985429ca1"
    tm = json.loads((timing/"manifest.json").read_text())
    for k, v in tm["files"].items():
        assert sha(timing/k) == v, k
    v1 = json.loads((refit/"feature_schema.json").read_text())["v1"]["static_columns"]
    assert len(v1) == 158
    x = pd.read_csv(matrix/"features.csv", usecols=KEY + v1, parse_dates=["date"])
    lab = pd.read_csv(matrix/"labels.csv", parse_dates=["date"])
    pd.testing.assert_frame_equal(x[KEY], lab[KEY])
    f = pd.concat([x, lab[["event", "opponent", "win", "fight_method"]]], axis=1)
    t = pd.read_csv(timing/"timing_labels.csv", parse_dates=["date"])
    f = f.merge(t[KEY + ["scheduled_rounds", "elapsed_seconds", "actual_state"]].rename(columns={"scheduled_rounds": "label_rounds"}),
                on=KEY, how="left", validate="one_to_one")
    ok = f.label_rounds.notna()
    assert (f.loc[ok, "label_rounds"].astype(int) == f.loc[ok, "scheduled_rounds"].astype(int)).all()
    f = f.drop(columns="label_rounds").copy()
    f = f.sort_values(["date", "fight_id", "fighter"], kind="stable").reset_index(drop=True)
    assert len(f) == 17196 and (f.groupby("fight_id").win.sum() == 1).all()
    assert (f.fighter.to_numpy()[::2] == f.opponent.to_numpy()[1::2]).all()
    f["eligible"] = f.actual_state.notna()
    assert np.array_equal(f.eligible.to_numpy()[::2], f.eligible.to_numpy()[1::2]) and f.eligible.sum() == 17056
    comp = pd.read_csv(timing/"forecasts.csv", parse_dates=["date"])
    comp = comp[comp.arm == "compact_timing"].sort_values(["date", "fight_id"]).reset_index(drop=True)
    assert len(comp) == 2022
    return f, v1, comp


def ending(R, e, state, method, win):
    """Ending bin index and cause class from the row fighter's perspective; None for GTD."""
    if state == 15:
        return None, 0
    r0 = (e - 1)//300
    b = 2*r0 + (0 if e - 300*r0 <= 150 else 1)
    assert b < 2*R
    if method == "DEC":
        return b, 5
    return b, (1 if method == "KO_TKO" else 2) + (0 if win else 2)


def period(j, R):
    v = np.zeros(len(PERIOD)); v[j//2] = 1; v[5] = j % 2; v[6] = (j//2 + 1 == R); v[7] = (R == 5)
    return v


def person_period(rows, cols):
    X, Y = [], []
    feats = rows[cols].to_numpy(float)
    for i, r in enumerate(rows.itertuples(index=False)):
        R = int(r.scheduled_rounds)
        b, c = ending(R, int(r.elapsed_seconds), int(r.actual_state), r.fight_method, int(r.win))
        last = 2*R - 1 if b is None else b
        for j in range(last + 1):
            X.append(np.r_[feats[i], period(j, R)])
            Y.append(c if (b is not None and j == b) else 0)
    return np.asarray(X), np.asarray(Y)


def tau(rows):
    """Training share of first-half-bin finishes ending at exactly 150 s within the round."""
    ev = rows[rows.actual_state != 15].iloc[::2]
    e = ev.elapsed_seconds.to_numpy(int); w = e - 300*((e - 1)//300)
    first = w <= 150
    return (float((w[first] == 150).sum()) + .5)/(first.sum() + 1)


def forecast(model, rows, cols, t):
    """Per perspective: 16 duration states and own/opp KO, SUB, early DEC, GTD totals."""
    feats = rows[cols].to_numpy(float)
    R_all = rows.scheduled_rounds.to_numpy(int)
    states = np.zeros((len(rows), 16)); parts = np.zeros((len(rows), 6))
    idx = {int(k): n for n, k in enumerate(model.classes_)}
    for R in (3, 5):
        sel = np.flatnonzero(R_all == R)
        if not len(sel):
            continue
        X = np.vstack([np.c_[feats[sel], np.tile(period(j, R), (len(sel), 1))] for j in range(2*R)])
        raw = model.predict_proba(X).reshape(2*R, len(sel), -1)
        h = np.full((2*R, len(sel), 6), 1e-9)
        for k, n in idx.items():
            h[..., k] = raw[..., n]
        h /= h.sum(-1, keepdims=True)
        S = np.ones(len(sel))
        for j in range(2*R):
            ev = S[:, None]*h[j]                       # probability of each class in bin j
            p_end = ev[:, 1:].sum(1)
            r0 = j//2
            if j % 2 == 0:
                states[sel, 3*r0] += (1 - t)*p_end; states[sel, 3*r0 + 1] += t*p_end
            else:
                states[sel, 3*r0 + 2] += p_end
            parts[sel, :5] += np.c_[ev[:, 1:5], ev[:, 5]]
            S = S*h[j, :, 0]
        states[sel, 15] = S; parts[sel, 5] = S
    assert np.allclose(states.sum(1), 1) and (states >= 0).all()
    return states, parts                                # parts: ownKO, ownSUB, oppKO, oppSUB, earlyDEC, GTD


def combine(states, parts, d):
    """Average mirrored perspectives (rows in A,B pairs) into one timing and six-state forecast."""
    s = states.reshape(-1, 2, 16).mean(1)
    a, b = parts[0::2], parts[1::2]; da, db = d[0::2], d[1::2]
    dec_a, dec_b = a[:, 4] + a[:, 5], b[:, 4] + b[:, 5]
    va = np.c_[a[:, 0], a[:, 1], dec_a*da, a[:, 2], a[:, 3], dec_a*(1 - da)]
    vb = np.c_[b[:, 2], b[:, 3], dec_b*(1 - db), b[:, 0], b[:, 1], dec_b*db]
    q = (va + vb)/2
    assert np.allclose(q.sum(1), 1)
    gtd_gt_dec = int((s[:, 15] > q[:, 2] + q[:, 5] + 1e-12).sum())
    return s, q, gtd_gt_dec


def fit_hazard(rows, cols, C):
    X, Y = person_period(rows, cols)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        return fit_c(X, Y, C), len(Y)


def main():
    ap = argparse.ArgumentParser()
    for k in ("matrix", "refit", "timing", "dest"):
        ap.add_argument(k, type=Path)
    a = ap.parse_args()
    cfg = json.loads(CFG.read_text())
    assert synthetic()
    f, v1, comp = load(a.matrix, a.refit, a.timing, cfg)
    yrs = f.date.dt.year.to_numpy()
    el = f.eligible.to_numpy()
    out_states, out_six, base_six, folds, truth6 = [], [], [], {}, []
    incoherent = 0
    with threadpool_limits(1):
        for yr in (2023, 2024, 2025, 2026):
            inner = yr - 1
            itr, ival = f[el & (yrs < inner)], f[el & (yrs == inner)]
            trials = {}
            for C in GRID:
                m, _ = fit_hazard(itr, v1, C)
                s, _ = forecast(m, ival, v1, tau(itr))
                trials[str(C)] = logloss(ival.actual_state.to_numpy(int)[::2], s.reshape(-1, 2, 16).mean(1))
            C = min(GRID, key=lambda c: (trials[str(c)], c))
            tr, te = f[el & (yrs < yr)], f[el & (yrs == yr)]
            assert tr.date.max() < te.date.min() and itr.date.max() < ival.date.min()
            m, n_pp = fit_hazard(tr, v1, C)
            t = tau(tr)
            st, parts = forecast(m, te, v1, t)
            # decision-side model on training decisions; winner/method V1 baseline on all decisive fights
            dec = tr[tr.fight_method == "DEC"]
            dm = fit(dec[v1], dec.win)
            d = predict(dm, te[v1], [0, 1])[:, 1]
            s, q, inc = combine(st, parts, d)
            incoherent += inc
            rev = np.arange(len(te)).reshape(-1, 2)[:, ::-1].ravel()
            st2, parts2 = forecast(m, te.iloc[rev], v1, t)
            s2, q2, _ = combine(st2, parts2, d[rev])
            np.testing.assert_allclose(s, s2, atol=1e-12)
            np.testing.assert_allclose(q, q2[:, [3, 4, 5, 0, 1, 2]], atol=1e-12)
            allt = f[yrs < yr]
            w = fit(allt[v1], allt.win)
            wp = predict(w, te[v1], [0, 1])[:, 1].reshape(-1, 2); p = (wp[:, 0] + 1 - wp[:, 1])/2
            mm = fit(allt[allt.win == 1][v1], allt[allt.win == 1].fight_method)
            mp = predict(mm, te[v1], list(METHODS)).reshape(-1, 2, 3)
            base_six.append(np.c_[p[:, None]*mp[:, 0], (1 - p[:, None])*mp[:, 1]])
            ident = te.iloc[::2][["fight_id", "date", "event", "fighter", "opponent", "scheduled_rounds", "actual_state", "elapsed_seconds"]].reset_index(drop=True)
            z = ident.copy(); z[STATES] = s; out_states.append(z); out_six.append(q)
            meth = np.array([METHODS.index(v) for v in te.fight_method.to_numpy()[::2]])
            truth6.append((1 - te.win.to_numpy()[::2])*3 + meth)
            folds[str(yr)] = dict(C=C, inner_losses=trials, train_fights=len(tr)//2, person_periods=n_pp,
                                  test=len(ident), tau=t, decision_train_fights=len(dec)//2)
            print("HAZARD_FOLD", yr, json.dumps(folds[str(yr)]), flush=True)
    hz = pd.concat(out_states, ignore_index=True)
    hz["actual_state"] = hz.actual_state.astype(int); hz["elapsed_seconds"] = hz.elapsed_seconds.astype(int)
    keys = ["fight_id", "date", "event", "fighter", "opponent", "scheduled_rounds", "actual_state", "elapsed_seconds"]
    pd.testing.assert_frame_equal(hz[keys].reset_index(drop=True), comp[keys].reset_index(drop=True), check_dtype=False)
    sh, eh, mh = summarize(hz); sc, ec, mc = summarize(comp)
    y = hz.actual_state.to_numpy(int)
    llh = -np.log(np.clip(hz[STATES].to_numpy()[np.arange(len(y)), y], 1e-12, 1))
    llc = -np.log(np.clip(comp[STATES].to_numpy()[np.arange(len(y)), y], 1e-12, 1))
    ci_ll = paired_ci(hz, llh - llc)
    j = mh.merge(mc, on=["fight_id", "market"], suffixes=("_h", "_c"), validate="one_to_one")
    v = j[j.actual_h.notna()]
    ci_bin = paired_ci(v.rename(columns={"date_h": "date", "event_h": "event"}), v.hit_h.to_numpy(float) - v.hit_c.to_numpy(float))
    fam_ok = {k: sh["families"][k]["logloss"] <= sc["families"][k]["logloss"] for k in ("GTD", "totals", "round_start")}
    acc_h, acc_c = v.hit_h.mean(), v.hit_c.mean()
    advance = bool(ci_ll[1] < 0 and all(fam_ok.values()) and acc_h >= acc_c - .005)
    fmt = {}
    for R in (3, 5):
        fmt[str(R)] = dict(hazard=summarize(hz[hz.scheduled_rounds == R].reset_index(drop=True))[0],
                           compact=summarize(comp[comp.scheduled_rounds == R].reset_index(drop=True))[0])
    y6 = np.concatenate(truth6).astype(int)
    q6, b6 = np.vstack(out_six), np.vstack(base_six)
    p_h = q6[:, :3].sum(1)
    six_h, hit_h, _ = scores(y6, p_h, q6)
    six_b, hit_b, _ = scores(y6, b6[:, :3].sum(1), b6)
    a.dest.mkdir(parents=True, exist_ok=False)
    hz.to_csv(a.dest/"hazard_states.csv", index=False, float_format="%.17g")
    pd.DataFrame(q6, columns=["A_KO", "A_SUB", "A_DEC", "B_KO", "B_SUB", "B_DEC"]).assign(fight_id=hz.fight_id).to_csv(
        a.dest/"hazard_six_state.csv", index=False, float_format="%.17g")
    res = dict(schema="WSHLX_CAUSE_SPECIFIC_HAZARD_RESULT_V1", config_sha256=sha(CFG), n=len(hz), folds=folds,
               primary=dict(hazard=sh, compact=sc, state_logloss_delta=sh["state_logloss"] - sc["state_logloss"],
                            state_logloss_delta_ci=ci_ll, binary_markets=int(len(v)),
                            binary_accuracy=dict(hazard=float(acc_h), compact=float(acc_c)), binary_hit_delta_ci=ci_bin,
                            family_logloss_nonworse=fam_ok, advance=advance),
               by_format=fmt, coherence=dict(gtd_greater_than_dec=incoherent),
               secondary_six_state=dict(hazard=six_h, v1_factorized=six_b, exact_delta_ci=paired_ci(hz, hit_h - hit_b)),
               files={k: sha(a.dest/k) for k in ("hazard_states.csv", "hazard_six_state.csv")},
               monte_carlo_used=False, production_changes=False, prospective_credit=0)
    (a.dest/"manifest.json").write_text(json.dumps(res, indent=1, allow_nan=False, default=float) + "\n")
    show = lambda s: dict(state_ll=round(s["state_logloss"], 4), state_brier=round(s["state_brier"], 4), end=s["end_round_or_gtd_hits"],
                          **{k: (s["families"][k]["hits"], s["families"][k]["n"], round(s["families"][k]["logloss"], 4)) for k in ("GTD", "totals", "round_start")})
    print("HAZARD_PRIMARY", json.dumps(dict(hazard=show(sh), compact=show(sc), ll_ci=ci_ll, bin_acc=(acc_h, acc_c), bin_ci=ci_bin, fam_ok=fam_ok, advance=advance)))
    print("HAZARD_SIX", json.dumps({k: dict(exact=s["exact_hits"], winner=s["winner_hits"], dc=s["dc_hits"], ll=round(s["logloss"], 4),
                                             sub=s["methods"]["SUB"]["exact_hits"], ko=s["methods"]["KO_TKO"]["exact_hits"],
                                             dec=s["methods"]["DEC"]["exact_hits"]) for k, s in (("hazard", six_h), ("v1", six_b))}),
          "incoherent", incoherent)


if __name__ == "__main__":
    main()
