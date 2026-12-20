"""Registered screen: prior submission technique/position history (research/config/2027_submission_technique_history_v1.json).

Retrospective only. Strict prior-day features from the unused ufc_fight_results.DETAILS field.
Primary: rolling 2022-26 V1-158 base vs V1-158 + 22 sth inputs. Secondary: offsets on archived
learned_separate OOF for 2025-26. No odds, no tuning, no production change, no prospective credit.
"""
import argparse, hashlib, json, re, sys
from collections import defaultdict
from itertools import groupby
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_offseason_grappling_count_ablation import fit, predict, scores, paired_ci, METHODS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CFG_PATH = ROOT/"research/config/2027_submission_technique_history_v1.json"
JOINT = ["A_KO", "A_SUB", "A_DEC", "B_KO", "B_SUB", "B_DEC"]
FAM = ("leg", "back", "bottom", "front", "top")
STH = ([f"sth_{k}_{f}" for k in ("win", "loss", "opp_win", "opp_loss") for f in FAM]
       + ["sth_match_off", "sth_match_def"])


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def family(method, details, pats):
    if not str(method).strip().lower().startswith("submission"):
        return None
    d = str(details).lower()
    return next((f for f in FAM if re.search(pats[f], d)), "other")


def raw_bouts(ds, cfg):
    """Dated decisive and non-decisive UFC bouts from the registered dataset, canonical fight_id."""
    assert sha(ds/"manifest.json") == cfg["dataset"]["manifest_sha256"]
    man = json.loads((ds/"manifest.json").read_text())
    for name, h in man["files"].items():
        assert sha(ds/name) == h, name
    r = pd.read_csv(ds/"ufc_fight_results.csv", low_memory=False)
    e = pd.read_csv(ds/"ufc_event_details.csv", low_memory=False)
    t = pd.read_csv(ds/"ufc_fighter_tott.csv", low_memory=False)
    r["EVENT"], e["EVENT"] = r.EVENT.str.strip(), e.EVENT.str.strip()
    assert not e.EVENT.duplicated().any()
    r = r.merge(e[["EVENT", "DATE"]], on="EVENT", how="left", validate="many_to_one")
    undated = int(r.DATE.isna().sum())
    r = r[r.DATE.notna()].copy()
    ab = r.BOUT.str.strip().str.split(r"\s+vs\.\s+", regex=True, expand=True)
    r["a"], r["b"] = ab[0].str.strip(), ab[1].str.strip()
    r["date"] = pd.to_datetime(r.DATE)
    r["fight_id"] = r.DATE + "::" + r.EVENT + "::" + r.a + "::" + r.b
    out = r.OUTCOME.str.strip()
    r["winner"] = np.select([out == "W/L", out == "L/W"], [r.a, r.b], None)
    r["loser"] = np.select([out == "W/L", out == "L/W"], [r.b, r.a], None)
    r["fam"] = [family(m, d, cfg["families"]["patterns"]) for m, d in zip(r.METHOD, r.DETAILS)]
    names = t.FIGHTER.str.strip()
    ambiguous = {"bruno silva"} | set(names[names.duplicated(keep=False)].str.casefold())
    return r, undated, ambiguous


def build(r, ambiguous):
    """Day-batched strict prior history: snapshot every bout of a day, then update."""
    hist = defaultdict(lambda: dict(n=0, **{f"w_{f}": 0 for f in FAM}, **{f"l_{f}": 0 for f in FAM}))
    snap, withheld = {}, 0
    rows = sorted(r.to_dict("records"), key=lambda x: (x["date"], x["EVENT"], x["a"], x["b"]))
    for day, batch in groupby(rows, key=lambda x: x["date"]):
        batch = list(batch)
        frozen = {n: dict(hist[n]) for x in batch for n in (x["a"], x["b"])}
        for x in batch:
            for me, op in ((x["a"], x["b"]), (x["b"], x["a"])):
                snap[(x["fight_id"], me)] = (frozen[me], frozen[op])
        for x in batch:
            if x["winner"] is None:
                continue
            if any(n.casefold() in ambiguous for n in (x["a"], x["b"])):
                withheld += 1
                continue
            for n in (x["winner"], x["loser"]):
                hist[n]["n"] += 1
            if x["fam"] in FAM:
                hist[x["winner"]][f"w_{x['fam']}"] += 1
                hist[x["loser"]][f"l_{x['fam']}"] += 1
    return snap, withheld


def vector(me, op):
    d, o = me["n"] + 2, op["n"] + 2
    w = [me[f"w_{f}"]/d for f in FAM]; l = [me[f"l_{f}"]/d for f in FAM]
    ow = [op[f"w_{f}"]/o for f in FAM]; ol = [op[f"l_{f}"]/o for f in FAM]
    return w + l + ow + ol + [float(np.dot(w, ol)), float(np.dot(ow, l))]


def features(snap, keys):
    v = [vector(*snap[(fid, me)]) for fid, me in zip(keys.fight_id, keys.fighter)]
    return pd.DataFrame(v, columns=STH, index=keys.index)


def leakage(r, ambiguous, snap, rng):
    report = {}
    dates = r.date.drop_duplicates().sort_values()
    sample = rng.choice(dates[dates.dt.year >= 2001].to_numpy(), 60, replace=False)
    ok = True
    for d in sample:
        trunc, _ = build(r[r.date <= d], ambiguous)
        for k, v in trunc.items():
            if k[0].startswith(pd.Timestamp(d).strftime("%Y-%m-%d")) and v != snap[k]:
                ok = False
    report["truncation_60_dates"] = ok
    # One date at a time: scrambling several dates together legitimately changes later sampled dates.
    ok, later_changed = True, 0
    for d in sample[:12]:
        scr = r.copy()
        same = (scr.date == d).to_numpy()
        scr.loc[same, "fam"] = np.array(FAM + ("other",), dtype=object)[rng.integers(0, 6, same.sum())]
        flip = same & scr.winner.notna().to_numpy()
        scr.loc[flip, ["winner", "loser"]] = scr.loc[flip, ["loser", "winner"]].to_numpy()
        s2, _ = build(scr, ambiguous)
        day = pd.Timestamp(d).strftime("%Y-%m-%d")
        ok &= all(s2[k] == snap[k] for k in snap if k[0].startswith(day))
        later_changed += sum(s2[k] != snap[k] for k in snap if k[0][:10] > day)
    report["target_scramble_same_day_12_dates"] = bool(ok)
    report["scramble_changes_later_rows_only"] = later_changed > 0
    return report


def cond_metrics(win_rows_prob, method_idx):
    ll = float(-np.log(np.clip(win_rows_prob[np.arange(len(method_idx)), method_idx], 1e-12, 1)).mean())
    s = win_rows_prob[:, 1]; pos = method_idx == 1
    rk = pd.Series(s).rank().to_numpy()
    auc = float((rk[pos].sum() - pos.sum()*(pos.sum()+1)/2)/(pos.sum()*(~pos).sum()))
    return ll, auc


def flags(rep, base, n, ci):
    f = dict(exact_gain=rep["accuracy"]-base["accuracy"] >= .01, paired_lower=ci[0] > 0,
             logloss=rep["logloss"] <= base["logloss"], brier=rep["brier"] <= base["brier"],
             winner=rep["winner_hits"] >= base["winner_hits"]-.01*n,
             winner_logloss=rep["winner_logloss"] <= base["winner_logloss"]+.005,
             sub_recall=rep["methods"]["SUB"]["exact_recall"] >= base["methods"]["SUB"]["exact_recall"]-.01,
             dc=rep["dc_hits"] >= base["dc_hits"]-.01*n)
    return f


def primary(mat, sth, cfg):
    schema = json.loads((mat["refit"]/"feature_schema.json").read_text())
    v1 = schema["v1"]["static_columns"]
    assert len(v1) == 158
    assert sha(mat["div"]/"features.csv") == cfg["dataset"]["features_sha256"]
    assert sha(mat["div"]/"labels.csv") == cfg["dataset"]["labels_sha256"]
    x = pd.read_csv(mat["div"]/"features.csv", usecols=["fight_id", "date", "fighter"] + v1,
                    parse_dates=["date"], float_precision="round_trip")
    lab = pd.read_csv(mat["div"]/"labels.csv", parse_dates=["date"])
    keys = ["fight_id", "date", "fighter"]
    pd.testing.assert_frame_equal(x[keys], lab[keys])
    f = pd.concat([x, lab[["event", "opponent", "win", "fight_method"]], sth.loc[x.index]], axis=1)
    f = f.sort_values(["date", "fight_id", "fighter"], kind="stable").reset_index(drop=True)
    assert len(f) == 17196 and (f.groupby("fight_id").win.sum() == 1).all()
    a = f.iloc[::2].reset_index(drop=True); b = f.iloc[1::2].reset_index(drop=True)
    assert (a.fight_id == b.fight_id).all() and (a.fighter == b.opponent).all()
    np.testing.assert_array_equal(a[STH[:10]].to_numpy(), b[STH[10:20]].to_numpy())  # reversal
    arms = {"v1_base": v1, "v1_plus_sth": v1 + STH}
    res = {k: dict(q=[], cond=[], mi=[]) for k in arms}
    truth, P, frames = [], [], []
    for year in range(2022, 2027):
        tr, te = f[f.date.dt.year < year], f[f.date.dt.year == year]
        assert tr.date.max() < te.date.min()
        w = fit(tr[v1], tr.win)
        wp = predict(w, te[v1], [0, 1])[:, 1].reshape(-1, 2)
        p = (wp[:, 0] + 1 - wp[:, 1])/2
        meth = np.array([METHODS.index(m) for m in te.fight_method.to_numpy()[::2]])
        y = (1 - te.win.to_numpy()[::2])*3 + meth
        truth.extend(y); P.extend(p); frames.append(te.iloc[::2][["fight_id", "date", "event", "scheduled_rounds"]]
                                                    if "scheduled_rounds" in te else te.iloc[::2][["fight_id", "date", "event"]])
        winners = tr[tr.win == 1]
        wrow = te.win.to_numpy() == 1
        for name, cols in arms.items():
            mdl = fit(winners[cols], winners.fight_method)
            m = predict(mdl, te[cols], list(METHODS))
            mm = m.reshape(-1, 2, 3)
            res[name]["q"].append(np.c_[p[:, None]*mm[:, 0], (1-p[:, None])*mm[:, 1]])
            res[name]["cond"].append(m[wrow]); res[name]["mi"].append(
                np.array([METHODS.index(v) for v in te.fight_method.to_numpy()[wrow]]))
    truth, P = np.array(truth, int), np.array(P)
    cohort = pd.concat(frames, ignore_index=True)
    out, hits, cll = {}, {}, {}
    for name in arms:
        q = np.vstack(res[name]["q"]); c = np.vstack(res[name]["cond"]); mi = np.concatenate(res[name]["mi"])
        rep, h, _ = scores(truth, P, q)
        ll, auc = cond_metrics(c, mi)
        rep["conditional_method_logloss"] = ll; rep["conditional_sub_auc"] = auc
        rep["yearly_exact"] = {str(yy): int(h[(cohort.date.dt.year == yy).to_numpy()].sum()) for yy in range(2022, 2027)}
        out[name], hits[name] = rep, h
        cll[name] = -np.log(np.clip(c[np.arange(len(mi)), mi], 1e-12, 1))
    n = len(truth)
    ci_exact = paired_ci(cohort, hits["v1_plus_sth"] - hits["v1_base"])
    # winner rows are in the same fight order as cohort (one winner per fight)
    ci_cll = paired_ci(cohort, cll["v1_plus_sth"] - cll["v1_base"])
    fl = flags(out["v1_plus_sth"], out["v1_base"], n, ci_exact)
    adv = (ci_cll[1] < 0 and out["v1_plus_sth"]["methods"]["SUB"]["exact_hits"] >= out["v1_base"]["methods"]["SUB"]["exact_hits"]
           and fl["logloss"] and fl["brier"])
    return dict(n=n, arms=out, exact_ci=ci_exact, conditional_logloss_delta_ci=ci_cll,
                checks=fl, passed_8=all(fl.values()), advance=bool(adv))


def secondary(ens, sth_by_key, cfg):
    assert sha(ens/"forecasts.csv") == cfg["dataset"]["ensemble_forecasts_sha256"]
    f = pd.read_csv(ens/"forecasts.csv", parse_dates=["date"], float_precision="round_trip")
    f = f[f.arm == "learned_separate"].sort_values(["date", "fight_id"]).reset_index(drop=True)
    assert len(f) == 1562
    xa = sth_by_key.loc[list(zip(f.fight_id, f.fighter))].to_numpy(float)
    xb = sth_by_key.loc[list(zip(f.fight_id, f.opponent))].to_numpy(float)
    x = np.stack([xa, xb], 1)
    y = f.actual_joint_class.to_numpy(int); q = f[JOINT].to_numpy(float); p = f.p_a.to_numpy(float)
    sides = np.c_[p, 1-p]; m = q.reshape(-1, 2, 3)/sides[:, :, None]
    yr = f.date.dt.year.to_numpy(); test = yr >= 2025
    cohort = f.loc[test, ["fight_id", "date", "event"]].reset_index(drop=True)
    k = x.shape[-1]

    def logits(mm, z, beta):
        delta = z @ beta.T                                   # (...,2) offsets for KO,SUB
        return np.log(np.maximum(mm, 1e-15)) + np.concatenate((delta, np.zeros_like(delta[..., :1])), -1)

    def fit_off(mm, z, t, mask):
        truth = np.eye(3)[t]
        def loss(w):
            beta = w.reshape(2, k)*mask
            u = logits(mm, z, beta)
            g = ((softmax(u, 1)-truth)[:, :2, None]*z[:, None, :]).sum(0)*mask
            return float(np.sum(logsumexp(u, 1)-(u*truth).sum(1)) + 50*(w@w)), g.ravel()+100*w
        r = minimize(loss, np.zeros(2*k), jac=True, method="L-BFGS-B", options={"ftol": 1e-13})
        assert r.success, r.message
        return r.x.reshape(2, k)*mask

    reps, hits, out = {}, {}, {}
    for arm, mask in (("unchanged", None), ("sth_sub", np.array([[0], [1]])), ("sth_both", np.array([[1], [1]]))):
        o = q.copy()
        if mask is not None:
            for Y in (2025, 2026):
                tr, te = yr < Y, yr == Y
                idx = np.where(tr)[0]; ws = y[tr]//3
                z = x[idx, ws]; scale = np.maximum(1e-6, np.sqrt((z*z).mean(0)))
                beta = fit_off(m[idx, ws], np.clip(z/scale, -4, 4), y[tr] % 3, mask)
                zt = np.clip(x[te]/scale, -4, 4)
                pr = softmax(logits(m[te], zt, beta), -1)*sides[te, :, None]
                np.testing.assert_allclose(pr.sum(2), sides[te], atol=1e-12)
                o[te] = pr.reshape(-1, 6)
        rep, h, _ = scores(y[test], p[test], o[test])
        reps[arm], hits[arm] = rep, h
    for arm in ("sth_sub", "sth_both"):
        ci = paired_ci(cohort, hits[arm]-hits["unchanged"])
        fl = flags(reps[arm], reps["unchanged"], int(test.sum()), ci)
        out[arm] = dict(ci=ci, checks=fl, passed=all(fl.values()))
    return dict(n=int(test.sum()), arms=reps, comparisons=out)


def main():
    ap = argparse.ArgumentParser()
    for k in ("dataset", "matrix", "refit", "ensemble", "dest"):
        ap.add_argument(k, type=Path)
    a = ap.parse_args()
    cfg = json.loads(CFG_PATH.read_text())
    r, undated, ambiguous = raw_bouts(a.dataset, cfg)
    snap, withheld = build(r, ambiguous)
    keys = pd.read_csv(a.matrix/"labels.csv", usecols=["fight_id", "fighter"])
    sth = features(snap, keys)
    assert np.isfinite(sth.to_numpy()).all()
    leak = leakage(r, ambiguous, snap, np.random.default_rng(20271215))
    assert all(leak.values()), leak
    by_key = sth.set_index(pd.MultiIndex.from_frame(keys))
    with threadpool_limits(1):
        prim = primary({"div": a.matrix, "refit": a.refit}, sth, cfg)
        sec = secondary(a.ensemble, by_key, cfg)
    fam_counts = r[r.fam.notna()].fam.value_counts().to_dict()
    a.dest.mkdir(parents=True, exist_ok=False)
    sth.assign(fight_id=keys.fight_id, fighter=keys.fighter).to_csv(a.dest/"sth_features.csv", index=False, float_format="%.17g")
    result = dict(schema="WSHLX_SUBMISSION_TECHNIQUE_HISTORY_RESULT_V1", config_sha256=sha(CFG_PATH),
                  coverage=dict(dated_bouts=len(r), undated_rows_excluded=undated, ambiguous_names=sorted(ambiguous),
                                ambiguous_decisive_bouts_withheld=withheld, submission_family_counts=fam_counts,
                                perspective_rows=len(sth), nonzero_rows=int((sth[STH[:10]].sum(1) > 0).sum())),
                  leakage=leak, primary=prim, secondary=sec,
                  features_sha256=sha(a.dest/"sth_features.csv"),
                  production_changes=False, prospective_credit=0)
    (a.dest/"manifest.json").write_text(json.dumps(result, indent=1, allow_nan=False, default=float) + "\n")
    show = {k: {j: v[j] for j in ("exact_hits", "winner_hits", "dc_hits", "logloss", "brier",
                                  "conditional_method_logloss", "conditional_sub_auc")}
            | {"SUB": v["methods"]["SUB"]["exact_hits"], "KO": v["methods"]["KO_TKO"]["exact_hits"]}
            for k, v in prim["arms"].items()}
    print("STH_PRIMARY", json.dumps(show), json.dumps({k: prim[k] for k in ("exact_ci", "conditional_logloss_delta_ci", "checks", "advance")}))
    print("STH_SECONDARY", json.dumps({k: {j: v[j] for j in ("exact_hits", "logloss", "brier")} | {"SUB": v["methods"]["SUB"]["exact_hits"]}
                                       for k, v in sec["arms"].items()}), json.dumps(sec["comparisons"]))
    print("STH_COVERAGE", json.dumps(result["coverage"], default=str), json.dumps(leak))


if __name__ == "__main__":
    main()
