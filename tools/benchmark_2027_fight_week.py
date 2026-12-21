"""Registered screen: fight-week facts (research/config/2027_fight_week_v1.json). Retrospective only."""
import argparse, hashlib, json, re, sys
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_offseason_grappling_count_ablation import fit, predict, scores, paired_ci, METHODS  # noqa: E402
from benchmark_2027_submission_technique_history import flags  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT/"research/config/2027_fight_week_v1.json"
KEY = ["fight_id", "date", "fighter"]
LIMIT = {"strawweight": 115, "flyweight": 125, "bantamweight": 135, "featherweight": 145, "lightweight": 155,
         "welterweight": 170, "middleweight": 185, "light heavyweight": 205, "heavyweight": 265}
ALT = re.compile(r"mexico city|salt lake city|denver|broomfield|albuquerque|bogota", re.I)
FW = ["fw_replacement_in", "fw_short_notice_14", "fw_short_notice_28", "fw_missed_weight", "fw_lbs_over",
      "fw_catchweight", "fw_class_change_lbs", "fw_altitude"]


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def limit(wc):
    w = str(wc).lower()
    if "catch" in w or "open" in w or "super heavy" in w:
        return np.nan
    for k in sorted(LIMIT, key=len, reverse=True):
        if k in w:
            return LIMIT[k]
    return np.nan


def class_change(ds, keys):
    r = pd.read_csv(ds/"ufc_fight_results.csv", low_memory=False); e = pd.read_csv(ds/"ufc_event_details.csv")
    r["EVENT"], e["EVENT"] = r.EVENT.str.strip(), e.EVENT.str.strip()
    r = r.merge(e[["EVENT", "DATE", "LOCATION"]], on="EVENT", how="left").dropna(subset=["DATE"])
    ab = r.BOUT.str.strip().str.split(r"\s+vs\.\s+", regex=True, expand=True)
    r["a"], r["b"] = ab[0].str.strip(), ab[1].str.strip(); r["lim"] = r.WEIGHTCLASS.map(limit)
    r["fight_id"] = r.DATE + "::" + r.EVENT + "::" + r.a + "::" + r.b
    long = pd.concat([r[["DATE", "fight_id", "lim", "LOCATION"]].assign(fighter=r[s]) for s in ("a", "b")]).sort_values(["fighter", "DATE", "fight_id"]).reset_index(drop=True)
    # strict prior: previous bout on an earlier date
    long["prev_lim"] = np.nan
    for _, g in long.groupby("fighter", sort=False):
        lims, dates = g.lim.to_numpy(), g.DATE.to_numpy()
        prev = [np.nan]*len(g)
        for i in range(1, len(g)):
            j = i - 1
            while j >= 0 and dates[j] == dates[i]:
                j -= 1
            prev[i] = lims[j] if j >= 0 else np.nan
        long.loc[g.index, "prev_lim"] = prev
    long = long.drop_duplicates(["fight_id", "fighter"])
    m = keys.merge(long[["fight_id", "fighter", "lim", "prev_lim", "LOCATION"]], on=["fight_id", "fighter"], how="left")
    return (m.lim - m.prev_lim).to_numpy(), m.LOCATION.fillna("").str.contains(ALT).astype(float).to_numpy()


def build(joined, ds, keys):
    j = pd.read_csv(joined, low_memory=False)
    pd.testing.assert_frame_equal(j[KEY].reset_index(drop=True), keys[KEY].reset_index(drop=True), check_dtype=False)
    known = j.match_tier.notna().to_numpy()
    tf = lambda c: j[c].map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0}).astype(float)
    nd = pd.to_numeric(j.notice_days, errors="coerce")
    x = pd.DataFrame(index=j.index)
    x["fw_replacement_in"] = tf("replacement_in")
    x["fw_short_notice_14"] = ((x.fw_replacement_in == 1) & (nd <= 14)).astype(float)
    x["fw_short_notice_28"] = ((x.fw_replacement_in == 1) & (nd <= 28)).astype(float)
    x["fw_missed_weight"] = tf("missed_weight")
    lo = pd.to_numeric(j.lbs_over, errors="coerce")
    x["fw_lbs_over"] = np.where(x.fw_missed_weight == 1, lo, 0.0)
    x["fw_catchweight"] = tf("catchweight")
    for c in ["fw_replacement_in", "fw_short_notice_14", "fw_short_notice_28", "fw_missed_weight", "fw_lbs_over", "fw_catchweight"]:
        x.loc[~known, c] = np.nan
    cc, alt = class_change(ds, keys)
    x["fw_class_change_lbs"] = cc; x["fw_altitude"] = alt
    return x, known


def primary(f, cols_base, cols_block, winner_only=False):
    arms = {"v1_base": (cols_base, cols_base),
            "v1_plus_fight_week": (cols_base + cols_block, cols_base if winner_only else cols_base + cols_block)}
    res = {k: dict(q=[]) for k in arms}; truth, P, frames = [], {k: [] for k in arms}, []
    for year in range(2022, 2027):
        tr, te = f[f.date.dt.year < year], f[f.date.dt.year == year]
        assert tr.date.max() < te.date.min()
        meth = np.array([METHODS.index(m) for m in te.fight_method.to_numpy()[::2]])
        truth.extend((1 - te.win.to_numpy()[::2])*3 + meth)
        frames.append(te.iloc[::2][["fight_id", "date", "event", "any_repl", "any_miss", "cw"]])
        winners = tr[tr.win == 1]
        for name, (wc, mc) in arms.items():
            w = fit(tr[wc], tr.win)
            wp = predict(w, te[wc], [0, 1])[:, 1].reshape(-1, 2); p = (wp[:, 0] + 1 - wp[:, 1])/2
            m = predict(fit(winners[mc], winners.fight_method), te[mc], list(METHODS)).reshape(-1, 2, 3)
            res[name]["q"].append(np.c_[p[:, None]*m[:, 0], (1 - p[:, None])*m[:, 1]]); P[name].append(p)
        print("FOLD", year, len(te)//2, flush=True)
    y = np.array(truth, int); cohort = pd.concat(frames, ignore_index=True); out, hits, wll, whit = {}, {}, {}, {}
    for name in arms:
        q = np.vstack(res[name]["q"]); p = np.concatenate(P[name])
        rep, h, _ = scores(y, p, q)
        a_won = y < 3
        wll[name] = -np.log(np.clip(np.where(a_won, p, 1 - p), 1e-12, 1)); whit[name] = ((p >= .5) == a_won).astype(int)
        rep["subgroups"] = {g: dict(n=int(cohort[g].sum()), winner_hits=int(whit[name][cohort[g].to_numpy()].sum()),
                                    exact_hits=int(h[cohort[g].to_numpy()].sum()),
                                    winner_logloss=float(wll[name][cohort[g].to_numpy()].mean()))
                            for g in ("any_repl", "any_miss", "cw")}
        out[name], hits[name] = rep, h
    b, s = "v1_base", "v1_plus_fight_week"
    ci_exact = paired_ci(cohort, hits[s] - hits[b]); ci_wll = paired_ci(cohort, wll[s] - wll[b])
    fl = flags(out[s], out[b], len(y), ci_exact)
    adv = bool(ci_wll[1] < 0 and fl["logloss"] and fl["brier"] and out[s]["exact_hits"] >= out[b]["exact_hits"])
    return dict(n=len(y), arms=out, exact_ci=ci_exact, winner_logloss_delta_ci=ci_wll,
                winner_hit_delta_ci=paired_ci(cohort, whit[s] - whit[b]), checks=fl, advance=adv)


def descriptive(f, ens):
    d = f[(f.date.dt.year >= 2010)].copy(); out = {}
    def rate(mask, label):
        g = d[mask]; out[label] = dict(n=int(len(g)), win_rate=round(float(g.win.mean()), 4) if len(g) else None)
    rate(d.fw_replacement_in == 1, "replacement_all")
    rate(d.fw_short_notice_14 == 1, "replacement_notice_le_14d")
    rate((d.fw_short_notice_28 == 1) & (d.fw_short_notice_14 == 0), "replacement_notice_15_28d")
    rate((d.fw_replacement_in == 1) & (d.fw_short_notice_28 == 0), "replacement_notice_gt_28d_or_unknown")
    rate(d.fw_missed_weight == 1, "missed_weight")
    rate(d.opp_fw_missed_weight == 1, "opponent_missed_weight")
    rate((d.fw_lbs_over >= 3), "missed_by_3lbs_plus")
    rate(d.fw_class_change_lbs > 0, "moved_up")
    rate(d.fw_class_change_lbs < 0, "moved_down")
    a = pd.read_csv(ens/"forecasts.csv", parse_dates=["date"]); a = a[a.arm == "learned_separate"]
    rows = []
    for side, name, opp in (("A", "fighter", "opponent"), ("B", "opponent", "fighter")):
        p = a.p_a if side == "A" else 1 - a.p_a
        won = (a.actual_joint_class < 3) if side == "A" else (a.actual_joint_class >= 3)
        rows.append(pd.DataFrame(dict(fight_id=a.fight_id.to_numpy(), fighter=a[name].to_numpy(), p=p.to_numpy(), won=won.to_numpy())))
    r = pd.concat(rows).merge(f[["fight_id", "fighter", "fw_replacement_in", "fw_short_notice_14", "fw_missed_weight", "opp_fw_missed_weight"]],
                              on=["fight_id", "fighter"], how="inner")
    model = {}
    for c in ("fw_replacement_in", "fw_short_notice_14", "fw_missed_weight", "opp_fw_missed_weight"):
        g = r[r[c] == 1]
        model[c] = dict(n=int(len(g)), model_mean_p=round(float(g.p.mean()), 4), actual=round(float(g.won.mean()), 4))
    return dict(win_rates_2010_2026=out, learned_separate_2024_26_priced_vs_actual=model)


def main():
    ap = argparse.ArgumentParser()
    for k in ("joined", "dataset", "matrix", "refit", "ensemble", "dest"):
        ap.add_argument(k, type=Path)
    a = ap.parse_args()
    assert sha(a.matrix/"features.csv") == "4a95260040fda74e1793c4e0ae171fa5d63a270f0069eda42540166740f4079d"
    v1 = json.loads((a.refit/"feature_schema.json").read_text())["v1"]["static_columns"]
    x = pd.read_csv(a.matrix/"features.csv", usecols=KEY + v1, parse_dates=["date"])
    lab = pd.read_csv(a.matrix/"labels.csv", parse_dates=["date"])
    fw, known = build(a.joined, a.dataset, lab[KEY].assign(date=lab.date.dt.strftime("%Y-%m-%d")))
    f = pd.concat([x, lab[["event", "opponent", "win", "fight_method"]], fw], axis=1)
    f = f.sort_values(["date", "fight_id", "fighter"], kind="stable").reset_index(drop=True)
    A, B = f.iloc[::2].index, f.iloc[1::2].index
    assert (f.loc[A, "fight_id"].to_numpy() == f.loc[B, "fight_id"].to_numpy()).all()
    for c in FW[:6]:
        f["opp_" + c] = np.nan
        f.loc[A, "opp_" + c] = f.loc[B, c].to_numpy(); f.loc[B, "opp_" + c] = f.loc[A, c].to_numpy()
    block = FW + ["opp_" + c for c in FW[:6]]
    assert len(block) == 14
    pair = lambda c: np.repeat((f.loc[A, c].fillna(0).to_numpy() + f.loc[B, c].fillna(0).to_numpy()) > 0, 2)
    f["any_repl"], f["any_miss"], f["cw"] = pair("fw_replacement_in"), pair("fw_missed_weight"), pair("fw_catchweight")
    desc = descriptive(f, a.ensemble)
    with threadpool_limits(1):
        prim = primary(f, v1, block)
        follow = primary(f, v1, block, winner_only=True)
    a.dest.mkdir(parents=True, exist_ok=False)
    res = dict(schema="WSHLX_FIGHT_WEEK_RESULT_V1", config_sha256=sha(CFG), joined_sha256=sha(a.joined),
               coverage=dict(known_rows=int(known.sum()), rows=len(known), block=block,
                             nonmissing={c: int(f[c].notna().sum()) for c in block}),
               descriptive=desc, primary=prim, follow_up_winner_only=follow, production_changes=False, prospective_credit=0)
    (a.dest/"manifest.json").write_text(json.dumps(res, indent=1, allow_nan=False, default=float) + "\n")
    print("FW_DESC", json.dumps(desc))
    show = {k: dict(winner=v["winner_hits"], winner_ll=round(v["winner_logloss"], 4), exact=v["exact_hits"], dc=v["dc_hits"],
                    ll=round(v["logloss"], 4), sub=v["methods"]["SUB"]["exact_hits"], sub_groups=v["subgroups"]) for k, v in prim["arms"].items()}
    fs = follow["arms"]["v1_plus_fight_week"]
    print("FW_FOLLOWUP", json.dumps(dict(winner=fs["winner_hits"], winner_ll=round(fs["winner_logloss"], 4), exact=fs["exact_hits"], dc=fs["dc_hits"],
          ll=round(fs["logloss"], 4), sub=fs["methods"]["SUB"]["exact_hits"], sub_groups=fs["subgroups"])),
          json.dumps({k: follow[k] for k in ("exact_ci", "winner_logloss_delta_ci", "winner_hit_delta_ci", "checks", "advance")}))
    print("FW_PRIMARY", json.dumps(show), json.dumps({k: prim[k] for k in ("exact_ci", "winner_logloss_delta_ci", "winner_hit_delta_ci", "checks", "advance")}))


if __name__ == "__main__":
    main()
