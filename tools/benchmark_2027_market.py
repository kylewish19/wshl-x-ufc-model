"""Registered descriptive benchmark: archived odds-blind forecasts vs market prices.

research/config/2027_market_benchmark_v1.json. Nothing is fitted to odds; no model, selection
or Stage A change. Hypothetical flat-unit results at non-FanDuel recorded prices; no credit.
"""
import argparse, hashlib, json, re, sys, unicodedata
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_offseason_grappling_count_ablation import paired_ci  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT/"research/config/2027_market_benchmark_v1.json"
JOINT = ["A_KO", "A_SUB", "A_DEC", "B_KO", "B_SUB", "B_DEC"]
M = ["KO", "SUB", "DEC"]
EDGES = [None, 0.0, 0.03, 0.05, 0.10]
BAD_METHOD_YEARS = [2025, 2026]  # >5% internally inconsistent method prices in source (amendment)


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().casefold()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s)).strip()


def implied(a):
    a = np.asarray(a, float)
    return np.where(a > 0, 100/(a + 100), -a/(-a + 100))


def profit(a):
    a = np.asarray(a, float)
    return np.where(a > 0, a/100, 100/-a)


def load(ens, uud):
    f = pd.read_csv(ens/"forecasts.csv", parse_dates=["date"])
    assert sha(ens/"forecasts.csv") == json.loads(CFG.read_text())["forecasts"]["forecasts_sha256"]
    u = pd.read_csv(uud/"ufc-master.csv")
    u["date"] = pd.to_datetime(u.date)
    u["key"] = u.date.dt.strftime("%Y-%m-%d") + "|" + [" | ".join(sorted((norm(a), norm(b)))) for a, b in zip(u.R_fighter, u.B_fighter)]
    dup = u.key.duplicated(keep=False)
    u = u[~dup].set_index("key")
    return f, u, int(dup.sum())


def join(g, u):
    g = g.sort_values(["date", "fight_id"]).reset_index(drop=True)
    key = g.date.dt.strftime("%Y-%m-%d") + "|" + [" | ".join(sorted((norm(a), norm(b)))) for a, b in zip(g.fighter, g.opponent)]
    hit = key.isin(u.index)
    m = u.reindex(key[hit]).reset_index(drop=True)
    g = g[hit].reset_index(drop=True)
    a_is_red = np.array([norm(x) == norm(r) for x, r in zip(g.fighter, m.R_fighter)])
    pick = lambda r, b: np.where(a_is_red, m[r].to_numpy(float), m[b].to_numpy(float))
    g["ml_a"], g["ml_b"] = pick("R_odds", "B_odds"), pick("B_odds", "R_odds")
    for k in M:
        lk = k.lower()
        g[f"o_A_{k}"] = pick(f"r_{lk}_odds", f"b_{lk}_odds"); g[f"o_B_{k}"] = pick(f"b_{lk}_odds", f"r_{lk}_odds")
    a_won = g.actual_joint_class.to_numpy() < 3
    mk_a_won = np.where(a_is_red, m.Winner.to_numpy() == "Red", m.Winner.to_numpy() == "Blue")
    agree = mk_a_won == a_won
    return g[agree].reset_index(drop=True), dict(rows=len(hit), matched=int(hit.sum()), winner_disagreement_excluded=int((~agree).sum()))


def flat(odds, won):
    odds, won = np.asarray(odds, float), np.asarray(won, bool)
    ok = np.isfinite(odds)
    o, w = odds[ok], won[ok]
    net = float(np.where(w, profit(o), -1).sum()) if len(o) else 0.0
    return dict(bets=int(len(o)), wins=int(w.sum()), losses=int((~w).sum()), units=round(net, 4),
                roi=round(net/len(o), 4) if len(o) else None, unpriced=int((~ok).sum()))


def analyze(g):
    y = g.actual_joint_class.to_numpy(int); n = len(g)
    q = g[JOINT].to_numpy(float); q /= q.sum(1, keepdims=True)
    p = g.p_a.to_numpy(float); a_won = y < 3
    out = {"n": n}
    # winner
    ml = g[["ml_a", "ml_b"]].to_numpy(float)
    ia, ib = implied(ml[:, 0]), implied(ml[:, 1]); over = ia + ib
    okml = np.isfinite(ml).all(1) & (over >= 1.0) & (over <= 1.12)
    mp = np.where(okml, ia/over, .5)
    s = okml
    our_side_a = p >= .5; mk_side_a = mp >= .5
    ll = lambda pr, w: -np.log(np.clip(np.where(w, pr, 1 - pr), 1e-12, 1))
    d = ll(p[s], a_won[s]) - ll(mp[s], a_won[s])
    dis = s & (our_side_a != mk_side_a)
    out["winner"] = dict(priced=int(s.sum()),
        ours_correct=int((our_side_a == a_won)[s].sum()), market_correct=int((mk_side_a == a_won)[s].sum()),
        ours_logloss=float(ll(p[s], a_won[s]).mean()), market_logloss=float(ll(mp[s], a_won[s]).mean()),
        ours_brier=float(((p[s] - a_won[s])**2).mean()), market_brier=float(((mp[s] - a_won[s])**2).mean()),
        logloss_delta_ci=paired_ci(g[s], d),
        disagreements=int(dis.sum()), disagreements_we_won=int((our_side_a == a_won)[dis].sum()),
        calibration=[dict(bucket=f"{lo:.2f}-{hi:.2f}", n=int(k.sum()), ours_mean=float(pp[k].mean()), market_mean=float(mm[k].mean()), won=float(ww[k].mean()))
                     for lo, hi in ((.5, .6), (.6, .7), (.7, .8), (.8, 1.01))
                     for pp, mm, ww in [(np.maximum(p[s], 1 - p[s]), np.where(our_side_a[s], mp[s], 1 - mp[s]), (our_side_a == a_won)[s])]
                     for k in [(pp >= lo) & (pp < hi)] if k.any()])
    # value bets on our moneyline side
    our_p = np.where(our_side_a, p, 1 - p); mk_p = np.where(our_side_a, mp, 1 - mp)
    our_odds = np.where(our_side_a, ml[:, 0], ml[:, 1]); won = our_side_a == a_won
    dog = mk_p < .5
    out["moneyline_units"] = {("all" if e is None else f"edge>{e}"): flat(our_odds[s & ((our_p - mk_p > e) if e is not None else True)],
                                                                         won[s & ((our_p - mk_p > e) if e is not None else True)]) for e in EDGES}
    out["moneyline_units_by_pick_type"] = {k: flat(our_odds[s & msk], won[s & msk]) for k, msk in (("our_pick_market_favorite", ~dog), ("our_pick_market_underdog", dog))}
    # winner + method
    mo = g[[f"o_{s_}_{k}" for s_ in "AB" for k in M]].to_numpy(float)
    imp = implied(mo); mli = implied(ml)
    with np.errstate(divide="ignore", invalid="ignore"):
        ra, rb = imp[:, :3].sum(1)/mli[:, 0], imp[:, 3:].sum(1)/mli[:, 1]
    six = imp.sum(1)
    okm = (np.isfinite(mo).all(1) & (ra >= .8) & (ra <= 1.6) & (rb >= .8) & (rb <= 1.6) & (six >= 1.05) & (six <= 1.40)
           & np.isin(g.date.dt.year.to_numpy(), BAD_METHOD_YEARS, invert=True))
    out["quality"] = dict(moneyline_kept=int(s.sum()), moneyline_dropped=int((~s).sum()), method_kept=int((okm & s).sum()))
    imp = np.where(np.isfinite(imp), imp, 1.0); mq = imp/imp.sum(1, keepdims=True)
    side = (~our_side_a).astype(int)
    ours = side*3 + q.reshape(-1, 2, 3)[np.arange(n), side].argmax(1)
    mside = (~mk_side_a).astype(int)
    mkt = mside*3 + mq.reshape(-1, 2, 3)[np.arange(n), mside].argmax(1)
    mk6 = mq.argmax(1)
    t = okm & okml
    six_ll = lambda Q: -np.log(np.clip(Q[np.arange(n), y], 1e-12, 1))
    dc = lambda sd, Q: (sd == y//3) & (Q.reshape(-1, 2, 3)[np.arange(n), sd].argmin(1) != y % 3)
    out["winner_method"] = dict(priced=int(t.sum()),
        ours_exact=int((ours == y)[t].sum()), market_exact=int((mkt == y)[t].sum()), market_max_of_six=int((mk6 == y)[t].sum()),
        ours_six_logloss=float(six_ll(q)[t].mean()), market_six_logloss=float(six_ll(mq)[t].mean()),
        six_logloss_delta_ci=paired_ci(g[t], six_ll(q)[t] - six_ll(mq)[t]),
        ours_dc=int(dc(side, q)[t].sum()), market_dc=int(dc(mside, mq)[t].sum()),
        by_method={k: dict(actual=int((y % 3 == i)[t].sum()), ours=int(((ours == y) & (y % 3 == i))[t].sum()),
                           market=int(((mkt == y) & (y % 3 == i))[t].sum())) for i, k in enumerate(M)},
        picks_by_method={k: dict(ours=int((ours % 3 == i)[t].sum()), market=int((mkt % 3 == i)[t].sum())) for i, k in enumerate(M)})
    ex_odds = mo[np.arange(n), ours]; ex_p = q[np.arange(n), ours]; ex_mp = mq[np.arange(n), ours]
    out["winner_method_units"] = {("all" if e is None else f"edge>{e}"): flat(ex_odds[t & ((ex_p - ex_mp > e) if e is not None else True)],
                                                                             (ours == y)[t & ((ex_p - ex_mp > e) if e is not None else True)]) for e in EDGES}
    out["by_year"] = {str(yr): dict(n=int(k.sum()), ours_winner=int((our_side_a == a_won)[k & s].sum()), market_winner=int((mk_side_a == a_won)[k & s].sum()),
                                    ours_exact=int((ours == y)[k & t].sum()), market_exact=int((mkt == y)[k & t].sum()))
                      for yr in sorted(g.date.dt.year.unique()) for k in [(g.date.dt.year == yr).to_numpy()]}
    out["by_format"] = {str(R): dict(n=int(k.sum()), ours_winner=int((our_side_a == a_won)[k & s].sum()), market_winner=int((mk_side_a == a_won)[k & s].sum()),
                                     ours_exact=int((ours == y)[k & t].sum()), market_exact=int((mkt == y)[k & t].sum()))
                        for R in (3, 5) for k in [(g.scheduled_rounds == R).to_numpy()]}
    return out


def main():
    ap = argparse.ArgumentParser()
    for k in ("ensemble", "uud", "dest"):
        ap.add_argument(k, type=Path)
    a = ap.parse_args()
    f, u, dups = load(a.ensemble, a.uud)
    res = dict(schema="WSHLX_MARKET_BENCHMARK_RESULT_V1", config_sha256=sha(CFG), market_file_sha256=sha(a.uud/"ufc-master.csv"),
               market_duplicate_keys_excluded=dups, arms={})
    for arm in ("learned_separate", "v1"):
        g, cov = join(f[f.arm == arm], u)
        res["arms"][arm] = dict(coverage=cov, **analyze(g))
    res.update(production_changes=False, prospective_credit=0, odds_used_in_forecasts=False)
    a.dest.mkdir(parents=True, exist_ok=False)
    (a.dest/"manifest.json").write_text(json.dumps(res, indent=1, allow_nan=False, default=float) + "\n")
    for arm, r in res["arms"].items():
        w, x = r["winner"], r["winner_method"]
        print(arm, json.dumps(r["coverage"]), "| winner", w["ours_correct"], "vs mkt", w["market_correct"], "of", w["priced"],
              "LL %.4f vs %.4f" % (w["ours_logloss"], w["market_logloss"]), "ci", [round(v, 4) for v in w["logloss_delta_ci"]],
              "| disagree", w["disagreements"], "we won", w["disagreements_we_won"])
        print("   exact", x["ours_exact"], "vs mkt", x["market_exact"], "(max6", x["market_max_of_six"], ") of", x["priced"],
              "| DC", x["ours_dc"], "vs", x["market_dc"], "| sixLL %.4f vs %.4f" % (x["ours_six_logloss"], x["market_six_logloss"]), x["by_method"])
        print("   ML units", json.dumps(r["moneyline_units"]), json.dumps(r["moneyline_units_by_pick_type"]))
        print("   W+M units", json.dumps(r["winner_method_units"]))


if __name__ == "__main__":
    main()
