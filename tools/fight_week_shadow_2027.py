"""Fight-week winner shadow column (research/config/2027_fight_week_winner_shadow_v1.json).

fit:     train the frozen 2027 version on all fights 2001-01-01..2026-12-12 and write the artifact.
predict: six-state joint for a card from V1 static rows (comprehensive shadow assemble()) plus
         operator-confirmed fight-week facts. Never an official pick; shadow column only.
"""
import argparse, hashlib, json, sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_offseason_grappling_count_ablation import fit, predict, METHODS  # noqa: E402
from benchmark_2027_fight_week import FW, KEY, build as build_history, limit, ALT  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT/"research/config/2027_fight_week_winner_shadow_v1.json"
NAME = "fight_week_winner_shadow_v1"
BLOCK = FW + ["opp_" + c for c in FW[:6]]
JOINT = ["A_KO", "A_SUB", "A_DEC", "B_KO", "B_SUB", "B_DEC"]


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fit_artifact(joined, dataset, matrix, refit, out):
    assert sha(matrix/"features.csv") == "4a95260040fda74e1793c4e0ae171fa5d63a270f0069eda42540166740f4079d"
    v1 = json.loads((refit/"feature_schema.json").read_text())["v1"]["static_columns"]
    x = pd.read_csv(matrix/"features.csv", usecols=KEY + v1, parse_dates=["date"])
    lab = pd.read_csv(matrix/"labels.csv", parse_dates=["date"])
    fw, _ = build_history(joined, dataset, lab[KEY].assign(date=lab.date.dt.strftime("%Y-%m-%d")))
    f = pd.concat([x, lab[["opponent", "win", "fight_method"]], fw], axis=1)
    f = f.sort_values(["date", "fight_id", "fighter"], kind="stable").reset_index(drop=True)
    A, B = f.index[::2], f.index[1::2]
    assert (f.loc[A, "fight_id"].to_numpy() == f.loc[B, "fight_id"].to_numpy()).all()
    for c in FW[:6]:
        f["opp_" + c] = np.nan
        f.loc[A, "opp_" + c] = f.loc[B, c].to_numpy(); f.loc[B, "opp_" + c] = f.loc[A, c].to_numpy()
    assert f.date.max() <= pd.Timestamp("2026-12-12") and f.date.min() >= pd.Timestamp("2001-01-01")
    with threadpool_limits(1):
        winner = fit(f[v1 + BLOCK], f.win)
        w = f[f.win == 1]
        method = fit(w[v1], w.fight_method)
    out.mkdir(parents=True, exist_ok=False)
    joblib.dump(dict(name=NAME, winner=winner, method=method, v1=v1, block=BLOCK), out/"model.joblib")
    man = dict(schema="WSHLX_FIGHT_WEEK_SHADOW_ARTIFACT_V1", name=NAME, config_sha256=sha(CFG),
               model_sha256=sha(out/"model.joblib"), training_fights=len(f)//2, training_rows=len(f),
               training_from=str(f.date.min().date()), training_through=str(f.date.max().date()),
               joined_sha256=sha(joined), features_sha256=sha(matrix/"features.csv"),
               v1_columns=len(v1), block=BLOCK, method_classes=list(map(str, method[-1].classes_)),
               production_changes=False, prospective_credit=0)
    (out/"manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    return man


def load_artifact(path):
    man = json.loads((path/"manifest.json").read_text())
    assert sha(path/"model.joblib") == man["model_sha256"] and man["config_sha256"] == sha(CFG), "artifact or config drift"
    return joblib.load(path/"model.joblib"), man


def card_block(rows, facts, results, event_date, weight_class):
    """Perspective rows (fighter, opponent) -> 14 fight-week inputs. facts: (a,b) -> review block or None."""
    hist = results.copy()
    hist["EVENT"] = hist.EVENT.str.strip()
    prev = {}
    if len(hist):
        ab = hist.BOUT.str.strip().str.split(r"\s+vs\.\s+", regex=True, expand=True)
        long = pd.concat([pd.DataFrame(dict(fighter=ab[i].str.strip(), date=hist.DATE, lim=hist.WEIGHTCLASS.map(limit))) for i in (0, 1)])
        long = long[pd.to_datetime(long.date) < pd.Timestamp(event_date)].sort_values(["fighter", "date"])
        prev = long.groupby("fighter").lim.last().to_dict()
    out = []
    for r in rows.itertuples(index=False):
        key = (r.fighter, r.opponent) if (r.fighter, r.opponent) in facts else (r.opponent, r.fighter)
        fw = facts.get(key)
        me, op = (("a", "b") if key == (r.fighter, r.opponent) else ("b", "a"))
        v = dict.fromkeys(BLOCK, np.nan)
        cur = limit(weight_class[key])
        v["fw_class_change_lbs"] = cur - prev.get(r.fighter, np.nan)
        if fw is not None:
            for tag, side in (("", me), ("opp_", op)):
                s = fw[side]
                v[tag + "fw_replacement_in"] = float(s["replacement"])
                nd = s["notice_days"]
                v[tag + "fw_short_notice_14"] = float(bool(s["replacement"] and nd is not None and nd <= 14))
                v[tag + "fw_short_notice_28"] = float(bool(s["replacement"] and nd is not None and nd <= 28))
                if fw["weigh_ins_complete"]:
                    v[tag + "fw_missed_weight"] = float(s["missed_weight"])
                    v[tag + "fw_lbs_over"] = (s["lbs_over"] if s["lbs_over"] is not None else np.nan) if s["missed_weight"] else 0.0
                v[tag + "fw_catchweight"] = float(fw["catchweight_lbs"] is not None)
            v["fw_altitude"] = np.nan if fw["altitude_1200m"] is None else float(fw["altitude_1200m"])
        out.append(v)
    return pd.DataFrame(out, columns=BLOCK)


def predict_card(model, rows, block):
    """rows: perspective pairs (A row then B row) with V1 columns. Returns six-state joint per fight."""
    x = pd.concat([rows[model["v1"]].reset_index(drop=True), block.reset_index(drop=True)], axis=1)
    wp = predict(model["winner"], x[model["v1"] + model["block"]], [0, 1])[:, 1].reshape(-1, 2)
    p = (wp[:, 0] + 1 - wp[:, 1])/2
    m = predict(model["method"], x[model["v1"]], list(METHODS)).reshape(-1, 2, 3)
    q = np.c_[p[:, None]*m[:, 0], (1 - p[:, None])*m[:, 1]]
    assert np.allclose(q.sum(1), 1)
    return q


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    for k in ("joined", "dataset", "matrix", "refit", "out"):
        f.add_argument(k, type=Path)
    a = ap.parse_args()
    if a.cmd == "fit":
        print("FW_SHADOW_ARTIFACT", json.dumps(fit_artifact(a.joined, a.dataset, a.matrix, a.refit, a.out)))


if __name__ == "__main__":
    main()
