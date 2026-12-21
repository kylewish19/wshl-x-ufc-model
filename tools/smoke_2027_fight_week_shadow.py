"""Hypothetical-card smoke for the fight-week winner shadow. No real picks, no credit."""
import argparse, copy, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_2027_comprehensive_stage_a_shadow import load_context, validate  # noqa: E402
from future_comprehensive_features import assemble  # noqa: E402
from fight_week_shadow_2027 import load_artifact, card_block, predict_card, JOINT  # noqa: E402
from wshlx_ufc.season_inputs import provenance  # noqa: E402
from wshlx_ufc import fight_week  # noqa: E402

SRC = dict(reference="synthetic-test", sha256="0"*64, observed_at_utc="2026-12-31T12:00:00Z", verified=True)


def side(**k):
    return dict(dict(replacement=False, notice_days=None, missed_weight=False, lbs_over=None), **k)


def run(ctx, model, card, facts):
    cut = ctx["ref"]["history_through"]
    matches = validate(card, cut)
    q, _, ids, _, _ = assemble(ctx["t"], ctx["raw"], card["event_date"], matches, ctx["blocks"], cut)
    rows = pd.concat([ids[["fighter", "opponent"]].reset_index(drop=True), q.reset_index(drop=True)], axis=1)
    res = ctx["t"]["results"].copy(); ev = ctx["t"]["events"].copy()
    res["EVENT"], ev["EVENT"] = res.EVENT.str.strip(), ev.EVENT.str.strip()
    res = res.merge(ev[["EVENT", "DATE"]], on="EVENT", how="inner")
    wc = {(f["a"], f["b"]): f["weight_class"] for f in card["fights"]}
    for fw in facts.values():
        if fw is not None:
            fight_week.validate(fw, provenance, "2026-12-31T12:00:00Z")
    block = card_block(rows, facts, res, card["event_date"], wc)
    q6 = predict_card(model, rows, block)
    out = {}
    for i, r in enumerate(rows.iloc[::2].itertuples(index=False)):
        out[frozenset((r.fighter, r.opponent))] = (r.fighter, dict(zip(JOINT, q6[i].tolist())))
    return out


def p_of(out, a, b):
    first, j = out[frozenset((a, b))]
    pa = j["A_KO"] + j["A_SUB"] + j["A_DEC"]
    return pa if first == a else 1 - pa


def main():
    ap = argparse.ArgumentParser()
    for k in ("dataset", "matrix", "refit", "artifact"):
        ap.add_argument(k, type=Path)
    a = ap.parse_args()
    ctx = load_context(a.dataset, a.matrix, a.refit)
    model, man = load_artifact(a.artifact)
    lab = pd.read_csv(a.matrix/"labels.csv", parse_dates=["date"])
    res = ctx["t"]["results"]
    late = lab[lab.date >= "2026-11-01"].iloc[::2]
    used, fights = set(), []
    for r in late.itertuples(index=False):
        if {r.fighter, r.opponent} & used:
            continue
        m = res[res.BOUT.str.contains(r.fighter, regex=False) & res.BOUT.str.contains(r.opponent, regex=False)]
        if len(m) != 1 or "catch" in m.WEIGHTCLASS.iloc[0].lower() or "title" in m.WEIGHTCLASS.iloc[0].lower():
            continue
        fights.append(dict(a=r.fighter, b=r.opponent, rounds=3, weight_class=m.WEIGHTCLASS.iloc[0].strip()))
        used |= {r.fighter, r.opponent}
        if len(fights) == 3:
            break
    card = dict(schema="WSHLX_SHADOW_CARD_V1", hypothetical=True, event="SYNTHETIC TEST ONLY", event_date="2027-01-01",
                as_of_utc="2026-12-31T12:00:00Z", first_fight_utc="2027-01-01T12:00:00Z", fights=fights)
    none = {(f["a"], f["b"]): None for f in fights}
    quiet = {(f["a"], f["b"]): dict(a=side(), b=side(), catchweight_lbs=None, altitude_1200m=False, weigh_ins_complete=True, source=SRC) for f in fights}
    short = copy.deepcopy(quiet); k0 = (fights[0]["a"], fights[0]["b"]); short[k0]["a"] = side(replacement=True, notice_days=6)
    miss = copy.deepcopy(quiet); miss[k0]["a"] = side(missed_weight=True, lbs_over=4.0)
    pre = {k: dict(v, weigh_ins_complete=False, a=side(missed_weight=None), b=side(missed_weight=None)) for k, v in quiet.items()}
    r_none, r_quiet, r_short, r_miss, r_pre = (run(ctx, model, card, x) for x in (none, quiet, short, miss, pre))
    again = run(ctx, model, card, quiet)
    assert again == r_quiet, "repeat differs"
    rev = copy.deepcopy(card)
    for f in rev["fights"]:
        f["a"], f["b"] = f["b"], f["a"]
    rfacts = {(b, a): (None if v is None else dict(v, a=v["b"], b=v["a"])) for (a, b), v in short.items()}
    r_rev = run(ctx, model, rev, rfacts)
    for f in fights:
        assert abs(p_of(r_short, f["a"], f["b"]) - p_of(r_rev, f["a"], f["b"])) < 1e-12, "orientation"
    a0, b0 = k0
    report = dict(schema="WSHLX_FIGHT_WEEK_SHADOW_SMOKE_V1", artifact=man["model_sha256"], fights=[(f["a"], f["b"], f["weight_class"]) for f in fights],
                  p_first_fighter=dict(no_facts=p_of(r_none, a0, b0), quiet_week=p_of(r_quiet, a0, b0),
                                       short_notice_6_days=p_of(r_short, a0, b0), missed_weight_4lb=p_of(r_miss, a0, b0),
                                       before_weigh_ins=p_of(r_pre, a0, b0)),
                  repeat_identical=True, orientation_invariant=True, hypothetical=True, real_card_predictions=0, prospective_credit=0)
    assert report["p_first_fighter"]["short_notice_6_days"] < report["p_first_fighter"]["quiet_week"]
    assert report["p_first_fighter"]["missed_weight_4lb"] < report["p_first_fighter"]["quiet_week"]
    print("FW_SHADOW_SMOKE", json.dumps(report))


if __name__ == "__main__":
    main()
