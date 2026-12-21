"""Manual, price-free preparation of the existing three-view panel for the 2027 journal.

Rehearsals use the same inference and assembly code with a permanent fixture label.
An output directory alone is never proof of a live publication.
"""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import argparse
import json

import pandas as pd

import rebuild_v027 as rb
from prepare_2027_sources import attach_profiles, verified_tables
from refit_reference_identity_corrected import rebuild
from refit_ufc335_research_heads import load as training_snapshot
from run_refreshed_three_view_card import batch_historical
from season_2027 import load
from wshlx_ufc.season_board import check_evidence
from wshlx_ufc import fight_week
from smoke_legacy_stage_a_refreshed_history import ARTIFACTS, infer_row, models
from wshlx_ufc.nonperformance import activity_dates_from_raw
from wshlx_ufc.season_inputs import lineup, provenance, normalize_panel
from wshlx_ufc.season_markets import ROOT, check, digest, odds_blind, text, utc
from wshlx_ufc.stage_a_assembly import assemble_row
from wshlx_ufc.simulation import simulate_joint_outcomes

REG = ROOT/"research/config/2027_manual_stage_a_v1.json"
DATA = ROOT/"reports/model_health/2026-12-15_UFC335_DATASET_VERIFIED_DECISION.json"


def encoded(data):
    return (json.dumps(data, indent=2, allow_nan=False)+"\n").encode()


def review_for(matches, inputs, review):
    odds_blind(review)
    check(set(review) == {"event_id","input_manifest_sha256","weigh_in_source","fights"}
          and review["event_id"] == inputs["event_id"]
          and review["input_manifest_sha256"] == digest(inputs), "review does not match lineup")
    provenance(review["weigh_in_source"], inputs["as_of_utc"])
    base = {"profile_ids", "rounds", "weight_class", "research_reason", "downgrade_reason", "source", "confirmed"}
    for item, (x,y,n,wc) in zip(review["fights"], matches, strict=True):
        check(set(item) in (base, base | {"fight_week"})
              and item["confirmed"] is True and item["profile_ids"] == [x,y]
              and type(item["rounds"]) is int and (item["rounds"],item["weight_class"]) == (n,wc),
              "unconfirmed bout, weigh-in change or stale review")
        text(item["research_reason"])
        if item["downgrade_reason"] is not None:
            text(item["downgrade_reason"])
        provenance(item["source"], inputs["as_of_utc"])
        if "fight_week" in item:
            fight_week.validate(item["fight_week"], provenance, inputs["as_of_utc"])


def build(dataset, current, inputs, review, *, rehearsal_time=None):
    reg = load(REG)
    fixture = inputs["scope"] == "FIXTURE"
    check(fixture == (rehearsal_time is not None), "fixture clock isolation")
    now = lambda: utc(rehearsal_time) if fixture else datetime.now(timezone.utc)
    check(utc(inputs["as_of_utc"]) <= now() < utc(inputs["first_fight_utc"]), "outside forecast window")
    profiles, matches = lineup(inputs)
    review_for(matches, inputs, review)
    hashes = {k:v[1] for k,v in ARTIFACTS.items()}
    check(hashes == reg["model_hashes"] and digest(DATA.read_bytes()) == reg["dataset_receipt_sha256"],
          "unregistered model or data lineage")
    history = inputs["history"]
    check(history["training_through"] == reg["baseline_through"], "incorrect source baseline")
    original, _ = training_snapshot(dataset, reg["dataset_manifest_sha256"])
    tables = verified_tables(current, original, history, inputs["event"])
    t, audit = attach_profiles(tables, profiles)
    # Reference uses a normalized name key. Confirm it still has one archive owner.
    owners = Counter(rb.norm_name(n) for n in t["fighters"].FIGHTER)
    for p in profiles.values():
        check(owners[rb.norm_name(p["name"])] == 1, "ambiguous normalized model name")
    day = pd.Timestamp(inputs["event_date"], tz="UTC")
    old = rb.TRAINING_CUTOFF
    try:
        rb.TRAINING_CUTOFF = pd.Timestamp(history["history_through"],tz="UTC")+pd.Timedelta(days=1)
        fights, stats, static = rb.load_fights(current)
    finally:
        rb.TRAINING_CUTOFF = old
    check(fights.event_date.max() < day, "current event in performance history")
    _, prior, coverage = rebuild(fights, rb.aggregate_fight_stats(fights,stats), static)
    # Apply only the source-verified missing fields to the query, never to training rows.
    query = rb.build_static(t["fighters"])
    for fid, info in audit.items():
        p = profiles[fid]
        key = rb.norm_name(p["name"])
        for column in ("height", "reach"):
            if column in info["filled"]:
                query[key][column+"_inches"] = p[column]
    activity = activity_dates_from_raw(current)
    check(max(activity.values()) < day, "future activity")
    rows = [dict(names=(profiles[x]["name"],profiles[y]["name"]), rounds=n, weight_class=wc)
            for x,y,n,wc in matches]
    saved = models()
    # This native function checks all three Historical outputs under changed query labels.
    h = batch_historical(t, rows, day, {k:saved["historical_"+k] for k in ("winner","method","timing")})
    raw, final = [], []
    for i,(row,v,match,r) in enumerate(zip(rows,h,matches,review["fights"],strict=True),1):
        ids = match[:2]
        f = infer_row(i,row,day,prior,query,activity,saved,v)
        f["historical_shadow"]["joint_sim_10000"] = simulate_joint_outcomes(
            v["joint_method"], trials=10000, seed=121226+i)
        f["identities"] = [dict(ufcstats_profile_id=fid,source_name=profiles[fid]["name"],
                           display_name=inputs["fights"][i-1][side]["name"],
                           regional_id=profiles[fid]["regional_id"]) for side,fid in zip("ab",ids)]
        f["scheduled_rounds"] = row["rounds"]
        f["verified_ufc_counts"] = {side:profiles[fid]["prior_ufc_bouts"] for side,fid in zip("ab",ids)}
        raw.append(f)
        z = assemble_row(f, provisional=False, research_reason=r["research_reason"],
                         manual_downgrade_reason=r["downgrade_reason"])
        z["identities"] = f["identities"]
        z["research_source"] = r["source"]
        if "fight_week" in r:
            # Informational only: attached after the frozen pick is assembled.
            z = fight_week.attach(z, r["fight_week"], {"a": z["a"], "b": z["b"]})
        final.append(z)
    common = dict(scope=inputs["scope"], event=inputs["event"], event_date=inputs["event_date"],
                  first_fight_utc=inputs["first_fight_utc"], history_through=history["history_through"],
                  odds_used=False, bet_authorized=False)
    raw_bytes = encoded(dict(**common, schema="WSHLX_MANUAL_NATIVE_2027_V1", mode="legacy",
        model_hashes=hashes, registration_sha256=digest(REG.read_bytes()), input_manifest_sha256=digest(inputs),
        dataset_hashes=history["files"], profile_audit=audit, performance_coverage=coverage, fights=raw))
    at = now().isoformat()
    final_bytes = encoded(dict(**common, schema="WSHLX_MANUAL_STAGE_A_2027_V1", stage_a_frozen=True,
        run_kind="FIXTURE_STAGE_A" if fixture else "OFFICIAL_STAGE_A", frozen_at_utc=at,
        raw_model_sha256=digest(raw_bytes), review=review, fights=final))
    normalize_panel(raw_bytes,final_bytes,inputs,at,fixture=fixture)
    check(now() < utc(inputs["first_fight_utc"]), "late build")
    return {"stage_a_model_raw_three_view.json":raw_bytes, "stage_a_final_selection.json":final_bytes,
            "inputs.json":encoded(inputs)}


def main():
    cli = argparse.ArgumentParser()
    for field in ("dataset","current","inputs","review","evidence","output"):
        cli.add_argument("--"+field, type=Path, required=True)
    args = cli.parse_args()
    inputs, review = load(args.inputs), load(args.review)
    check(inputs["scope"] == "LIVE" and not args.output.resolve().is_relative_to(ROOT),
          "verified inputs and fresh external output required")
    check_evidence([inputs,review], args.evidence)
    files = build(args.dataset, args.current, inputs, review)
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name, data in files.items():
        with (args.output/name).open("xb") as fp:
            fp.write(data)
    check(datetime.now(timezone.utc) < utc(inputs["first_fight_utc"]), "late output")
    print("STAGE_A_AWAITING_INDEPENDENT_PUBLICATION", json.dumps({k:digest(v) for k,v in files.items()}))


if __name__ == "__main__":
    main()
