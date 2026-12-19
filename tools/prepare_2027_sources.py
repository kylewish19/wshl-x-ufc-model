"""Verified inference inputs for the fixed comprehensive shadow. No training or live release."""
from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from wshlx_ufc.historical_data import (SOURCE_FILENAMES, bout, normalize_events, normalize_fighters,
                                     txt, load_source_files)
from wshlx_ufc.division_history_shadow import division
from wshlx_ufc.season_inputs import lineup, provenance
from wshlx_ufc.season_markets import check, digest, text, odds_blind, utc
from wshlx_ufc import strike_position_style
from audit_worldwide_mma_history_v4 import prior
from benchmark_worldwide_mma_winner_v4 import features, EXTRA
from future_comprehensive_features import assemble
from refit_2027_comprehensive_shadow import component, inputs, encode_tables
from run_2027_comprehensive_stage_a_shadow import generate, selection, JOINT


def verified_tables(directory, original, history, event):
    """The caller supplies a complete new snapshot. Compare every old row before inference."""
    root = Path(directory)
    observed = {name: digest((root/name).read_bytes()) for name in SOURCE_FILENAMES.values()}
    check(observed == history["files"], "history file drift")
    t = load_source_files(root)
    for key, df in t.items():
        before = original[key]
        check(list(df) == list(before) and len(df) >= len(before), "table layout changed")
        pd.testing.assert_frame_equal(before, df.iloc[:len(before)], check_dtype=False,
                                      check_exact=True, check_like=False)
    events = normalize_events(t["events"])
    check(events.date.notna().all() and str(events.date.max().date()) == history["history_through"]
          and event not in set(events.event), "source includes query or invalid history")
    old = set(normalize_events(original["events"]).event)
    new_days = t["events"].iloc[len(original["events"]):]
    new = set(new_days.EVENT.map(txt))
    check(len(new) == len(new_days) and not old.intersection(new) and
          (events.loc[events.event.isin(new), "date"] > pd.Timestamp(history["training_through"])).all(),
          "duplicate or backdated event")
    results = t["results"].iloc[len(original["results"]):]
    stats = t["stats"].iloc[len(original["stats"]):]
    check(set(results.EVENT.map(txt)) == new and set(stats.EVENT.map(txt)) <= new,
          "orphan event, unrecorded result or historical rewrite")
    participants = {}
    roster = set(t["fighters"].FIGHTER.map(txt))
    for row in results.itertuples():
        key, pair = (txt(row.EVENT), txt(row.BOUT)), bout(row.BOUT)
        check(pair and len(set(pair)) == 2 and set(pair) <= roster and key not in participants
              and all(n.casefold() != "bruno silva" for n in pair), "new bout identity")
        participants[key] = set(pair)
    seen = set()
    for row in stats.itertuples():
        key, name = (txt(row.EVENT), txt(row.BOUT)), txt(row.FIGHTER)
        rid = (key, name, txt(row.ROUND))
        check(key in participants and name in participants[key] and rid not in seen, "orphan/duplicate stat")
        seen.add(rid)
    return t


def attach_profiles(t, profiles):
    """Use exact, source-confirmed profiles. Fill only missing values on an in-memory copy."""
    frame = t["fighters"].copy()
    counts = Counter(n for b in t["results"].BOUT for n in (bout(b) or ()))
    audit = {}
    for fid, p in profiles.items():
        name = p["name"]
        check(counts[name] == p["prior_ufc_bouts"], "source UFC count mismatch")
        names = frame.FIGHTER.map(txt).str.casefold() == name.casefold()
        ids = frame.URL.map(txt).str.rstrip("/").str.rsplit("/", n=1).str[-1] == fid
        check(not any(counts[alias] for alias in p["aliases"] if alias != name), "history split by alias")
        if names.any() or ids.any():
            check(names.sum() == ids.sum() == 1 and (names & ids).sum() == 1, "ambiguous profile mapping")
            index = frame.index[ids][0]
            check(txt(frame.at[index,"FIGHTER"]) == name, "profile name drift")
            source = "existing"
        else:
            check(not counts[name], "existing history requires original identity")
            index = len(frame)
            frame.loc[index] = {"FIGHTER": name, "URL": "https://ufcstats.com/fighter-details/"+fid}
            source = "new"
        known = normalize_fighters(frame.loc[[index]]).iloc[0]
        filled, unknown = [], []
        for k in ("height","reach","stance","dob"):
            value = p[k]
            old = known[k]
            if pd.isna(old) or old in ("", "--"):
                if value is None:
                    unknown.append(k)
                    continue
                frame.at[index, k.upper()] = str(value)
                filled.append(k)
            elif value is not None:
                check(old == (pd.Timestamp(value) if k == "dob" else value), "physical overwrite")
        audit[fid] = dict(origin=source, filled=filled, missing=unknown, count=counts[name],
                          source_sha256=p["source"]["sha256"])
    return dict(t, fighters=frame), audit


def regional_pair(regional, profiles, ids, data):
    """Supply both verified 16-vectors or neither. Never impute a missing identity."""
    pair = []
    if any(fid not in regional for fid in ids):
        return None
    x, y = (profiles[fid]["regional_id"] for fid in ids)
    if not x or not y or x == y:
        return None
    for fid in ids:
        item, p = regional[fid], profiles[fid]
        if (item.get("profile_id") != fid or item.get("regional_id") != p["regional_id"] or
                item.get("identity_verified") is not True or item.get("complete") is not True):
            return None
        provenance(item["source"], data["as_of_utc"])
        odds_blind(item)
        records = item["rows"]
        if digest(records) != item["rows_sha256"]:
            return None
        rows = sorted(records, key=lambda r: (r["date"], r["sequence"]))
        if len({(r["date"],r["sequence"]) for r in rows}) != len(rows):
            return None
        for r in rows:
            if (set(r) != {"date","sequence","promotion","result","method"} or
                    r["result"] not in ("W","L","D","NC") or not text(r["promotion"]) or
                    date.fromisoformat(r["date"]) >= min(date.fromisoformat(data["event_date"]),
                                                        utc(data["as_of_utc"]).date())):
                return None
        if sum(r["promotion"].upper() == "UFC" for r in rows) != p["prior_ufc_bouts"]:
            return None
        pair.append(features(prior(rows, data["event_date"]), verified=True))
    return pair


def prepare(ctx, directory, data):
    profiles, matches = lineup(data)
    check(data["history"]["training_through"] == ctx["ref"]["history_through"],
          "training version mismatch")
    t = verified_tables(directory, ctx["t"], data["history"], data["event"])
    t, audit = attach_profiles(t, profiles)
    for _, _, _, wc in matches:
        check(division(wc) is not None, "unsupported division, hold shadow")
    pairings = [(profiles[x]["name"], profiles[y]["name"], n, wc) for x,y,n,wc in matches]
    raw = strike_position_style.parse_rows(Path(directory)/SOURCE_FILENAMES["stats"])
    return dict(ctx, t=t, raw=raw), pairings, audit


def matched_regional(ctx, data, regional):
    """Apply the saved compact pair with its original column order and frozen encoders."""
    profiles, matches = lineup(data)
    output, wanted, vecs = [], [], {}
    for x,y,n,wc in matches:
        pair = regional_pair(regional, profiles, (x,y), data)
        row = dict(ids=[x,y], status="UNAVAILABLE_UNVERIFIED_FUTURE_SOURCE")
        if pair is not None:
            a,b = profiles[x]["name"], profiles[y]["name"]
            wanted.append((a,b,n,wc))
            vecs[a],vecs[b] = pair
            row.update(status="PAIRED_SHADOW", sources=[digest(regional[x]), digest(regional[y])])
        output.append(row)
    if not wanted:
        return output
    q,b,ids,_,_ = assemble(ctx["t"], ctx["raw"], data["event_date"], wanted, ctx["blocks"],
                          data["history"]["history_through"])
    rate = encode_tables(b, ctx["table"])
    columns = ["reg_"+s+k for s in ("","opp_") for k in EXTRA]
    matrix = np.stack([np.r_[vecs[r.fighter],vecs[r.opponent]] for r in ids.itertuples()])
    q = pd.concat([q, pd.DataFrame(matrix, columns=columns)], axis=1)
    for arm in ("compact_control","compact_regional"):
        plan = ctx["schema"][arm]
        if arm.endswith("_regional"):
            check(plan["static_columns"][-32:] == columns, "regional schema drift")
        x = inputs(q, rate, plan["static_columns"], plan["rate_indices"])
        _, joints = component(ctx["saved"]["components"], arm, x)
        byname = {r.fighter: (j, r.opponent) for j, r in enumerate(ids.iloc[::2].itertuples())}
        for row in output:
            if row["status"] != "PAIRED_SHADOW":
                continue
            a,b = [profiles[k]["name"] for k in row["ids"]]
            i,opp = byname[a] if a in byname else byname[b]
            check(opp == (b if a in byname else a), "regional pairing")
            joint = joints[i] if a in byname else joints[i][[3,4,5,0,1,2]]
            row[arm] = dict(joint=dict(zip(JOINT, joint.tolist())), selection=selection(joint, (a,b)))
    return output


def shadow(ctx, directory, data, regional):
    """Carry existing model settings forward on updated history. Never issue a live lock here."""
    updated, matches, audit = prepare(ctx, directory, data)
    # The existing generator uses ref.history_through only as a feature cutoff.
    # Keep the training metadata and tables untouched, pass a distinct query context.
    cutoff = data["history"]["history_through"]
    query = dict(updated, ref=dict(ctx["ref"], history_through=cutoff))
    card = dict(schema="WSHLX_SHADOW_CARD_V1", hypothetical=True, event=data["event"],
                event_date=data["event_date"], as_of_utc=data["as_of_utc"],
                first_fight_utc=data["first_fight_utc"],
                fights=[dict(a=a,b=b,rounds=n,weight_class=wc) for a,b,n,wc in matches])
    result = generate(card, query)
    paired = matched_regional(updated, data, regional)
    return dict(schema="WSHLX_UPDATED_INFERENCE_SHADOW_V1", scope=data["scope"], profiles=audit,
                source_sha256=digest(data), model_files=ctx["ref"]["files"], regional=paired,
                original_training_through=ctx["ref"]["history_through"], inference_through=cutoff,
                shadow=result, production_changes=False, prospective_credit=0)
