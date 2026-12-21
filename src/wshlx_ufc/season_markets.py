"""2027 Stage B. Typed FanDuel outcomes only, separate from wager approval."""
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re

from .locks import canonical_json as encode
from .market_compatibility import MARKET_FAMILY_FOR_KIND as FAMILIES, validate_market_spec
from .stage_a_markets import joint, probability
from .two_tier_card import tier_for_odds, select_two_tier

ROOT = Path(__file__).resolve().parents[2]
POLICY_FILE = ROOT / "research/config/2027_ledger_policy_v1.json"
POLICY = json.loads(POLICY_FILE.read_bytes())
TIMING = ("total_rounds", "goes_distance", "round_to_start")
METHODS = ("KO_TKO", "SUB", "DEC")


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def text(s):
    check(isinstance(s, str) and s.strip() == s and s, "nonempty text required")
    return s


def digest(x):
    return hashlib.sha256(x if isinstance(x, bytes) else encode(x).encode()).hexdigest()


def fingerprint(x):
    check(re.fullmatch("[a-f0-9]{64}", text(x)), "SHA-256 required")
    return x


def utc(s):
    t = datetime.fromisoformat(text(s))
    check(t.tzinfo is not None and t.utcoffset() == timedelta(0), "explicit UTC required")
    return t


def evidence(ref, sha):
    text(ref)
    fingerprint(sha)


def profit(odds):
    tier_for_odds(odds)  # Existing American odds validation. Tier does not filter picks.
    return Fraction(odds, 100) if odds > 0 else Fraction(100, -odds)


def policy_hash():
    check(digest((ROOT / POLICY["directive"]).read_bytes()) == POLICY["directive_sha256"],
          "registered rules changed")
    return digest(POLICY_FILE.read_bytes())


def odds_blind(value):
    if isinstance(value, dict):
        for key, v in value.items():
            if key == "selected_pre_fanduel_prop_prices":
                check(v is True, "legacy pre-price diagnostic only")
            elif key == "odds_used":
                check(v is False, "odds in Stage A")
            else:
                check(not re.search(r"odds|price|bookmaker|sportsbook|fanduel|quoted|stake|"
                                    r"actual_joint_class|actual_state|actual_winner|result_label",
                                    key, re.I), "forbidden Stage A field " + key)
                odds_blind(v)
    elif isinstance(value, list):
        for item in value:
            odds_blind(item)


def market(spec, rounds):
    check(isinstance(spec, dict) and isinstance(spec.get("kind"), str), "typed outcome required")
    return validate_market_spec(spec, market_family=FAMILIES.get(spec["kind"]), scheduled_rounds=rounds)


def bout_key(event_id, ids):
    return digest([event_id, sorted(ids)])


def validate_stage(a):
    odds_blind(a)
    check(a["schema"] == "WSHLX_2027_FROZEN_INPUT_V1" and a["scope"] in ("FIXTURE", "LIVE"),
          "wrong stage")
    check(a["odds_used"] is False and a["stage_a_frozen"] is True, "price-free freeze required")
    text(a["event_id"])
    text(a["event"])
    day = date.fromisoformat(a["event_date"])
    check(day.year == 2027 and day.isoformat() == a["event_date"], "wrong season")
    frozen, pub, start = map(utc, (a["frozen_at_utc"], a["published_at_utc"], a["first_fight_utc"]))
    check(start - timedelta(hours=72) <= frozen <= pub < start and
          abs((start.date() - day).days) <= 1, "invalid publication window")
    check(date.fromisoformat(a["history_through"]) < min(day, frozen.date()), "future history")
    for k in ("source_sha256", "config_sha256", "model_sha256", "forecast_sha256"):
        fingerprint(a[k])
    check(a["forecast_sha256"] == digest(a["fights"]), "forecast drift")
    check(0 < len(a["fights"]) <= 20, "card size")
    used, names = set(), set()
    for f in a["fights"]:
        ids = [text(f["id_a"]), text(f["id_b"])]
        pair = [text(f["a"]).casefold(), text(f["b"]).casefold()]
        check(len(set(ids)) == len(set(pair)) == 2 and not used.intersection(ids)
              and not names.intersection(pair), "identity collision")
        used.update(ids)
        names.update(pair)
        check(f["bout_id"] == bout_key(a["event_id"], ids), "bout mismatch")
        check(type(f["scheduled_rounds"]) is int and f["scheduled_rounds"] in (3, 5), "format")
        check(f["winner"] in ("a", "b") and f["method"] in METHODS and f["method_only"] in METHODS,
              "invalid frozen picks")
        for k in ("winner_p", "exact_p"):
            check(type(f[k]) in (float, int), "numeric probability required")
            probability(f[k])
        text(f["model"])
        text(f["version"])
        check(f["components"] and f["exact_p"] <= f["winner_p"] + 1e-8, "inconsistent Stage A")
        for entry in f["timing"].values():
            check(set(entry) == {"yes", "no", "push"} and
                  all(type(z) in (float, int) for z in entry.values()) and
                  abs(sum(probability(p) for p in entry.values()) - 1) < 1e-7, "timing mass")
    return a


def shadow_input(lock, receipt, event_id):
    """Only the archived hypothetical interface. Never elevate it to a live card."""
    manifest = (lock / "manifest.json").read_bytes()
    m = json.loads(manifest)
    check(m["schema"] == "WSHLX_STAGE_A_HYPOTHETICAL_FREEZE_V1" and m["hypothetical"] is True
          and digest(manifest) == receipt["freeze_sha256"], "shadow manifest mismatch")
    cb, fb = [(lock / n).read_bytes() for n in ("card.json", "forecasts.json")]
    check(m["files"] == {"card.json": digest(cb), "forecasts.json": digest(fb)} and
          digest(fb) == receipt["forecast_sha256"], "shadow file mismatch")
    card, out = json.loads(cb), json.loads(fb)
    check(card["hypothetical"] is out["hypothetical"] is True and
          out["schema"] == "WSHLX_STAGE_A_SHADOW_FORECAST_V1" and
          all(card[k] == out[k] for k in ("event", "event_date")) and
          all(card[k] == m[k] for k in ("as_of_utc", "first_fight_utc")) and
          len(out["fights"]) == m["fights"], "shadow scope")
    odds_blind([card, out])
    fights = []
    for c, r in zip(card["fights"], out["fights"], strict=True):
        check(all(r[k] == c[k] for k in ("a", "b", "weight_class")) and
              c["rounds"] == r["scheduled_rounds"] and len(r["components"]) == 10, "shadow join")
        s = r["ensemble"]["selection"]
        check(s["winner"] in (r["a"], r["b"]), "unknown winner")
        ids = ["fixture-" + digest(r[k]) for k in ("a", "b")]
        fights.append(dict(bout_id=bout_key(event_id, ids), a=r["a"], b=r["b"],
                           id_a=ids[0], id_b=ids[1], scheduled_rounds=r["scheduled_rounds"],
                           winner="a" if s["winner"] == r["a"] else "b", method=s["method"],
                           method_only=s["method_only"], winner_p=s["winner_probability"],
                           exact_p=s["exact_probability"], model="comprehensive_method_anchor",
                           version=m["model_files"]["heads.joblib"], components=r["components"],
                           timing=r["timing_method_anchor"]["markets"], native=r, posture="PASS"))
    return validate_stage(dict(schema="WSHLX_2027_FROZEN_INPUT_V1", scope="FIXTURE",
        event_id=event_id, event=card["event"], event_date=card["event_date"],
        frozen_at_utc=m["as_of_utc"], published_at_utc=m["as_of_utc"],
        first_fight_utc=m["first_fight_utc"], history_through=out["source_cutoff"],
        source_sha256=digest(manifest), config_sha256=m["config_sha256"],
        model_sha256=digest(m["model_files"]), forecast_sha256=digest(fights),
        stage_a_frozen=True, odds_used=False, fights=fights))


def reference_rows(final_bytes, raw_bytes, event_id):
    """Bridge the published three-view layout. Keep native data and each pick intact."""
    stage, raw = json.loads(final_bytes), json.loads(raw_bytes)
    check(stage["stage_a_frozen"] is True and stage["odds_used"] is raw["odds_used"] is False
          and stage["raw_model_sha256"] == digest(raw_bytes)
          and all(stage[k] == raw[k] for k in ("event", "event_date", "first_fight_utc")),
          "frozen panel mismatch")
    version = digest(raw["model_hashes"])
    fights = []
    for f, r in zip(stage["fights"], raw["fights"], strict=True):
        check(all(f[k] == r[k] for k in ("fight_no", "a", "b", "scheduled_rounds", "identities"))
              and f["scheduled_rounds"] * 300 == r["scheduled_seconds"], "panel orientation")
        ids = [text(v["ufcstats_profile_id"]) for v in f["identities"]]
        check([v["source_name"] for v in f["identities"]] == [f["a"], f["b"]], "ID orientation")
        winner = f["official_reference_pick"]
        check(winner in (f["a"], f["b"]) and winner == r["winner_reference_pick"], "winner drift")
        method = f["method"]["primary_method_forecast_for_grade"]["reference"].replace("KO/TKO", "KO_TKO")
        j = joint(r["joint_calibrated"])
        side = "a" if winner == f["a"] else "b"
        ref_p = probability(r["winner_reference_p_a"])
        check(abs((ref_p if side == "a" else 1-ref_p) - f["official_reference_probability"]) < 1e-8
              and abs(j[side.upper()+"_"+method.replace("KO_TKO","KO")]
                      - f["method"]["winner_plus_method_current_direct"][method]) < 1e-8
              and {"reference","historical_shadow","oof_unified_shadow"} <= set(f["winner_views"]),
              "legacy probability or panel drift")
        mm = max(("KO", "SUB", "DEC"), key=lambda k: j["A_" + k] + j["B_" + k])
        direct = r["timing_v033_direct"]
        pairs = [("GTD", "GTD_YES", "GTD_NO")]
        for n in range(1, f["scheduled_rounds"] + 1):
            pairs.append((f"OVER_{n-.5}", f"OVER_{n-.5}", f"UNDER_{n-.5}"))
            if n > 1:
                key = f"ROUND_{n}_STARTS"
                pairs.append((key, key+"_YES", key+"_NO"))
        times = {k: dict(yes=direct[y], no=direct[n], push=0) for k, y, n in pairs
                 if y in direct and n in direct}
        fights.append(dict(bout_id=bout_key(event_id, ids), a=f["a"], b=f["b"],
            id_a=ids[0], id_b=ids[1], scheduled_rounds=f["scheduled_rounds"],
            winner="a" if winner == f["a"] else "b", method=method,
            method_only="KO_TKO" if mm == "KO" else mm,
            winner_p=f["official_reference_probability"],
            exact_p=f["method"]["winner_plus_method_current_direct"][method],
            model="Reference", version=version, posture=f["stage_a_posture"],
            components=f["winner_views"], timing=times, native={"final": f, "raw": r}))
    return fights


def timing_probability(f, spec):
    """Use the exact state partition. The VA half-round boundary belongs to Under."""
    kind = spec["kind"]
    if kind == "total_rounds":
        key, yes = f'OVER_{spec["threshold"]}', spec["direction"] == "OVER"
    else:
        key = "GTD" if kind == "goes_distance" else f'ROUND_{spec["round"]}_STARTS'
        yes = spec["outcome"] == "YES"
    mass = f["timing"].get(key)
    if mass is None:
        return None
    check(kind == "total_rounds" or not mass["push"], "ambiguous timing state")
    return probability(mass["yes"] if yes else min(1, mass["no"] + mass["push"]))


def board(a, quotes, locked_at_utc):
    """One full board, never union an old snapshot with the current one."""
    start, pub, clock = map(utc, (a["first_fight_utc"], a["published_at_utc"], locked_at_utc))
    check(pub <= clock < start, "price lock outside pre-event interval")
    fights = {f["bout_id"]: f for f in a["fights"]}
    required = set(POLICY["journal"]["quote_fields"])
    stage_hash = digest(a)
    current, rejected, seen, stamps = {}, [], {}, {}
    for q in quotes:
        check(isinstance(q, dict) and set(q) == required, "unexpected quote fields")
        cid = text(q["candidate_id"])
        check(cid not in seen or seen[cid] == encode(q), "candidate ID reused")
        if cid in seen:
            continue
        seen[cid] = encode(q)
        check(q["scope"] == a["scope"] and q["sportsbook"] == "FanDuel", "wrong book or scope")
        check(q["event_id"] == a["event_id"] and q["stage_a_sha256"] == stage_hash, "wrong freeze")
        f = fights.get(q["bout_id"])
        check(f and [q["fighter_a"], q["fighter_b"]] == [f["a"], f["b"]] and
              type(q["scheduled_rounds"]) is int and q["scheduled_rounds"] == f["scheduled_rounds"],
              "wrong bout, orientation or format")
        t = utc(q["quoted_at_utc"])
        check(pub <= t <= clock < start, "stale or post-lock quote")
        evidence(q["source_reference"], q["source_sha256"])
        check(q["status"] in ("OPEN", "CLOSED", "SUSPENDED") and type(q["verified"]) is bool,
              "quote status")
        spec = q["market_spec"]
        if isinstance(spec, dict) and spec.get("kind") == "total_rounds" and (
            type(spec.get("threshold")) not in (int, float) or
            spec["threshold"] not in [r + .5 for r in range(f["scheduled_rounds"])]
        ):
            rejected.append([cid, "UNSUPPORTED_LINE"])
            continue
        spec = market(spec, f["scheduled_rounds"])
        key = (f["bout_id"], encode(spec))
        signature = encode([q[k] for k in ("american_odds", "status", "verified")])
        check(stamps.setdefault((key, t), signature) == signature, "conflicting simultaneous quotes")
        old = current.get(key)
        if old:
            stamp = utc(old["quoted_at_utc"])
            if t == stamp:
                check(all(old[k] == q[k] for k in ("american_odds", "status", "verified")),
                      "conflicting simultaneous quotes")
            if t < stamp or (t == stamp and cid > old["candidate_id"]):
                continue
        current[key] = {**q, "market_spec": spec}
    offered = {}
    for key, q in current.items():
        if q["status"] != "OPEN" or not q["verified"] or q["american_odds"] is None:
            rejected.append([q["candidate_id"], "CLOSED_UNVERIFIED_OR_UNPRICED"])
            continue
        profit(q["american_odds"])
        offered[key] = q
    return offered, rejected


def selection(a, f, category, spec, p, quote, reason=None):
    status = "QUOTED" if quote else ("MISSING_PRICE" if spec else "UNAVAILABLE")
    return dict(pick_id=digest([a["event_id"], digest(a), f["bout_id"], category, spec]),
                bout_id=f["bout_id"], category=category, market_spec=spec, probability=p,
                quote=quote, status=status, reason=reason, model=f["model"], version=f["version"])


def full_card(a, quotes, locked_at_utc, ranking="probability_then_ev"):
    validate_stage(a)
    check(ranking in ("probability_then_ev", "ev_then_probability"), "unknown research policy")
    check(isinstance(quotes, list), "expected complete board")
    quotes = sorted(quotes, key=encode)
    offered, rejected = board(a, quotes, locked_at_utc)
    picks, evaluated = [], []
    for f in a["fights"]:
        bid = f["bout_id"]
        for category, spec, p in (
            ("winner", dict(kind="moneyline", side=f["winner"]), f["winner_p"]),
            ("winner_method", dict(kind="method", side=f["winner"], method=f["method"]), f["exact_p"])
        ):
            q = offered.get((bid, encode(spec)))
            picks.append(selection(a, f, category, spec, p, q, None if q else "NO_EXACT_PRICE"))
        options = []
        for (b, key), q in offered.items():
            spec = q["market_spec"]
            if b != bid or spec["kind"] not in TIMING:
                continue
            p = timing_probability(f, spec)
            if p is None:
                rejected.append([q["candidate_id"], "NO_EXACT_PROBABILITY"])
                continue
            prob = Fraction(str(p))
            ev = prob * (1 + profit(q["american_odds"])) - 1
            rank = (-prob, -ev) if ranking == "probability_then_ev" else (-ev, -prob)
            evaluated.append(dict(candidate_id=q["candidate_id"], bout_id=b, p=p, ev=str(ev)))
            options.append(((*rank, key, q["candidate_id"]), q, p))
        if options:
            _, q, p = min(options)
            picks.append(selection(a, f, "timing", q["market_spec"], p, q, ranking))
        else:
            picks.append(selection(a, f, "timing", None, None, None, "NO_ELIGIBLE_QUOTED_TIMING"))
    return dict(locked_at_utc=locked_at_utc, stage_a_sha256=digest(a), policy_sha256=policy_hash(),
                ranking=ranking, picks=picks, quotes=quotes, board_sha256=digest(quotes),
                evaluations=evaluated, rejected=rejected)


def gate(a, card, issued, reviews, at):
    """Only explicit reviewed rows go into the existing gate. Empty input yields no plays."""
    check(card["stage_a_sha256"] == digest(a) and utc(card["locked_at_utc"]) <= utc(at),
          "wrong official review lock")
    by_id = {p["pick_id"]: p for p in issued}
    fights = {f["bout_id"]: f for f in a["fights"]}
    candidates = []
    for pid, review in reviews.items():
        p = by_id[pid]
        f = fights[p["bout_id"]]
        q = p["quote"]
        check(q and p["probability"] is not None and f["posture"] in ("SIDE", "LEAN"), "unapproved source")
        if a["scope"] == "LIVE":
            native = f["native"]["final"]
            check(min(native["evidence_density"][s+"_prior_ufc_bouts"] for s in ("a","b")) >= 2,
                  "sparse UFC evidence")
            kind = p["market_spec"]["kind"]
            if kind == "moneyline":
                check(p["market_spec"]["side"] == f["winner"], "opposes Reference")
            else:
                check(not native["method_timing_coherence"]["method_market_blocked_if_discrepancy_over_15pp"],
                      "method/timing conflict")
                if kind in TIMING:
                    check(review["conservative_probability"] - 1/(1+float(profit(q["american_odds"])))
                          >= .12, "timing edge under registered threshold")
        check(set(review) == {"conservative_probability", "evidence_quality", "stake_units",
                              "gates", "source_reference", "source_sha256"}, "review evidence")
        evidence(review["source_reference"], review["source_sha256"])
        spec = p["market_spec"]
        candidates.append(dict(candidate_id=pid, fighter_a=f["a"], fighter_b=f["b"],
            market=encode(spec), market_family=FAMILIES[spec["kind"]], market_spec=spec,
            american_odds=q["american_odds"], model_probability=p["probability"],
            sportsbook="FanDuel", quoted_at_utc=q["quoted_at_utc"], researched_before_start=True,
            **{k: review[k] for k in ("conservative_probability", "evidence_quality", "stake_units", "gates")}))
    return select_two_tier(event=a["event"], event_date=a["event_date"], stage_a_sha256=digest(a),
                           candidates=candidates, verified_stage_a_fights=a["fights"], generated_at_utc=at)
