"""Manual transcription of a FanDuel board. Never derive a market from a label or a price."""
from pathlib import Path
import re

from .season_markets import board, check, digest, fingerprint, text, utc

SIDES = {"Moneyline": "moneyline", "Method of Victory": "method",
         "Double Chance": "double_chance"}
TIMING = {"Total Rounds": "total_rounds", "Fight to Go the Distance": "goes_distance",
          "Fight to Start Round": "round_to_start"}


def evidence_file(root, sha):
    check(root is not None, "private evidence directory required")
    path = Path(root) / fingerprint(sha)
    check(path.is_file() and not path.is_symlink() and path.stat().st_size > 0
          and digest(path.read_bytes()) == sha, "missing or changed evidence")
    return path


def check_evidence(request, root):
    """Bind each manual review, result and slip to actual nonempty retained bytes."""
    if isinstance(request, dict):
        sha = request.get("source_sha256", request.get("sha") if "source" in request else None)
        if "reference" in request and "observed_at_utc" in request:
            sha = request["sha256"]
        if sha is not None:
            evidence_file(root, sha)
        for item in request.values():
            check_evidence(item, root)
    elif isinstance(request, list):
        for item in request:
            check_evidence(item, root)


def price(raw):
    if raw is None:
        return None
    check(isinstance(raw, str) and re.fullmatch(r"[+−-][1-9][0-9]{2,}", raw),
          "explicit signed American odds required")
    return int(raw.replace("−", "-"))


def outcome(fight, row):
    label = row["market"]
    val = row["selection"]
    line = row["line"]
    name = row["fighter_id"]
    if label in SIDES:
        check(name in (fight["id_a"], fight["id_b"]) and line is None, "side mismatch")
        spec = dict(kind=SIDES[label], side="a" if name == fight["id_a"] else "b")
        if label == "Moneyline":
            check(val is None, "unexpected moneyline modifier")
        elif label == "Method of Victory":
            spec["method"] = val
        else:
            spec["methods"] = val
        return spec
    check(label in TIMING and name is None, "unsupported market or fighter-specific timing")
    kind = TIMING[label]
    if kind == "total_rounds":
        check(isinstance(line, str) and re.fullmatch(r"[0-9](?:[.][0-9]{1,2})?", line),
              "exact displayed threshold required")
        check(val in ("OVER", "UNDER"), "unknown direction")
        return dict(kind=kind, direction=val, threshold=float(line))
    if kind == "round_to_start":
        check(type(line) is int, "integer round required")
        return dict(kind=kind, round=line, outcome=val)
    check(line is None, "unexpected distance line")
    return dict(kind=kind, outcome=val)


def transcribe(stage, capture, at, root):
    """Produce canonical quotes, with exact source bytes and normalized values kept separately."""
    check(set(capture) == {"scope", "event_id", "stage_a_sha256", "sportsbook", "jurisdiction",
                           "sources", "outcomes", "board_reviewed", "unavailable"},
          "complete transcription required")
    check(capture["board_reviewed"] is True and capture["sportsbook"] == "FanDuel"
          and capture["jurisdiction"] == "VA" and capture["scope"] == stage["scope"]
          and capture["event_id"] == stage["event_id"] and capture["stage_a_sha256"] == digest(stage),
          "wrong board or publication")
    fights = {f["bout_id"]: f for f in stage["fights"]}
    sources = capture["sources"]
    unavailable = capture["unavailable"]
    check(isinstance(sources, dict) and isinstance(unavailable, dict)
          and isinstance(capture["outcomes"], list), "malformed transcription")
    for bid, reason in unavailable.items():
        check(bid in fights and text(reason), "unknown bout")
    captures = {}
    for name, src in sources.items():
        text(name)
        check(set(src) == {"source_reference", "source_sha256", "quoted_at_utc", "verified"}
              and src["verified"] is True, "unconfirmed capture")
        text(src["source_reference"])
        evidence_file(root, src["source_sha256"])
        check(captures.setdefault(src["source_sha256"], utc(src["quoted_at_utc"])) ==
              utc(src["quoted_at_utc"]), "conflicting capture times for identical evidence")
        check(utc(stage["published_at_utc"]) <= utc(src["quoted_at_utc"]) <= utc(at),
              "stale capture")
    quotes, seen, used = [], set(), set()
    for row in capture["outcomes"]:
        check(set(row) == {"source", "bout_id", "profile_ids", "scheduled_rounds", "market",
                           "selection", "line", "fighter_id", "american", "status", "display"},
              "unexpected selection fields")
        text(row["display"])
        bid = row["bout_id"]
        check(bid in fights and row["source"] in sources, "unmatched screenshot")
        seen.add(bid)
        used.add(row["source"])
        f = fights[bid]
        check(row["profile_ids"] == [f["id_a"], f["id_b"]], "different fighter or orientation")
        q = dict(candidate_id=digest([capture["stage_a_sha256"], row, sources[row["source"]]]),
                 event_id=stage["event_id"], stage_a_sha256=capture["stage_a_sha256"],
                 scope=stage["scope"], sportsbook="FanDuel", bout_id=bid, fighter_a=f["a"],
                 fighter_b=f["b"], scheduled_rounds=row["scheduled_rounds"],
                 market_spec=outcome(f, row), american_odds=price(row["american"]),
                 status=row["status"], **sources[row["source"]])
        quotes.append(q)
    check(used == set(sources), "unused capture")
    check(set(unavailable).isdisjoint(seen) and seen | set(unavailable) == set(fights),
          "document every fight or give a reason")
    board(stage, quotes, at)
    return quotes
