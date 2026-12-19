"""Manual, append-only season journal. Keep the LIVE database outside Git."""
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import os
from tempfile import TemporaryDirectory

from .season_board import transcribe, check_evidence
from .season_markets import (ROOT, POLICY, TIMING, board, check, digest, encode, evidence, full_card,
                             gate, market, policy_hash, probability, profit, selection, text,
                             utc, validate_stage)
from .season_results import (OUTCOMES, breakdown, cash, diagnostics, grade, units, validate_result,
                             forecast_accuracy)

SCHEMA = POLICY["journal"]["schema"]
ZERO = "0"*64


def _entry(seq, prior, key, kind, data):
    body = dict(seq=seq, prior=prior, key=key, kind=kind, data=data)
    return dict(body, sha256=digest(body))


def _read(db, scope):
    entries, prior = [], ZERO
    for i, (seq, key, kind, payload, sha) in enumerate(
            db.execute("SELECT seq, key, kind, payload, sha FROM entries ORDER BY seq"), 1):
        e = _entry(seq, prior, key, kind, json.loads(payload))
        check(seq == i and sha == e["sha256"] and payload == encode(e["data"]), "journal integrity")
        entries.append(e)
        prior = sha
    check(entries and entries[0]["data"] == {"schema": SCHEMA, "season": 2027, "scope": scope},
          "wrong journal or cohort")
    return entries


def _append(db, entries, key, kind, data):
    old = next((e for e in entries if e["key"] == key), None)
    if old:
        check(old["kind"] == kind and encode(data) == encode(old["data"]), "immutable record conflict")
        return old["sha256"]
    e = _entry(len(entries)+1, entries[-1]["sha256"] if entries else ZERO, key, kind, data)
    db.execute("INSERT INTO entries VALUES (?,?,?,?,?)",
               (e["seq"], key, kind, encode(data), e["sha256"]))
    return e["sha256"]


def _stages(entries):
    return {e["data"]["freeze"]: e["data"]["stage"] for e in entries if e["kind"] == "STAGE_A"}


def _issued(entries, freeze):
    return [p for e in entries if e["kind"] in ("CARD", "ISSUE") and e["data"]["freeze"] == freeze
            for p in e["data"]["picks"]]


def _latest(entries, kind, field, value):
    return next((e for e in reversed(entries) if e["kind"] == kind and e["data"][field] == value), None)


def _correction(entries, kind, field, data, prior, reason):
    old = _latest(entries, kind, field, data[field])
    if old:
        check(prior == old["sha256"] and utc(data["at"]) > utc(old["data"]["at"]),
              "correction must follow current record")
        text(reason)
    else:
        check(prior is None and reason is None, "unknown superseded record")
    return dict(data, supersedes=prior, reason=reason)


class Season:
    """Every operation verifies history and commits one atomic transaction."""
    def __init__(self, path, scope, *, expected_head=None, evidence_dir=None):
        self.path = Path(path).resolve()
        check(scope in ("FIXTURE", "LIVE"), "specify FIXTURE or LIVE")
        self.scope = scope
        self.expected_head = expected_head
        self.evidence_dir = Path(evidence_dir).resolve() if evidence_dir is not None else None
        if scope == "LIVE":
            check(not self.path.is_relative_to(ROOT) and
                  (self.evidence_dir is None or not self.evidence_dir.is_relative_to(ROOT)),
                  "LIVE data must remain private")
        # No implicit creation on a typo when reopening a season.
        self.entries(expected_head)

    @classmethod
    def create(cls, path, scope, *, hypothetical_units=None):
        check(scope in ("FIXTURE", "LIVE"), "wrong scope")
        if hypothetical_units is not None:
            units(hypothetical_units)
        path = Path(path)
        check(scope != "LIVE" or not path.resolve().is_relative_to(ROOT), "private journal required")
        path.touch(mode=0o600, exist_ok=False)
        with closing(sqlite3.connect(path)) as db, db:
            db.executescript("""
                CREATE TABLE entries(seq INTEGER PRIMARY KEY, key TEXT UNIQUE NOT NULL,
                    kind TEXT NOT NULL, payload TEXT NOT NULL, sha TEXT UNIQUE NOT NULL);
                CREATE TRIGGER no_update BEFORE UPDATE ON entries BEGIN
                    SELECT RAISE(ABORT, 'append only'); END;
                CREATE TRIGGER no_delete BEFORE DELETE ON entries BEGIN
                    SELECT RAISE(ABORT, 'append only'); END;
                CREATE TRIGGER contiguous BEFORE INSERT ON entries
                    WHEN NEW.seq != (SELECT coalesce(max(seq),0)+1 FROM entries)
                      OR EXISTS (SELECT 1 FROM entries WHERE key=NEW.key)
                    BEGIN SELECT RAISE(ABORT, 'append only'); END;
            """)
            _append(db, [], "season", "HEADER", dict(schema=SCHEMA, season=2027, scope=scope))
            _append(db, _read(db, scope), "risk", "TERMS",
                    dict(hypothetical_units=hypothetical_units, policy_sha256=policy_hash(),
                         jurisdiction="VA", actual_stakes_assumed=False))
        return cls(path, scope)

    @classmethod
    def restore(cls, path, scope, archive, *, pinned_head):
        """Rebuild a private export into a NEW file only, against a separately retained head."""
        target = Path(path)
        check(scope != "LIVE" or not target.resolve().is_relative_to(ROOT), "private journal required")
        check(not target.exists(), "destination exists")
        data = Path(archive).read_bytes()
        lines = data.splitlines(keepends=True)
        check(len(lines) >= 2, "incomplete journal")
        rows = [json.loads(line) for line in lines]
        check(rows[-1]["sha256"] == pinned_head, "unexpected export head")
        for line, row in zip(lines, rows, strict=True):
            check(line == (encode(row)+"\n").encode(), "noncanonical export")
        # A hard link publishes atomically and cannot replace an existing journal.
        with TemporaryDirectory(dir=target.parent) as tmp:
            rebuilt = cls.create(Path(tmp)/"recovered.sqlite", scope,
                                 hypothetical_units=rows[1]["data"]["hypothetical_units"])
            with closing(rebuilt._connect()) as db, db:
                verified = _read(db, scope)
                check(verified == rows[:2], "wrong scope, season or terms")
                for row in rows[2:]:
                    check(row["kind"] in POLICY["journal"]["layers"], "unknown action")
                    computed = _append(db, verified, row["key"], row["kind"], row["data"])
                    check(computed == row["sha256"], "changed record")
                    verified.append(row)
                check(_read(db, scope) == rows, "invalid chain")
            rebuilt.report(pinned_head)
            os.link(rebuilt.path, target)
        return cls(target, scope)

    def _connect(self):
        return sqlite3.connect(self.path.as_uri()+"?mode=rw", uri=True, timeout=30)

    def entries(self, pinned_head=None):
        with closing(self._connect()) as db:
            rows = _read(db, self.scope)
        check(len(rows) >= 2 and rows[1]["kind"] == "TERMS", "missing terms")
        if pinned_head is not None:
            check(rows[-1]["sha256"] == pinned_head, "journal head mismatch")
        return rows

    def export(self, path, pinned_head=None):
        check(self.scope != "LIVE" or not Path(path).resolve().is_relative_to(ROOT), "private export required")
        rows = self.entries(pinned_head)
        with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as out:
            for row in rows:
                out.write((encode(row)+"\n").encode())
        return rows[-1]["sha256"]

    def _write(self, kind, identity, request, build):
        key = digest([kind, identity])
        # Detach mutable input and compare the entire command on rerun.
        request = json.loads(encode(request))
        request_hash = digest(request)
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            rows = _read(db, self.scope)
            if self.expected_head is not None:
                check(rows[-1]["sha256"] == self.expected_head, "journal changed since verification")
            prior = next((e for e in rows if e["key"] == key), None)
            if prior:
                check(prior["data"]["request_sha256"] == request_hash, "immutable command conflict")
                return prior["sha256"]
            if self.scope == "LIVE":
                check(self.expected_head is not None, "pin the independently saved LIVE head")
                if kind in ("CARD", "SNAPSHOT"):
                    check("transcription" in request, "reviewed transcription required for LIVE")
                    freeze = identity if kind == "CARD" else request["freeze"]
                    derived = transcribe(_stages(rows)[freeze],request["transcription"],
                                         request["at"],self.evidence_dir)
                    check(encode(sorted(derived,key=encode)) == encode(request["quotes"]),
                          "prices differ from retained transcription")
                elif kind != "STAGE_A":
                    check_evidence(request, self.evidence_dir)
            check(rows[1]["data"]["policy_sha256"] == policy_hash(), "policy drift")
            data = build(rows, request)
            return _append(db, rows, key, kind, dict(data, request_sha256=request_hash))

    def stage(self, a, *, supersedes=None, reason=None, proof=None):
        freeze = digest(a)

        def add(rows, req):
            stage = validate_stage(req["stage"])
            check(stage["scope"] == self.scope, "scope mismatch")
            if self.scope == "LIVE":
                from .season_inputs import authenticate_panel
                review = authenticate_panel(stage, proof)
                check_evidence([stage["inputs"],review], self.evidence_dir)
                check(utc(stage["published_at_utc"]) <= datetime.now(timezone.utc)
                      < utc(stage["first_fight_utc"]), "late or future Stage A")
            old = _latest(rows, "STAGE_A", "event_id", stage["event_id"])
            if old:
                prev = old["data"]
                check(prev["freeze"] == supersedes and text(reason), "explicit revised freeze required")
                check(utc(prev["stage"]["published_at_utc"]) < utc(stage["frozen_at_utc"])
                      < utc(prev["stage"]["first_fight_utc"]), "late revision")
                check(utc(stage["published_at_utc"]) < utc(prev["stage"]["first_fight_utc"]),
                      "late publication")
                check(all(utc(e["data"]["at"]) <= utc(stage["frozen_at_utc"]) for e in rows
                          if e["data"].get("freeze") == supersedes and "at" in e["data"]),
                      "revision predates prior action")
            else:
                check(supersedes is reason is None, "unknown prior freeze")
                for existing in _stages(rows).values():
                    check((existing["event"], existing["event_date"]) != (stage["event"], stage["event_date"]),
                          "duplicate event alias")
            return dict(**req, freeze=freeze, event_id=stage["event_id"])

        self._write("STAGE_A", freeze, dict(stage=a, supersedes=supersedes, reason=reason), add)
        return freeze

    def _pre(self, rows, freeze, at, *, require_card=True):
        a = _stages(rows)[freeze]
        check(_latest(rows, "STAGE_A", "event_id", a["event_id"])["data"]["freeze"] == freeze,
              "superseded freeze")
        t = utc(at)
        check(utc(a["published_at_utc"]) <= t < utc(a["first_fight_utc"]), "pre-event lock required")
        if self.scope == "LIVE":
            check(t <= datetime.now(timezone.utc) < utc(a["first_fight_utc"]), "live clock")
        if require_card:
            lock = _latest(rows, "CARD", "freeze", freeze)
            check(lock and utc(lock["data"]["at"]) <= t, "card lock required")
        check(all(utc(e["data"]["at"]) <= t for e in rows
                  if e["data"].get("freeze") == freeze and "at" in e["data"]), "out of order")
        return a

    def card(self, freeze, quotes, at, *, ranking="probability_then_ev", transcription=None):
        def add(rows, req):
            a = self._pre(rows, freeze, at, require_card=False)
            priced = full_card(a, req["quotes"], at, ranking)
            if "transcription" in req:
                priced["transcription"] = req["transcription"]
            return dict(freeze=freeze, at=at, **priced)
        request = dict(quotes=sorted(quotes, key=encode), at=at, ranking=ranking)
        if transcription is not None:
            request["transcription"] = transcription
        return self._write("CARD", freeze, request, add)

    def snapshot(self, freeze, quotes, at, *, transcription=None):
        def add(rows, req):
            a = self._pre(rows, freeze, at)
            board(a, req["quotes"], at)
            prev = _latest(rows, "SNAPSHOT", "freeze", freeze) or _latest(rows, "CARD", "freeze", freeze)
            check(utc(at) > utc(prev["data"]["at"]) and all(
                  utc(q["quoted_at_utc"]) >= utc(prev["data"]["at"]) for q in req["quotes"]),
                  "stale snapshot")
            return dict(**req, board_sha256=digest(req["quotes"]))
        quotes = sorted(quotes, key=encode)
        request = dict(freeze=freeze, quotes=quotes, at=at)
        if transcription is not None:
            request["transcription"] = transcription
        return self._write("SNAPSHOT", [freeze, at], request, add)

    def issue(self, freeze, bout_id, spec, at, *, model, version, p=None, quote=None, legs=None):
        """Additional selection only. Parlay legs are pick IDs, never extra unit rows."""
        legs = sorted(legs or [])
        if legs:
            check(bout_id is None and spec == {"kind": "parlay"} and len(set(legs)) == len(legs) >= 2,
                  "bad parlay")
        spec = market(spec, 5) if not legs else spec
        key = [freeze, bout_id, spec, legs]

        def add(rows, req):
            a = self._pre(rows, freeze, at)
            issued = _issued(rows, freeze)
            check(not any(x["bout_id"] == bout_id and x["market_spec"] == spec and
                          x.get("legs", []) == legs for x in issued), "duplicate pick, use a tag")
            if quote is not None:
                check(isinstance(quote, dict) and quote, "invalid supplemental quote")
            if p is not None:
                probability(p)
            if legs:
                check(set(legs) <= {x["pick_id"] for x in issued if x["market_spec"] and
                                    x["category"] != "parlay"}, "unknown leg")
                if quote:
                    self._slip(a, at, quote, dict(kind="parlay", legs=legs), None)
                category = "parlay"
            else:
                f = next((f for f in a["fights"] if f["bout_id"] == bout_id), None)
                check(f, "unknown bout")
                market(spec, f["scheduled_rounds"])
                if quote:
                    offers, _ = board(a, [quote], at)
                    prev = _latest(rows, "SNAPSHOT", "freeze", freeze) or _latest(rows, "CARD", "freeze", freeze)
                    if utc(quote["quoted_at_utc"]) <= utc(prev["data"]["at"]):
                        offered, _ = board(a, prev["data"]["quotes"], prev["data"]["at"])
                        check(offered.get((bout_id, encode(spec))) == offers.get((bout_id, encode(spec)))
                              or (self.scope == "FIXTURE" and not _latest(rows, "SNAPSHOT", "freeze", freeze)
                                  and (bout_id, encode(spec)) not in offered
                                  and not any(q["bout_id"] == bout_id and q["market_spec"] == spec
                                              for q in prev["data"]["quotes"])),
                              "stale or withdrawn supplemental price")
                    check((bout_id, encode(spec)) in offers, "price mismatch")
                check(spec["kind"] not in TIMING or quote, "unquoted timing")
                category = "extra_" + spec["kind"]
            pick = dict(pick_id=digest(key), bout_id=bout_id, category=category, legs=legs,
                        market_spec=spec, probability=p, quote=quote, model=text(model),
                        version=text(version), status="QUOTED" if quote else "MISSING_PRICE")
            return dict(freeze=freeze, at=at, picks=[pick])
        return self._write("ISSUE", key, dict(key=key, at=at, model=model, version=version, p=p,
                                               quote=quote), add)

    def tag(self, freeze, pick_id, label, at):
        def add(rows, req):
            self._pre(rows, freeze, at)
            check(pick_id in {r["pick_id"] for r in _issued(rows, freeze) if r["market_spec"]},
                  "unknown selection")
            return req
        return self._write("TAG", [pick_id, text(label)], dict(freeze=freeze, pick_id=pick_id,
                                                               label=label, at=at), add)

    def official(self, freeze, reviews, at):
        def add(rows, req):
            a = self._pre(rows, freeze, at)
            snap = _latest(rows, "SNAPSHOT", "freeze", freeze)
            if snap and reviews:
                latest, _ = board(a, snap["data"]["quotes"], snap["data"]["at"])
                for pick in _issued(rows, freeze):
                    if pick["pick_id"] in reviews:
                        q = latest.get((pick["bout_id"], encode(pick["market_spec"])))
                        check(q and pick["quote"] and q["american_odds"] == pick["quote"]["american_odds"],
                              "quoted line no longer available at locked odds")
            result = gate(a, _latest(rows, "CARD", "freeze", freeze)["data"],
                          _issued(rows, freeze), req["reviews"], at)
            return dict(**req, gate=result)
        return self._write("OFFICIAL", freeze, dict(freeze=freeze, reviews=reviews, at=at), add)

    def _slip(self, a, at, slip, spec, bout):
        check(set(slip) == {"scope", "sportsbook", "event_id", "bout_id", "market_spec", "verified",
                            "quoted_at_utc", "source_reference", "source_sha256", "american_odds"},
              "ticket evidence fields")
        check(slip["scope"] == self.scope and slip["sportsbook"] == "FanDuel" and
              slip["event_id"] == a["event_id"] and slip["verified"] is True and
              slip["bout_id"] == bout and encode(slip["market_spec"]) == encode(spec) and
              utc(a["published_at_utc"]) <= utc(slip["quoted_at_utc"]) <= utc(at), "slip mismatch")
        evidence(slip["source_reference"], slip["source_sha256"])
        profit(slip["american_odds"])

    def ticket(self, freeze, pick_id, ticket_id, at, *, stake, slip):
        """One independently reported ticket. The price can differ from the original."""
        def add(rows, req):
            a = self._pre(rows, freeze, at)
            units(stake)
            pick = next((p for p in _issued(rows, freeze) if p["pick_id"] == pick_id), None)
            check(pick and pick["market_spec"], "unknown pick")
            spec = pick["market_spec"]
            if pick.get("legs"):
                spec = dict(spec, legs=pick["legs"])
            self._slip(a, at, slip, spec, pick["bout_id"])
            return req
        return self._write("TICKET", text(ticket_id), dict(freeze=freeze, pick_id=pick_id,
                           ticket_id=ticket_id, at=at, stake=stake, slip=slip), add)

    def _post(self, a, at, ref, sha):
        evidence(ref, sha)
        check(utc(at) >= utc(a["first_fight_utc"]), "pre-event grading forbidden")
        if self.scope == "LIVE":
            check(utc(at) <= datetime.now(timezone.utc), "future result")

    def result(self, freeze, bout_id, facts, at, source, sha, *, supersedes=None, reason=None):
        """Facts in the locked orientation. Supersede transcription errors explicitly."""
        def add(rows, req):
            a = _stages(rows)[freeze]
            self._post(a, at, source, sha)
            check(bout_id in {f["bout_id"] for f in a["fights"]} and _latest(rows, "CARD", "freeze", freeze),
                  "unknown locked bout")
            validate_result(facts)
            return _correction(rows, "RESULT", "target", req, supersedes, reason)
        target = digest([freeze, bout_id])
        req = dict(freeze=freeze, bout_id=bout_id, target=target, facts=facts, at=at,
                   source=source, source_sha256=sha, rules=POLICY["rules_url"])
        return self._write("RESULT", [target, supersedes], dict(req, reason=reason), add)

    def settle(self, target_id, outcome, at, source, sha, *, ticket=False, paid=None,
               supersedes=None, reason=None):
        """Ticket-level confirmation or book-verified exceptional market settlement."""
        target = ("ticket:" if ticket else "pick:") + text(target_id)

        def add(rows, req):
            check(outcome in OUTCOMES, "bad outcome")
            items = {p["pick_id"]: (f, p) for f in _stages(rows) for p in _issued(rows, f)}
            if ticket:
                record = _latest(rows, "TICKET", "ticket_id", target_id)
                check(record, "unknown ticket")
                data = record["data"]
                freeze, p = items[data["pick_id"]]
                cash(outcome, data["slip"]["american_odds"], data["stake"], paid)
            else:
                freeze, p = items[target_id]
                check(p["market_spec"] and p["quote"], "settlement needs an issued priced pick")
                if paid is not None:
                    check(p["category"] == "parlay" and rows[1]["data"]["hypothetical_units"],
                          "only a documented repriced parlay may override return")
                    cash(outcome, p["quote"]["american_odds"], rows[1]["data"]["hypothetical_units"], paid)
            check(paid is None or outcome != "PENDING", "pending payout")
            self._post(_stages(rows)[freeze], at, source, sha)
            return _correction(rows, "SETTLE", "target", dict(**req, freeze=freeze), supersedes, reason)
        req = dict(target=target, outcome=outcome, paid=paid, at=at, source=source,
                   source_sha256=sha, reason=reason)
        return self._write("SETTLE", [target, supersedes], req, add)

    def report(self, pinned_head=None):
        return project(self.entries(pinned_head))


def project(entries):
    """Rebuild the season at any verified journal prefix. No additive overlapping totals."""
    stages = _stages(entries)
    active = {a["event_id"]: key for key, a in stages.items()}
    results, decisions, approvals, tags = {}, {}, {}, {}
    tickets, picks, primary = [], {}, []
    recommended = {}
    for e in entries:
        k, d = e["kind"], e["data"]
        if k == "RESULT":
            results[d["freeze"], d["bout_id"]] = e
        if k == "SETTLE":
            decisions[d["target"]] = e
        if k == "OFFICIAL":
            for group in d["gate"]["selected"].values():
                for p in group:
                    approvals[p["candidate_id"]] = p["tier"]
                    recommended[p["candidate_id"]] = str(p["stake_units"])
        if k == "TAG":
            tags.setdefault(d["pick_id"], []).append(d["label"])
        if k == "TICKET":
            tickets.append(d)
        if k in ("CARD", "ISSUE"):
            for p in d["picks"]:
                check(p["pick_id"] not in picks, "duplicate")
                picks[p["pick_id"]] = (d["freeze"], p, d["at"])
                if k == "CARD":
                    primary.append(p["pick_id"])

    def display(pid, ticket=None):
        freeze, p, locked = picks[pid]
        a = stages[freeze]
        bid = p["bout_id"]
        f = next((x for x in a["fights"] if x["bout_id"] == bid), {})
        r = results.get((freeze, bid))
        facts = r["data"]["facts"] if r else None
        override = decisions.get("ticket:"+ticket["ticket_id"] if ticket else "pick:"+pid)
        quote = ticket["slip"] if ticket else p["quote"]
        odds = quote["american_odds"] if quote else None
        stake = ticket["stake"] if ticket else entries[1]["data"]["hypothetical_units"]
        if override:
            outcome = override["data"]["outcome"]
            basis = override
        elif ticket or p.get("legs"):
            outcome, basis = "PENDING", None
        else:
            outcome, basis = grade(p["market_spec"], f["scheduled_rounds"], facts), r
        paid = override["data"]["paid"] if override else None
        money = cash(outcome, odds, stake, paid) if odds is not None else None
        spec = p["market_spec"] or {}
        return dict(**p, event_id=a["event_id"], event=a["event"], event_date=a["event_date"],
            month=a["event_date"][:7], stage_a_sha256=freeze, locked_at_utc=locked,
            current=active[a["event_id"]] == freeze, fighters=[f.get("a"), f.get("b")] if bid else [],
            scheduled_rounds=f.get("scheduled_rounds"), method_only=f.get("method_only"),
            model_version=p["model"]+"@"+p["version"], result=facts, tags=tags.get(pid, []),
            timing_kind=spec["kind"] if spec.get("kind") in TIMING else None,
            official=approvals.get(pid, "PASS"), ticket=ticket, stake=stake if odds else None,
            american_odds=odds, outcome=outcome, units={k: str(v) for k,v in money.items()} if money else None,
            basis=basis["sha256"] if basis else None, source=basis["data"]["source"] if basis else None,
            settlement_at_utc=basis["data"]["at"] if basis else None,
            settlement_sha256=basis["data"]["source_sha256"] if basis else None)

    all_rows = {pid: display(pid) for pid in picks}
    current = [all_rows[p] for p in primary if all_rows[p]["current"]]
    issued = [r for r in all_rows.values() if r["market_spec"]]
    actual = [display(t["pick_id"], t) for t in tickets]
    approved = [all_rows[p] for p in approvals]
    suggested = []
    for row in approved:
        stake = recommended[row["pick_id"]]
        money = cash(row["outcome"], row["american_odds"], stake)
        suggested.append(dict(row, stake=stake, units={k:str(v) for k,v in money.items()} if money else None))
    return dict(schema="WSHLX_2027_SEASON_REPORT_V1", season=2027, scope=entries[0]["data"]["scope"],
                head=entries[-1]["sha256"], entries=len(entries), terms=entries[1]["data"],
                unique_issued=len(issued), full_card=breakdown(current), all_issued=breakdown(issued),
                official=breakdown(approved), official_recommended_stakes=breakdown(suggested),
                recommendation_audit=suggested, actual=breakdown(actual), diagnostic=diagnostics(current),
                forecast_accuracy=forecast_accuracy(current),
                audit=list(all_rows.values()), ticket_audit=actual,
                freezes={k:{n:a[n] for n in ("event_id","frozen_at_utc","published_at_utc","first_fight_utc",
                       "history_through","source_sha256","config_sha256","model_sha256","forecast_sha256")}
                       for k,a in stages.items()},
                tags={label:breakdown([r for r in issued if label in r["tags"]])
                      for label in sorted({v for tag in tags.values() for v in tag})},
                incomplete_events=[event for event, key in active.items()
                                   if not _latest(entries, "CARD", "freeze", key)],
                prospective_credit=0, production_changes=False)
