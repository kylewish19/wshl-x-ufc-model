"""Synthetic contract tests only. Numbers are arithmetic inputs, never sportsbook evidence."""
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
import sqlite3
import tempfile
import unittest

from wshlx_ufc.season_markets import (board, bout_key, digest, full_card,
                                      validate_stage)
from wshlx_ufc.season_journal import Season
from wshlx_ufc.season_results import cash, grade, validate_result

PUB = "2027-01-01T10:00:00Z"
AT = "2027-01-01T11:00:00Z"
LATER = "2027-01-01T11:01:00Z"
START = "2027-01-01T12:00:00Z"
END = "2027-01-02T01:00:00Z"
FIX = "2027-01-02T01:01:00Z"
SHA = digest("FIXTURE ONLY")
ML = dict(kind="moneyline", side="a")
METHOD = dict(kind="method", side="a", method="SUB")
GTD = dict(kind="goes_distance", outcome="YES")
R3 = dict(kind="round_to_start", round=3, outcome="NO")
OVER = dict(kind="total_rounds", direction="OVER", threshold=2.5)
UNDER = dict(OVER, direction="UNDER")


def stage(n=1, event="SYNTHETIC JAN"):
    fights = []
    for i in range(n):
        ids = [f"p{i}a", f"p{i}b"]
        fights.append(dict(bout_id=bout_key(event, ids), a=f"Test A{i}", b=f"Test B{i}",
            id_a=ids[0], id_b=ids[1], scheduled_rounds=5 if i == 1 else 3,
            winner="a", method="SUB", method_only="DEC", winner_p=.7, exact_p=.37,
            model="FIXTURE", version="v1", components={"sample": {"p": .7}}, posture="PASS",
            timing={"GTD": {"yes": .55, "no": .45, "push": 0},
                    "OVER_1.5": {"yes": .82, "no": .17, "push": .01},
                    "OVER_2.5": {"yes": .58, "no": .40, "push": .02},
                    "ROUND_3_STARTS": {"yes": .67, "no": .33, "push": 0}}))
    return dict(schema="WSHLX_2027_FROZEN_INPUT_V1", scope="FIXTURE", event_id=event,
                event=event, event_date=PUB[:10], first_fight_utc=START, frozen_at_utc=PUB,
                published_at_utc=PUB, history_through="2026-12-12", source_sha256=SHA,
                config_sha256=SHA, model_sha256=SHA, forecast_sha256=digest(fights),
                fights=fights, stage_a_frozen=True, odds_used=False)


def quote(a, spec, price=-120, i=0, **changes):
    f = a["fights"][i]
    result = dict(candidate_id=digest([spec, i]), event_id=a["event_id"],
        bout_id=f["bout_id"], fighter_a=f["a"], fighter_b=f["b"],
        scheduled_rounds=f["scheduled_rounds"], stage_a_sha256=digest(a), sportsbook="FanDuel",
        market_spec=spec, american_odds=price, quoted_at_utc=PUB, source_reference="FIXTURE",
        source_sha256=SHA, status="OPEN", verified=True, scope="FIXTURE")
    return {**result, **changes}


def facts(**kw):
    return dict(dict(status="DECISIVE", winner="a", method="SUB", elapsed_seconds=750,
                scheduled_rounds=3, last_round_signaled=3, all_rounds_completed=False,
                draw_offered=True), **kw)


def slip(a, spec, odds, bid):
    return dict(scope="FIXTURE", sportsbook="FanDuel", event_id=a["event_id"], bout_id=bid,
                market_spec=spec, verified=True, quoted_at_utc=AT, source_reference="FIXTURE",
                source_sha256=SHA, american_odds=odds)


class MarketTests(unittest.TestCase):
    def setUp(self):
        self.a = stage()

    def prices(self, *quotes, **kwargs):
        return full_card(self.a, list(quotes), AT, **kwargs)["picks"]

    def test_only_offered_line(self):
        a = self.a
        for qs in ([quote(a, OVER), quote(a, UNDER)], [quote(a, UNDER), quote(a, OVER)]):
            t = self.prices(*qs)[2]
            self.assertEqual(t["market_spec"], OVER)
            self.assertEqual(t["probability"], .58)
        self.assertAlmostEqual(self.prices(quote(a, UNDER))[2]["probability"], .42)

    def test_sides_and_typed_markets(self):
        for spec, expected in [(GTD, .55), (dict(GTD, outcome="NO"), .45), (R3, .33),
                               (dict(R3, outcome="YES"), .67)]:
            self.assertEqual(self.prices(quote(self.a, spec))[2]["probability"], expected)
        r = self.prices(quote(self.a, dict(ML, side="b")), quote(self.a, dict(METHOD, method="DEC")),
                        quote(self.a, dict(kind="fight_end_method", method="SUB")))
        self.assertEqual([x["status"] for x in r], ["MISSING_PRICE", "MISSING_PRICE", "UNAVAILABLE"])

    def test_no_quote_no_interpolation(self):
        for q in [quote(self.a, dict(OVER, threshold=1.75)), quote(self.a, dict(OVER, threshold=.5)),
                  quote(self.a, OVER, None), quote(self.a, GTD, verified=False),
                  quote(self.a, GTD, status="SUSPENDED")]:
            self.assertIsNone(self.prices(q)[2]["market_spec"])
        self.assertIsNone(self.prices()[2]["probability"])

    def test_strict_identity_and_clock(self):
        for kw in ({"sportsbook": "Other"}, {"scope": "LIVE"}, {"fighter_a": "other"},
                   {"bout_id": "bad"}, {"event_id": "bad"}, {"stage_a_sha256": SHA},
                   {"scheduled_rounds": 5}, {"source_reference": ""}, {"source_sha256": "x"},
                   {"quoted_at_utc": "2027-01-01T09:59:59Z"}, {"quoted_at_utc": START},
                   {"quoted_at_utc": LATER}, {"quoted_at_utc": AT[:-1]},
                   {"american_odds": True}, {"american_odds": -99}, {"model_p": .9}):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                self.prices(quote(self.a, OVER, **kw))
        with self.assertRaises(ValueError):
            board(self.a, [], START)
        with self.assertRaises(ValueError):
            self.prices(quote(self.a, dict(R3, round=4)))

    def test_updates_and_withdrawal(self):
        q = quote(self.a, GTD)
        newer = dict(q, candidate_id="new", quoted_at_utc=AT, american_odds=115)
        self.assertEqual(self.prices(newer, q, q)[2]["quote"], newer)
        self.assertIsNone(self.prices(q, dict(newer, status="CLOSED"))[2]["quote"])
        for case in (dict(q, american_odds=111), dict(q, candidate_id="second", american_odds=151)):
            with self.assertRaises(ValueError):
                self.prices(newer, q, case)

    def test_research_policy_and_no_minimum(self):
        q = [quote(self.a, OVER, -400), quote(self.a, GTD, 300)]
        self.assertEqual(self.prices(*q)[2]["market_spec"], OVER)
        self.assertEqual(self.prices(*q, ranking="ev_then_probability")[2]["market_spec"], GTD)
        with self.assertRaises(ValueError):
            self.prices(*q, ranking="arbitrary")

    def test_no_leakage(self):
        for key in ("price", "odds", "actual_winner"):
            a = stage()
            a["fights"][0]["components"]["sample"][key] = 0
            a["forecast_sha256"] = digest(a["fights"])
            with self.assertRaises(ValueError):
                validate_stage(a)
        for changes in (dict(event_date="2026-01-01"), dict(history_through="2027-01-01"),
                        dict(frozen_at_utc="2026-12-20T00:00:00Z"), dict(published_at_utc=START)):
            with self.assertRaises(ValueError):
                validate_stage(dict(self.a, **changes))


class SettlementTests(unittest.TestCase):
    def test_arithmetic(self):
        self.assertEqual(cash("W", +225, "0.4")["net"], Fraction(9,10))
        self.assertEqual(cash("W", -135, "2")["net"], Fraction(40,27))
        self.assertEqual(cash("L", -160, "1")["net"], -1)
        for k in ("P", "V"):
            self.assertEqual(cash(k, 200, "1"), dict(staked=1, risked=0, returned=1, net=0))
        self.assertIsNone(cash("PENDING", -110, "1"))
        self.assertIsNone(cash("W", None, "1"))
        self.assertIsNone(cash("W", +150, None))

    def test_mma_boundaries(self):
        self.assertEqual(grade(OVER, 3, facts()), "L")
        self.assertEqual(grade(UNDER, 3, facts()), "W")
        self.assertEqual(grade(OVER, 3, facts(elapsed_seconds=751)), "W")
        self.assertEqual(grade(GTD, 3, facts(method="DEC")), "L")
        self.assertEqual(grade(dict(METHOD, method="DEC"), 3, facts(method="DEC")), "W")
        for last, expect in ((None, "PENDING"), (2, "W"), (3, "L")):
            r = facts(elapsed_seconds=600, last_round_signaled=last)
            validate_result(r)
            self.assertEqual(grade(R3, 3, r), expect)
        with self.assertRaises(ValueError):
            validate_result(facts(all_rounds_completed=True))

    def test_exceptions(self):
        for status in ("REPLACED", "CANCELED_VOID", "POSTPONED_OVER_48H"):
            r = facts(status=status, winner=None, method=None, elapsed_seconds=None,
                      last_round_signaled=None, all_rounds_completed=None)
            validate_result(r)
            self.assertEqual([grade(s, 3, r) for s in [GTD, ML, METHOD]], ["V"]*3)
        r = facts(status="NC", method=None, winner=None)
        self.assertEqual([grade(s, 3, r) for s in [ML, METHOD, GTD]], ["V", "V", "PENDING"])
        self.assertEqual(grade(METHOD, 3, facts(status="DQ", method=None)), "V")
        r = facts(status="DRAW", method=None, winner=None, elapsed_seconds=900, all_rounds_completed=True)
        self.assertEqual([grade(s, 3, r) for s in [ML, METHOD, GTD]], ["V", "L", "W"])
        self.assertEqual(grade(METHOD, 3, dict(r, draw_offered=None)), "PENDING")
        self.assertEqual([grade(s, 3, facts()) for s in [ML, METHOD, GTD] if s], ["W", "W", "L"])
        self.assertEqual([grade(s, 5, facts()) for s in [ML, METHOD, GTD]], ["W", "V", "V"])


class JournalTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/"fixture.sqlite"
        self.s = Season.create(self.path, "FIXTURE", hypothetical_units="1")
        self.a = stage()
        self.f = self.s.stage(self.a)
        self.bid = self.a["fights"][0]["bout_id"]
        self.qs = [quote(self.a, ML, -135), quote(self.a, OVER, +150)]

    def test_persistence_concurrent_retry_pass_and_no_price(self):
        with ThreadPoolExecutor(max_workers=3) as pool:
            ids = list(pool.map(lambda _: self.s.card(self.f, self.qs, AT), range(3)))
        self.assertEqual(len(set(ids)), 1)
        self.assertIn(self.s.card(self.f, list(reversed(self.qs)), AT), ids)
        self.s.official(self.f, {}, AT)
        s = Season(self.path, "FIXTURE")
        self.assertEqual(len(s.entries()), 5)
        self.assertEqual(s.stage(self.a), self.f)
        before = s.report()
        self.assertEqual(before["official"]["ytd"]["picks"], 0)
        self.assertEqual(before["actual"]["ytd"]["picks"], 0)
        self.assertEqual(before["full_card"]["ytd"]["PENDING"], 3)
        self.assertIsNone(before["full_card"]["ytd"]["units"])
        s.snapshot(self.f, [quote(self.a, ML, -180, quoted_at_utc=LATER)], LATER)
        s.result(self.f, self.bid, facts(), END, "FIXTURE", SHA)
        after = s.report()
        y = after["full_card"]["ytd"]
        self.assertEqual((y["W"], y["L"], y["missing_price"], y["priced"]), (2,1,1,2))
        self.assertEqual(y["units"]["net"], "-7/27")
        self.assertEqual(after["audit"][0]["american_odds"], -135)
        self.assertEqual(after["diagnostic"]["method_only_correct"], 0)
        self.assertEqual(after["diagnostic"]["methods"]["SUB"]["exact_hits"], 1)
        self.assertEqual(after["all_issued"]["ytd"]["picks"], 3)
        with self.assertRaises(ValueError):
            s.card(self.f, [], AT)
        with self.assertRaises(ValueError):
            s.entries(before["head"])
        dest = self.path.with_suffix(".jsonl")
        self.assertEqual(s.export(dest), after["head"])
        with self.assertRaises(FileExistsError):
            s.export(dest)

    def test_corrections(self):
        s = self.s
        s.card(self.f, self.qs, AT)
        origin = s.result(self.f, self.bid, facts(), END, "FIXTURE", SHA)
        with self.assertRaises(ValueError):
            s.result(self.f, self.bid, facts(winner="b"), FIX, "FIXTURE", SHA)
        with self.assertRaises(ValueError):
            s.result(self.f, self.bid, facts(winner="b"), FIX, "FIXTURE", SHA, supersedes=origin)
        new = s.result(self.f, self.bid, facts(winner="b"), FIX, "FIXTURE", SHA,
                       supersedes=origin, reason="fixture transcription")
        self.assertEqual(s.entries()[-1]["data"]["supersedes"], origin)
        self.assertEqual(s.report()["all_issued"]["ytd"]["L"], 3)
        self.assertEqual(s.report()["audit"][0]["basis"], new)
        self.assertEqual(s.result(self.f, self.bid, facts(), END, "FIXTURE", SHA), origin)
        self.assertEqual(s.report()["audit"][0]["basis"], new)

    def test_parlay_actual_and_tags(self):
        s = self.s
        s.card(self.f, self.qs, AT)
        rows = s.report()["audit"]
        leg = rows[0]["pick_id"]
        legs = sorted([leg, rows[2]["pick_id"]])
        s.tag(self.f, leg, "Best Bet", AT)
        with self.assertRaises(ValueError):
            s.issue(self.f, self.bid, ML, AT, model="fixture", version="v")
        dc = dict(kind="double_chance", methods=["SUB", "DEC"], side="a")
        s.issue(self.f, self.bid, dc, AT, model="fixture", version="v", quote=quote(self.a, dc))
        spec = dict(kind="parlay")
        q = slip(self.a, dict(spec, legs=legs), 300, None)
        s.issue(self.f, None, spec, AT, model="fixture", version="v", quote=q, legs=legs)
        pid = s.report()["audit"][-1]["pick_id"]
        s.ticket(self.f, pid, "T", AT, stake="0.5", slip=dict(q, american_odds=250))
        with self.assertRaises(ValueError):
            s.ticket(self.f, pid, "T", AT, stake="1", slip=q)
        s.result(self.f, self.bid, facts(), END, "FIXTURE", SHA)
        self.assertEqual(s.report()["actual"]["ytd"]["PENDING"], 1)
        s.settle("T", "W", END, "FIXTURE", SHA, ticket=True, paid="1.75")
        s.settle(pid, "L", END, "FIXTURE", SHA)
        r = s.report()
        self.assertEqual((r["unique_issued"], r["full_card"]["ytd"]["picks"]), (5,3))
        self.assertEqual(r["actual"]["ytd"]["units"]["net"], "5/4")
        self.assertEqual(r["actual"]["ytd"]["picks"], 1)
        self.assertEqual(r["all_issued"]["category"]["parlay"]["units"]["net"], "-1")
        self.assertEqual(r["all_issued"]["category"]["extra_double_chance"]["W"], 1)
        self.assertEqual(r["audit"][0]["tags"], ["Best Bet"])

    def test_book_result_and_refunds(self):
        self.s.card(self.f, self.qs, AT)
        first, _, last = self.s.report()["audit"]
        prior = self.s.settle(first["pick_id"], "P", END, "FIXTURE", SHA)
        self.s.settle(last["pick_id"], "V", END, "FIXTURE", SHA)
        y = self.s.report()["full_card"]["ytd"]
        self.assertEqual((y["P"], y["V"], y["roi_pct"], y["win_pct"]), (1,1,None,None))
        self.assertEqual(y["units"]["returned"], "2")
        self.s.settle(first["pick_id"], "L", FIX, "FIXTURE", SHA, supersedes=prior, reason="typo")
        self.assertEqual(self.s.report()["full_card"]["ytd"]["roi_pct"], -100)

    def test_two_events_and_revisions(self):
        self.s.card(self.f, self.qs, AT)
        rev = stage(13)
        rev.update(frozen_at_utc=LATER, published_at_utc=LATER)
        with self.assertRaises(ValueError):
            self.s.stage(rev)
        key = self.s.stage(rev, supersedes=self.f, reason="verified replacement")
        with self.assertRaises(ValueError):
            self.s.snapshot(self.f, self.qs, LATER)
        self.s.card(key, [quote(rev, GTD, i=i, quoted_at_utc=LATER) for i in range(13)], LATER)
        r = self.s.report()
        self.assertEqual((r["full_card"]["ytd"]["slots"], r["unique_issued"]), (39,42))
        feb = stage(event="SYNTHETIC FEB")
        for k in ("event_date", "published_at_utc", "frozen_at_utc", "first_fight_utc"):
            feb[k] = feb[k].replace("2027-01", "2027-02")
        other = self.s.stage(feb)
        self.s.card(other, [], feb["published_at_utc"])
        r = self.s.report()
        self.assertEqual(r["full_card"]["ytd"]["picks"], 41)
        self.assertEqual(r["full_card"]["ytd"]["UNAVAILABLE"], 1)
        self.assertEqual(len(r["full_card"]["month"]), 2)

    def test_write_guards(self):
        with self.assertRaises(FileExistsError):
            Season.create(self.path, "FIXTURE")
        with self.assertRaises(ValueError):
            Season(self.path, "LIVE")
        with self.assertRaises(ValueError):
            self.s.stage(dict(self.a, scope="LIVE"))
        with self.assertRaises(ValueError):
            self.s.result(self.f, self.bid, facts(), AT, "FIXTURE", SHA)
        with self.assertRaises(ValueError):
            self.s.card(self.f, self.qs, START)
        with sqlite3.connect(self.path) as db:
            for sql in ("UPDATE entries SET payload='{}'", "DELETE FROM entries",
                        "INSERT OR REPLACE INTO entries SELECT * FROM entries WHERE seq=2"):
                with self.assertRaises(sqlite3.IntegrityError):
                    db.execute(sql)
        self.assertEqual(len(self.s.entries()), 3)

    def test_explicit_gate_separate(self):
        a = stage(event="SYNTHETIC GATE")
        a["fights"][0]["posture"] = "LEAN"
        a["forecast_sha256"] = digest(a["fights"])
        k = self.s.stage(a)
        self.s.card(k, [quote(a, ML, -115)], AT)
        pid = self.s.report()["audit"][0]["pick_id"]
        review = dict(conservative_probability=.59, evidence_quality=.7, stake_units=.5,
                      gates={k: True for k in ("stage_a_supported","research","price","calibration","market_family")},
                      source_reference="FIXTURE", source_sha256=SHA)
        self.s.official(k, {pid: review}, AT)
        r = self.s.report()
        self.assertEqual((r["official"]["ytd"]["picks"], r["actual"]["ytd"]["picks"],
                          r["all_issued"]["ytd"]["picks"]), (1,0,2))
