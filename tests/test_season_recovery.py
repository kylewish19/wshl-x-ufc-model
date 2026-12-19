"""Portable journal, publication and exact manual capture tests. No live records."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from test_season_2027 import (stage, quote, slip, facts, ML, OVER, AT, LATER, END, FIX,
                              PUB, START, SHA, Season, digest)
from wshlx_ufc.season_board import transcribe
from wshlx_ufc.season_markets import full_card


def capture(a, root, screen=None):
    content = b"SYNTHETIC TEST ONLY"
    sha = digest(content)
    (root/sha).write_bytes(content)
    f = a["fights"][0]
    row = dict(bout_id=f["bout_id"], source="file1", profile_ids=[f["id_a"],f["id_b"]],
               scheduled_rounds=f["scheduled_rounds"], fighter_id=None, display="Test O 2.5",
               market="Total Rounds", line="2.5", selection="OVER", american="−125", status="OPEN")
    return dict(scope="FIXTURE", event_id=a["event_id"], stage_a_sha256=digest(a), sportsbook="FanDuel",
                jurisdiction="VA", board_reviewed=True, unavailable={},
                sources={"file1":dict(source_reference="TEST", source_sha256=sha,
                                     quoted_at_utc=PUB, verified=True)}, outcomes=screen or [row])


class Recovery(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.a = stage()
        self.s = Season.create(self.root/"original", "FIXTURE", hypothetical_units="1")
        self.key = self.s.stage(self.a)
        self.bout = self.a["fights"][0]["bout_id"]
        self.out = self.root/"rows.jsonl"

    def test_recover_all_actions_then_append_without_touching_source(self):
        s = self.s
        s.card(self.key, [quote(self.a, ML), quote(self.a, OVER)], AT)
        pid = s.report()["audit"][0]["pick_id"]
        s.tag(self.key, pid, "Best Bet", AT)
        s.ticket(self.key, pid, "reported", AT, stake=".5", slip=slip(self.a, ML, -125, self.bout))
        s.snapshot(self.key, [], LATER)
        p = s.result(self.key, self.bout, facts(), END, "fixture", SHA)
        s.result(self.key, self.bout, facts(winner="b"), FIX, "fixture", SHA, supersedes=p, reason="typo")
        head = s.export(self.out)
        restored = Season.restore(self.root/"copy", "FIXTURE", self.out, pinned_head=head)
        self.assertEqual(restored.report(head), s.report(head))
        self.assertEqual(restored.entries(), s.entries())
        restored.settle("reported", "L", FIX, "fixture", SHA, ticket=True)
        self.assertEqual(restored.report()["actual"]["ytd"]["units"]["net"], "-1/2")
        self.assertEqual(s.report(head)["actual"]["ytd"]["PENDING"], 1)
        self.assertEqual(self.out.stat().st_mode & 0o077, 0)
        with self.assertRaises(ValueError):
            Season.restore(s.path,"FIXTURE",self.out,pinned_head=head)

    def test_corruption_never_creates_a_journal(self):
        self.s.card(self.key, [], AT)
        head = self.s.export(self.out)
        raw = self.out.read_bytes()
        for blob,scope in [(raw, "LIVE"), (raw[:-2], "FIXTURE"),
                           (b"".join(raw.splitlines(keepends=True)[:-1]), "FIXTURE"),
                           (raw.replace(b"Test A0",b"Test A1"),"FIXTURE"),
                           (raw.replace(b'"seq":3',b'"seq":0'),"FIXTURE")]:
            dest = self.root/"invalid"
            self.out.write_bytes(blob)
            with self.assertRaises(ValueError):
                Season.restore(dest,scope,self.out,pinned_head=head)
            self.assertFalse(dest.exists())

    def test_stale_writer(self):
        other = Season(self.s.path,"FIXTURE",expected_head=self.s.entries()[-1]["sha256"])
        self.s.card(self.key, [], AT)
        with self.assertRaisesRegex(ValueError,"changed since"):
            other.snapshot(self.key, [], LATER)
        self.assertEqual(len(self.s.entries()), 4)

    def test_official_sizing_and_results_separate(self):
        a = stage(event="SIDE EXAMPLE")
        a["fights"][0]["posture"] = "SIDE"
        a["forecast_sha256"] = digest(a["fights"])
        k = self.s.stage(a)
        self.s.card(k,[quote(a,ML,-115)],AT)
        pid = self.s.report()["audit"][0]["pick_id"]
        review = dict(conservative_probability=.59, evidence_quality=.7, stake_units=.5,
                      gates={x:True for x in ("stage_a_supported","research","price","calibration","market_family")},
                      source_reference="FIXTURE",source_sha256=SHA)
        self.s.official(k,{pid:review},AT)
        self.s.result(k,a["fights"][0]["bout_id"],facts(),END,"fixture",SHA)
        r = self.s.report()
        self.assertEqual(r["official"]["ytd"]["units"]["risked"], "1")
        self.assertEqual(r["official_recommended_stakes"]["ytd"]["units"]["risked"], "1/2")
        self.assertIsNone(r["actual"]["ytd"]["units"])
        self.s.settle(pid,"V",FIX,"fixture",SHA)
        r = self.s.report()
        self.assertEqual(r["official"]["ytd"]["V"],1)
        self.assertEqual(r["forecast_accuracy"]["winner"]["correct"],1)
        self.assertEqual(r["forecast_accuracy"]["winner_method"]["correct"],1)
        self.assertEqual(r["forecast_accuracy"]["method_only"]["correct"],0)

    def test_prices_from_evidence_only(self):
        c = capture(self.a,self.root)
        over = c["outcomes"][0]
        c["outcomes"].append(dict(over,selection="UNDER",american="+105",display="Test U 2.5"))
        qs = transcribe(self.a,c,AT,self.root)
        self.s.card(self.key, qs, AT, transcription=c)
        self.assertEqual(self.s.entries()[-1]["data"]["transcription"],c)
        t = self.s.report()["audit"][2]
        self.assertEqual((t["market_spec"],t["american_odds"],t["probability"]), (OVER,-125,.58))
        for name,val in (("american","-099"),("american","100"),("line",None),
                         ("line","1.5+"),("profile_ids",["p0b","p0a"]),("market","Round/Method")):
            bad=deepcopy(c)
            bad["outcomes"][0][name]=val
            with self.assertRaises(ValueError):
                transcribe(self.a,bad,AT,self.root)
        for change in (dict(scope="LIVE"),dict(sportsbook="Other"),dict(board_reviewed=False),
                       dict(jurisdiction="NJ"),dict(stage_a_sha256=SHA)):
            with self.assertRaises(ValueError):
                transcribe(self.a,dict(c,**change),AT,self.root)
        (self.root/c["sources"]["file1"]["source_sha256"]).write_bytes(b"edited")
        with self.assertRaises(ValueError):
            transcribe(self.a,c,AT,self.root)

    def test_all_typed_sides_and_missing_fight(self):
        a = stage(2)
        c = capture(a,self.root)
        template = c["outcomes"][0]
        with self.assertRaises(ValueError):
            transcribe(a,c,AT,self.root)
        c["unavailable"][a["fights"][1]["bout_id"]] = "No board"
        for market,line,selection,fighter,kind in [
            ("Moneyline",None,None,"p0a","moneyline"),
            ("Method of Victory",None,"SUB","p0a","method"),
            ("Double Chance",None,["DEC","SUB"],"p0a","double_chance"),
            ("Fight to Go the Distance",None,"NO",None,"goes_distance"),
            ("Fight to Start Round",3,"NO",None,"round_to_start")]:
            c["outcomes"] = [dict(template,market=market,line=line,selection=selection,fighter_id=fighter)]
            quotes = transcribe(a,c,AT,self.root)
            self.assertEqual(quotes[0]["market_spec"]["kind"],kind)
            self.assertEqual(full_card(a,quotes,AT)["picks"][-1]["status"],"UNAVAILABLE")

    def test_no_stale_additional_price(self):
        self.s.card(self.key,[],AT)
        self.s.snapshot(self.key,[],LATER)
        with self.assertRaises(ValueError):
            self.s.issue(self.key,self.bout,OVER,LATER,model="extra",version="1",quote=quote(self.a,OVER))
        with self.assertRaises(ValueError):
            self.s.issue(self.key,self.bout,OVER,LATER,model="extra",version="1",quote={})

    def test_duplicate_source_cannot_move_capture_time(self):
        c = capture(self.a,self.root)
        c["sources"]["file2"] = dict(c["sources"]["file1"],quoted_at_utc=AT)
        c["outcomes"].append(dict(c["outcomes"][0],source="file2",american="+160"))
        with self.assertRaisesRegex(ValueError,"conflicting capture"):
            transcribe(self.a,c,AT,self.root)

    def test_live_partition_cannot_bypass_evidence(self):
        # Test only rejections using an empty private partition. No synthetic rows are admitted.
        path = self.root/"no-picks"
        live = Season.create(path,"LIVE",hypothetical_units="1")
        head = live.entries()[-1]["sha256"]
        with self.assertRaisesRegex(ValueError,"pin the independently"):
            live.stage(self.a)
        db = Season(path,"LIVE",expected_head=head,evidence_dir=self.root)
        with self.assertRaisesRegex(ValueError,"scope"):
            db.stage(self.a)
        with self.assertRaisesRegex(ValueError,"transcription"):
            db.card(self.key,[quote(self.a,OVER)],AT)
        with self.assertRaisesRegex(ValueError,"missing or changed"):
            db.result(self.key,self.bout,facts(),END,"unavailable",SHA)
        with self.assertRaisesRegex(ValueError,"authenticated"):
            db.stage(dict(self.a,scope="LIVE"))
        self.assertEqual(db.report(head)["unique_issued"],0)

    def test_duplicate_regional_profile_is_rejected(self):
        from test_season_inputs import pack
        from wshlx_ufc.season_inputs import lineup
        a = pack()
        for p in a["profiles"]:
            p["regional_id"] = 999
        with self.assertRaisesRegex(ValueError,"regional ID shared"):
            lineup(a)
