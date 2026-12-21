"""Fight-week review facts: strict validation, informational notes, picks unchanged."""
from copy import deepcopy
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
from wshlx_ufc import fight_week  # noqa: E402
from wshlx_ufc.season_inputs import lineup, provenance  # noqa: E402
from wshlx_ufc.season_markets import digest  # noqa: E402
from test_season_inputs import AT, SRC, pack  # noqa: E402


def side(**kw):
    s = dict(replacement=False, notice_days=None, missed_weight=False, lbs_over=None)
    s.update(kw)
    return s


def fw(**kw):
    d = dict(a=side(), b=side(), catchweight_lbs=None, altitude_1200m=False, weigh_ins_complete=True, source=SRC)
    d.update(kw)
    return d


class FightWeekTests(unittest.TestCase):
    def test_valid_and_notes(self):
        f = fw(a=side(replacement=True, notice_days=9), b=side(missed_weight=True, lbs_over=3.5), catchweight_lbs=160)
        fight_week.validate(f, provenance, AT)
        n = fight_week.notes(f, {"a": "A", "b": "B"})
        self.assertTrue(any("A: short-notice replacement (9 days)" in x and "34%" in x for x in n))
        self.assertTrue(any("B: missed weight by 3.5 lb" in x and "38%" in x for x in n))
        self.assertTrue(any("A: opponent missed weight" in x and "58%" in x for x in n))
        self.assertIn("Catchweight bout at 160 lb.", n)

    def test_quiet_fight_has_no_fighter_notes(self):
        self.assertEqual(fight_week.notes(fw(), {"a": "A", "b": "B"}), [])

    def test_rejects_guesses_and_bad_shapes(self):
        bad = [
            fw(a=side(notice_days=5)),                                   # notice without replacement
            fw(a=side(missed_weight=False, lbs_over=2.0)),               # pounds without a miss
            fw(weigh_ins_complete=False),                                # weigh-in result before weigh-ins
            fw(a=side(missed_weight=None)),                              # unknown after weigh-ins
            dict(fw(), odds=-150),                                       # extra field
            fw(a=dict(side(), price=1)),                                 # extra side field
            fw(source=dict(SRC, verified=False)),                        # unverified source
            fw(source=dict(SRC, observed_at_utc="2027-01-02T13:00:00Z")),  # observed after cutoff
            fw(a=side(replacement=True, notice_days=-1)),
        ]
        for f in bad:
            with self.assertRaises(Exception):
                fight_week.validate(f, provenance, AT)

    def test_before_weigh_ins(self):
        f = fw(weigh_ins_complete=False, a=side(replacement=True, notice_days=20, missed_weight=None),
               b=side(missed_weight=None))
        fight_week.validate(f, provenance, AT)
        n = fight_week.notes(f, {"a": "A", "b": "B"})
        self.assertIn("Weigh-ins not yet complete; weight facts unknown.", n)
        self.assertTrue(any("20 days' notice" in x for x in n))

    def test_attach_never_changes_frozen_pick(self):
        row = dict(a="A", b="B", official_reference_pick="A", official_reference_probability=0.61,
                   method={"primary_method_forecast_for_grade": {"reference": "DEC"}}, posture="LEAN")
        before = deepcopy(row)
        z = fight_week.attach(row, fw(b=side(replacement=True, notice_days=3)), {"a": "A", "b": "B"})
        self.assertEqual(row, before)
        self.assertEqual({k: v for k, v in z.items() if k != "fight_week"}, before)
        self.assertTrue(z["fight_week"]["informational_only"])

    def test_review_accepts_optional_fight_week(self):
        from build_2027_stage_a import review_for
        inputs = pack()
        _, matches = lineup(inputs)
        item = dict(profile_ids=[inputs["fights"][0][s]["profile_id"] for s in "ab"], rounds=3,
                    weight_class="Flyweight Bout", research_reason="test", downgrade_reason=None,
                    source=SRC, confirmed=True)
        review = dict(event_id=inputs["event_id"], input_manifest_sha256=digest(inputs),
                      weigh_in_source=SRC, fights=[item])
        review_for(matches, inputs, review)                       # old shape still valid
        review["fights"] = [dict(item, fight_week=fw())]
        review_for(matches, inputs, review)                       # new optional field valid
        review["fights"] = [dict(item, fight_week=fw(a=side(lbs_over=2.0)))]
        with self.assertRaises(Exception):
            review_for(matches, inputs, review)


if __name__ == "__main__":
    unittest.main()
