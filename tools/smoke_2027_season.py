"""One-shot integration verification. Only isolated fixture journal files are written."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from wshlx_ufc.season_journal import Season
from wshlx_ufc.season_markets import (ROOT, digest, shadow_input, reference_rows, policy_hash,
                                      odds_blind, full_card)

LOCK = "2027-01-01T10:00:00Z"
SOURCE = "SYNTHETIC CONTRACT ONLY"
TOTAL = {"kind":"total_rounds", "direction":"OVER", "threshold":2.5}
GTD = {"kind":"goes_distance", "outcome":"NO"}
ROUND = {"kind":"round_to_start", "round":2, "outcome":"NO"}


def fixture_quote(a, i, spec, odds, source_hash):
    f = a["fights"][i]
    return dict(candidate_id=digest([i,spec]), scope="FIXTURE", event_id=a["event_id"],
                bout_id=f["bout_id"], fighter_a=f["a"], fighter_b=f["b"],
                scheduled_rounds=f["scheduled_rounds"], stage_a_sha256=digest(a),
                sportsbook="FanDuel", market_spec=spec, american_odds=odds, quoted_at_utc=LOCK,
                source_reference=SOURCE, source_sha256=source_hash, status="OPEN", verified=True)


def exercise(archive, legacy, dest):
    receipt = json.loads((ROOT/"reports/model_health/2026-12-18_STAGE_A_SHADOW_SMOKE_VERIFIED.json").read_bytes())
    assert json.loads((archive/"manifest.json").read_bytes()) == receipt["report"]
    a = shadow_input(archive/"lock", receipt["report"], "fixture-shadow")
    assert len(a["fights"]) == 3
    f = a["fights"][0]
    assert f["timing"]["OVER_1.5"]["yes"] > f["timing"]["OVER_2.5"]["yes"]
    # Prices here are math fixtures only. These rows are never written to live storage.
    specs = [(0,TOTAL,-110), (0,dict(TOTAL,direction="UNDER"),-110), (1,GTD,-120), (2,ROUND,110)]
    for i, fight in enumerate(a["fights"]):
        specs.extend([(i,dict(kind="moneyline",side=fight["winner"]),-135),
                      (i,dict(kind="method",side=fight["winner"],method=fight["method"]),180)])
    qs = [fixture_quote(a, i, spec, price, digest(specs)) for i,spec,price in specs]
    s = Season.create(dest/"fixture.sqlite", "FIXTURE", hypothetical_units="1")
    key = s.stage(a)
    original = s.card(key, qs, LOCK)
    assert s.card(key, qs, LOCK) == original
    s.official(key, {}, LOCK)
    s = Season(dest/"fixture.sqlite", "FIXTURE")
    before = s.report()
    assert [r["market_spec"] for r in before["audit"][2::3]] == [TOTAL,GTD,ROUND]
    assert before["audit"][2]["probability"] == f["timing"]["OVER_2.5"]["yes"]
    assert [r["market_spec"]["side"] for r in before["audit"][::3]] == [v["winner"] for v in a["fights"]]
    assert [r["market_spec"]["method"] for r in before["audit"][1::3]] == [v["method"] for v in a["fights"]]
    assert before["full_card"]["ytd"]["PENDING"] == 9 and before["actual"]["ytd"]["picks"] == 0
    for i, fight in enumerate(a["fights"]):
        r = dict(status="DECISIVE", winner="a", method="SUB", elapsed_seconds=750 if not i else 100,
                 scheduled_rounds=fight["scheduled_rounds"], last_round_signaled=3 if not i else 1,
                 all_rounds_completed=False, draw_offered=True)
        s.result(key, fight["bout_id"], r, "2027-01-02T00:00:00Z", SOURCE, digest(r))
    after = s.report()
    assert after["audit"][2]["outcome"] == "L" and after["full_card"]["ytd"]["priced_settled"] == 9
    assert after["unique_issued"] == 9 and after["official"]["ytd"]["picks"] == 0
    assert after["actual"]["ytd"]["units"] is None
    assert s.export(dest/"fixture.jsonl") == after["head"]
    (dest/"fixture-report.json").write_text(json.dumps(after, indent=2, allow_nan=False)+"\n")

    final = (legacy/"stage_a_final_selection.json").read_bytes()
    raw = (legacy/"stage_a_model_raw_three_view.json").read_bytes()
    assert digest(final) == "d7dd314a56c43fda3654a0f79bfd4d9d33c0afda30bbe2653501684b9cf2e583"
    assert digest(raw) == "d789de2454773d360752b04907f2992756d016928a311032284c84a40fc01013"
    old = reference_rows(final,raw,"legacy-diagnostic")
    odds_blind(old)
    assert len(old) == 13 and all(len(r["components"]) == 3 for r in old)
    # Do not date-shift or regrade this 2026 card. Its screenshot times were unverified.
    assert (legacy/"stage_a_final_selection.json").read_bytes() == final
    assert digest((archive/"lock"/"forecasts.json").read_bytes()) == receipt["report"]["forecast_sha256"]
    return dict(schema="WSHLX_2027_LEDGER_REHEARSAL_V1", shadow_manifest_sha256=receipt["report"]["freeze_sha256"],
                policy_sha256=policy_hash(), fixture_only=True, primary_slots=9, priced_fixture_slots=9,
                unavailable_without_board=sum(p["status"]=="UNAVAILABLE" for p in full_card(a,[],LOCK)["picks"]),
                selected_fixture_specs=[TOTAL,GTD,ROUND], p_over15=f["timing"]["OVER_1.5"]["yes"],
                selected_over25_p=before["audit"][2]["probability"], ledger_head=after["head"],
                exact_midpoint_under=True, repeat_deduplicated=True, legacy_three_view_read_only=len(old),
                legacy_stage_sha256=digest(final), official_plays=0, actual_tickets=0, real_card_predictions=0,
                production_changes=False, prospective_credit=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("archive","legacy","output"):
        parser.add_argument(k, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    result = exercise(args.archive, args.legacy, args.output)
    with TemporaryDirectory() as tmp:
        assert exercise(args.archive, args.legacy, Path(tmp)) == result
        for name in ("fixture.jsonl","fixture-report.json"):
            assert (args.output/name).read_bytes() == (Path(tmp)/name).read_bytes()
    result["files"] = {f.name:digest(f.read_bytes()) for f in args.output.iterdir()}
    (args.output/"manifest.json").write_text(json.dumps(result, indent=2)+"\n")
    print("SEASON_REHEARSAL", json.dumps(result))
