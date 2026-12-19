"""Explicitly synthetic two-stage card, separate shadow and crash recovery check."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from build_2027_stage_a import build
from refit_ufc335_research_heads import load as training_snapshot
from season_2027 import load
from smoke_2027_season_inputs import SOURCE, rehearsal
from wshlx_ufc.season_board import transcribe
from wshlx_ufc.season_inputs import normalize_panel, published_panel
from wshlx_ufc.season_journal import Season
from wshlx_ufc.season_markets import ROOT, digest, full_card, utc

STAMP = "2027-01-01T11:10:00Z"
PUB = "2027-01-01T11:11:00Z"
AT = "2027-01-01T11:12:00Z"
END = "2027-01-02T06:00:00Z"
FIXTURE = "TEST-ONLY ARITHMETIC, NO LIVE QUOTES"


def synthetic_panel(dataset, legacy, v1, work):
    reg = load(ROOT/"research/config/2027_manual_stage_a_v1.json")
    t,_ = training_snapshot(dataset, reg["dataset_manifest_sha256"])
    data,_ = rehearsal(dataset, legacy, work, {"t":t})
    review = dict(event_id=data["event_id"], input_manifest_sha256=digest(data),
        weigh_in_source=SOURCE, fights=[dict(profile_ids=[f[s]["profile_id"] for s in "ab"],
        rounds=f["rounds"],weight_class=f["weight_class"], research_reason="Synthetic replay only",
        downgrade_reason=None, source=SOURCE, confirmed=True) for f in data["fights"]])
    files = build(dataset, work, data, review, rehearsal_time=STAMP)
    raw, final = files["stage_a_model_raw_three_view.json"], files["stage_a_final_selection.json"]
    try:
        published_panel(raw, final, data, PUB)
    except ValueError:
        pass
    else:
        raise AssertionError("fixture accepted by live importer")
    a = normalize_panel(raw, final, data, PUB, fixture=True)
    ref = load(ROOT/"reports/model_health/2026-12-19_SEASON_LEDGER_AND_RESEARCH_VERIFIED.json")["report"]
    blob = (v1/"inputs/synthetic-shadow.json").read_bytes()
    assert digest(blob) == ref["inference"]["output_sha256"]
    shadow = json.loads(blob)
    assert shadow["scope"] == "FIXTURE" and shadow["source_sha256"] == digest(data)
    assert shadow["shadow"]["hypothetical"] and shadow["model_files"] == ref["inference"]["model_files"]
    for row, comp, pair in zip(a["fights"], shadow["shadow"]["fights"],shadow["regional"],strict=True):
        assert [row["id_a"],row["id_b"]] == pair["ids"]
        assert all(row[key] == comp[key] for key in ("a","b","scheduled_rounds"))
        assert row["native"]["final"]["weight_class"] == comp["weight_class"]
        assert len(comp["components"]) == 10 and len(row["components"]) == 3
        assert row["model"] == "Reference" and row["native"]["final"]["official_reference_pick"] == row[row["winner"]]
    # Separate read-only diagnostics. No influence on prices, approved picks or stakes.
    a["fixture_comparison"] = shadow
    assert a["fights"][-1]["native"]["raw"]["evidence_density"]["a_prior_ufc_bouts"] == 0
    assert a["fights"][-1]["native"]["raw"]["evidence_density"]["b_reach"] is None
    return a, {k:digest(v) for k,v in files.items()}


def mock_screen(a, work):
    # Constants from tests/test_season_2027.py, never source evidence or a real board.
    rows = []
    for i,f in enumerate(a["fights"]):
        def add(market, price, val=None, line=None, side=None):
            rows.append(dict(source="test", bout_id=f["bout_id"],profile_ids=[f["id_a"],f["id_b"]],
                scheduled_rounds=f["scheduled_rounds"],fighter_id=f["id_"+side] if side else None,
                display=FIXTURE, market=market, line=line, selection=val, american=price, status="OPEN"))
        add("Moneyline","-135",side=f["winner"])
        add("Method of Victory","+225",f["method"],side=f["winner"])
        if i%3 == 0:
            add("Total Rounds","-120","OVER","2.5")
            add("Total Rounds","-120","UNDER","2.5")
        elif i%3 == 1:
            add("Fight to Go the Distance","+150","NO")
        else:
            add("Fight to Start Round","-120","YES",2)
    file = json.dumps(rows,sort_keys=True).encode()
    sha = digest(file)
    (work/sha).write_bytes(file)
    return dict(scope="FIXTURE",event_id=a["event_id"],stage_a_sha256=digest(a),sportsbook="FanDuel",
                jurisdiction="VA",board_reviewed=True,unavailable={},outcomes=rows,
                sources={"test":dict(source_reference=FIXTURE,source_sha256=sha,quoted_at_utc=AT,verified=True)})


def exercise(a, work, out):
    s = Season.create(out/"fixture.sqlite","FIXTURE",hypothetical_units="1")
    freeze = s.stage(a)
    screen = mock_screen(a,work)
    quotes = transcribe(a,screen,AT,work)
    no = full_card(a,[],AT)["picks"]
    assert sum(p["status"] == "UNAVAILABLE" for p in no) == 13
    assert sum(p["status"] == "MISSING_PRICE" for p in no) == 26
    card = s.card(freeze,quotes,AT,transcription=screen)
    assert card == s.card(freeze,list(reversed(quotes)),AT,transcription=screen)
    s.official(freeze,{},AT)
    before = s.report()
    assert before["full_card"]["ytd"]["PENDING"] == 39
    selected = before["audit"][2::3]
    for i,(f,pick) in enumerate(zip(a["fights"],selected,strict=True)):
        spec = pick["market_spec"]
        assert pick["quote"] in quotes and spec == pick["quote"]["market_spec"]
        assert spec["kind"] == ("total_rounds","goes_distance","round_to_start")[i%3]
        if i%3 == 0:
            assert spec["threshold"] == 2.5
            assert f["timing"]["OVER_1.5"]["yes"] >= f["timing"]["OVER_2.5"]["yes"]
            assert pick["probability"] == f["timing"]["OVER_2.5"]["yes" if spec["direction"]=="OVER" else "no"]
    pre = s.export(out/"pregame.jsonl")
    restored = Season.restore(out/"resumed.sqlite","FIXTURE",out/"pregame.jsonl",pinned_head=pre)
    assert s.report(pre) == restored.report(pre)
    for i,f in enumerate(a["fights"]):
        canceled = i == 12
        r = dict(status="CANCELED_VOID" if canceled else "DECISIVE",
                 winner=None if canceled else "ab"[i%2], method=None if canceled else "SUB",
                 elapsed_seconds=None if canceled else 750, scheduled_rounds=f["scheduled_rounds"],
                 last_round_signaled=None if canceled else 3, all_rounds_completed=None if canceled else False,
                 draw_offered=None)
        restored.result(freeze,f["bout_id"],r,END,FIXTURE,digest(r))
    report = restored.report()
    y = report["full_card"]["ytd"]
    assert (y["slots"],y["priced"],y["V"],y["PENDING"],report["unique_issued"]) == (39,39,3,0,39)
    assert y["units"]["risked"] == "36" and report["all_issued"]["ytd"] == y
    assert report["actual"]["ytd"]["picks"] == report["official"]["ytd"]["picks"] == 0
    assert report["diagnostic"]["decisive"] == 12
    assert s.report(pre) == before
    head = restored.export(out/"graded.jsonl")
    replay = Season.restore(work/"replay.sqlite","FIXTURE",out/"graded.jsonl",pinned_head=head)
    assert replay.report(head) == report
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return dict(locked_slots=39, exact_selected_totals=5, distance=4, round_start=4, no_board_unavailable=13,
                no_board_unpriced=26, canceled_slots=3, settled_fixture_risk="36", duplicate_ignored=True,
                recovered_before_and_after=True, before=pre, after=head, original_unchanged=True)


def run(dataset, legacy, v1, output):
    output.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        a, hashes = synthetic_panel(dataset,legacy,v1,work)
        result = exercise(a,work,output)
    r = dict(schema="WSHLX_FULL_CARD_RECOVERY_V1",scope="FIXTURE", native_files=hashes,
             native_models=["Reference","Historical","Unified"], native_views=len(a["fights"])*3,
             shadow_components=130, legacy_model_files=9, label_invariance=True, fixture_rejected_live=True,
             **result, files={f.name:digest(f.read_bytes()) for f in output.iterdir()},
             official_plays=0,actual_tickets=0,live_certified=False,production_changes=False,prospective_credit=0)
    (output/"manifest.json").write_text(json.dumps(r,indent=2)+"\n")
    print("FULL_CARD_RECOVERY",json.dumps(r))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for field in ("dataset","legacy","v1","output"):
        p.add_argument(field,type=Path)
    run(**vars(p.parse_args()))
