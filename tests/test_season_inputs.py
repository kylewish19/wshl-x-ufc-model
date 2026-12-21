"""Pre-event source checks using in-memory test metadata only."""
from copy import deepcopy
from datetime import datetime, timezone
from io import BytesIO
import json
import unittest
from zipfile import ZipFile

from wshlx_ufc.season_inputs import BRANCH, REPO, lineup, verified_publication
from wshlx_ufc.season_markets import digest

AT = "2027-01-02T12:00:00Z"
START = "2027-01-02T20:00:00Z"
SHA = digest("contract")
SRC = dict(reference="test-source", sha256=SHA, observed_at_utc=AT, verified=True)


def pack():
    fighters = [dict(profile_id=str(i)*16, name=f"Fighter {i}", aliases=[f"Alias {i}"],
                     source=SRC, prior_ufc_bouts=i, height=None, reach=None, stance=None, dob=None,
                     regional_id=None) for i in (0,1)]
    a, b = [dict(profile_id=x["profile_id"], name=x["aliases"][0]) for x in fighters]
    h = dict(training_through="2026-12-12", history_through="2026-12-12",
             checked_through="2027-01-01", files={"data": SHA}, source=SRC, complete=True)
    return dict(event="Contract example", event_id="fixture-2027", event_date=AT[:10], first_fight_utc=START,
                as_of_utc=AT, scope="FIXTURE", schedule_source=SRC, profiles=fighters, history=h,
                fights=[dict(a=a, b=b, rounds=3, weight_class="Flyweight Bout", source=SRC)])


def archive():
    # Simulate an external publication at a future time using an isolated caller clock.
    d = pack()
    d["scope"] = "LIVE"
    ids = [dict(ufcstats_profile_id=p["profile_id"], source_name=p["name"]) for p in d["profiles"]]
    basic = dict(event=d["event"], event_date=AT[:10], first_fight_utc=START,
                 history_through=d["history"]["history_through"], odds_used=False, bet_authorized=False)
    row = dict(fight_no=1, identities=ids, a="Fighter 0", b="Fighter 1", scheduled_rounds=3,
               weight_class="Flyweight Bout")
    raw = dict(**basic, model_hashes={"reference": SHA}, registration_sha256=SHA,
               input_manifest_sha256=digest(d), dataset_hashes=d["history"]["files"],
               fights=[dict(**row, scheduled_seconds=900, winner_reference_pick="Fighter 0",
               winner_reference_p_a=.6, joint_calibrated=dict(
                    A_KO=.1,A_SUB=.2,A_DEC=.3,B_KO=.1,B_SUB=.1,B_DEC=.2),
               timing_v033_direct=dict(GTD_YES=.52,GTD_NO=.48))])
    data = json.dumps(raw).encode()
    final = dict(**basic, raw_model_sha256=digest(data), run_kind="OFFICIAL_STAGE_A",
             stage_a_frozen=True, frozen_at_utc=AT,
             fights=[dict(**row, official_reference_pick="Fighter 0", official_reference_probability=.6,
                      winner_views={"reference": {}, "historical_shadow": {}, "oof_unified_shadow": {}},
                      stage_a_posture="PASS", evidence_density={"a_prior_ufc_bouts":0,"b_prior_ufc_bouts":1},
                      method={"primary_method_forecast_for_grade":{"reference":"DEC"},
                              "winner_plus_method_current_direct":{"DEC":.3}})])
    buf = BytesIO()
    with ZipFile(buf, "w") as archive:
        archive.writestr("stage_a_model_raw_three_view.json", data)
        archive.writestr("stage_a_final_selection.json", json.dumps(final))
        archive.writestr("inputs.json", json.dumps(d))
    blob = buf.getvalue()
    run = dict(id=1, repository={"full_name":REPO}, head_branch=BRANCH, head_sha="f"*40, run_attempt=1,
               path=".github/workflows/ufc-2027-stage-a-publication.yml", event="push", status="completed",
               conclusion="success", run_started_at=AT, updated_at="2027-01-02T12:02:00Z")
    artifact = dict(id=2, name="ufc-2027-stage-a-1-1", created_at="2027-01-02T12:01:00Z",
                    size_in_bytes=len(blob), expired=False, digest="sha256:"+digest(blob),
                    workflow_run=dict(id=1,head_sha=run["head_sha"]))
    return blob, run, artifact


class SourceTests(unittest.TestCase):
    def test_alias_and_rejections(self):
        data = pack()
        self.assertEqual(lineup(data)[1][0][:2], ("0"*16,"1"*16))
        for bad in (dict(data, as_of_utc=START), dict(data, history=dict(data["history"],complete=False)),
                    dict(data, history=dict(data["history"],checked_through="2026-12-13")),
                    dict(data, schedule_source=dict(SRC,observed_at_utc=START)),
                    dict(data, fights=data["fights"]*2), dict(data, odds=None)):
            with self.assertRaises(ValueError):
                lineup(bad)
        for change in (dict(aliases=["Alias 1"]),dict(name="Bruno Silva"),
                       dict(height=0), dict(source=dict(SRC,verified=False)),dict(prior_ufc_bouts=True)):
            bad = deepcopy(data)
            bad["profiles"][0].update(change)
            with self.assertRaises(ValueError):
                lineup(bad)

    def test_verified_panel_clock_and_bytes(self):
        blob, run, art = archive()
        now = datetime(2027,1,2,15,tzinfo=timezone.utc)
        a = verified_publication(blob,run,art,now)
        self.assertEqual(a["fights"][0]["winner"],"a")
        for args in ((blob+b"x",run,art,now), (blob,dict(run,run_attempt=2),art,now),
                     (blob,run,dict(art,expired=True),now), (blob,run,art,datetime.fromisoformat(START)),
                     (blob,run,dict(art,created_at=START),now)):
            with self.assertRaises(ValueError):
                verified_publication(*args)
