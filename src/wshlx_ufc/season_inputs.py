"""Price-free identity, evidence and publication checks for the existing panel.

Callers retrieve GitHub responses and verify what each primary source says.
Matching a checksum alone cannot prove a screenshot or an identity is genuine.
"""
from datetime import date, datetime, timezone
from io import BytesIO
import json
import re
import zipfile

from .season_markets import (ROOT, check, digest, evidence, fingerprint, odds_blind, reference_rows,
                             text, utc, validate_stage)

REPO = "kylewish19/wshl-x-ufc-model"
BRANCH = "feature/historical-conditional-rates"
PROFILE = re.compile(r"[0-9a-f]{16}")


def provenance(source, cutoff):
    check(set(source) == {"reference", "sha256", "observed_at_utc", "verified"}
          and source["verified"] is True, "unverified input source")
    evidence(source["reference"], source["sha256"])
    check(utc(source["observed_at_utc"]) <= utc(cutoff), "late source")


def lineup(data):
    """No fuzzy name joins. Resolve approved aliases to the exact UFCStats ID."""
    odds_blind(data)
    check(set(data) == {"scope", "event_id", "event", "event_date", "first_fight_utc",
                        "as_of_utc", "schedule_source", "profiles", "fights", "history"},
          "input fields")
    check(data["scope"] in ("FIXTURE", "LIVE"), "scope")
    text(data["event"])
    text(data["event_id"])
    day = date.fromisoformat(data["event_date"])
    at = data["as_of_utc"]
    start = utc(data["first_fight_utc"])
    check(day.year == 2027 and abs((day - start.date()).days) <= 1 and utc(at) < start,
          "invalid event date or start")
    provenance(data["schedule_source"], at)
    history = data["history"]
    check(set(history) == {"training_through", "history_through", "checked_through", "files",
                           "source", "complete"} and history["complete"] is True,
          "inference history not verified")
    provenance(history["source"], at)
    train, through, checked = [date.fromisoformat(history[k]) for k in
                               ("training_through", "history_through", "checked_through")]
    check(train <= through <= checked < day and through < utc(at).date()
          and checked == min(day, utc(at).date()) - date.resolution and
          utc(history["source"]["observed_at_utc"]).date() >= checked, "stale or same-day history")
    check(isinstance(history["files"], dict) and history["files"], "source manifest")
    for value in history["files"].values():
        fingerprint(value)
    aliases, profiles, regionals = {}, {}, set()
    for p in data["profiles"]:
        check(set(p) == {"profile_id", "name", "aliases", "height", "reach", "dob", "stance",
                         "source", "prior_ufc_bouts", "regional_id"}, "profile fields")
        provenance(p["source"], at)
        fid = p["profile_id"]
        check(PROFILE.fullmatch(text(fid)) and fid not in profiles, "duplicate or invalid identity")
        check(type(p["prior_ufc_bouts"]) is int and p["prior_ufc_bouts"] >= 0, "UFC count")
        check(p["regional_id"] is None or type(p["regional_id"]) is int and p["regional_id"] > 0,
              "regional ID")
        if p["regional_id"] is not None:
            check(p["regional_id"] not in regionals, "regional ID shared by different profiles")
            regionals.add(p["regional_id"])
        check(isinstance(p["aliases"], list), "registered aliases required")
        for name in [p["name"], *p["aliases"]]:
            key = text(name).casefold()
            check(key != "bruno silva" and "::" not in key and " vs. " not in key
                  and aliases.setdefault(key, fid) == fid, "ambiguous alias")
        for k in ("height", "reach"):
            check(p[k] is None or type(p[k]) in (float, int) and 0 < p[k] < float("inf"),
                  "verified height/reach in inches or null")
        if p["dob"] is not None:
            check(date.fromisoformat(p["dob"]) < day, "birth date")
        if p["stance"] is not None:
            text(p["stance"])
        profiles[fid] = p
    used, matches = set(), []
    check(1 <= len(data["fights"]) <= 20, "card size")
    for f in data["fights"]:
        check(set(f) == {"a", "b", "rounds", "weight_class", "source"}, "fight fields")
        provenance(f["source"], at)
        check(type(f["rounds"]) is int and f["rounds"] in (3, 5), "unsupported format")
        ids = []
        for side in ("a", "b"):
            row = f[side]
            check(set(row) == {"profile_id", "name"}, "identity fields")
            fid = text(row["profile_id"])
            check(fid in profiles and aliases.get(text(row["name"]).casefold()) == fid
                  and fid not in used, "ambiguous or duplicate fighter")
            ids.append(fid)
            used.add(fid)
        matches.append((ids[0], ids[1], f["rounds"], text(f["weight_class"])))
    check(used == set(profiles), "unexpected profile")
    return profiles, matches


def published_panel(raw_bytes, stage_bytes, inputs, published_at_utc):
    return normalize_panel(raw_bytes,stage_bytes,inputs,published_at_utc,fixture=False)


def normalize_panel(raw_bytes, stage_bytes, inputs, published_at_utc, *, fixture):
    """Normalize the frozen Reference choice without promoting an attached shadow."""
    profiles, matches = lineup(inputs)
    final, raw = json.loads(stage_bytes), json.loads(raw_bytes)
    check(all(inputs[k] == final[k] for k in ("event", "event_date", "first_fight_utc")),
          "card / schedule mismatch")
    scope = "FIXTURE" if fixture else "LIVE"
    check(final["run_kind"] == ("FIXTURE_STAGE_A" if fixture else "OFFICIAL_STAGE_A")
          and final["bet_authorized"] is False and inputs["scope"] == scope
          and (fixture or not inputs["event"].upper().startswith("SYNTHETIC")), "publication scope")
    if "schema" in raw or "schema" in final:
        reg = (ROOT/"research/config/2027_manual_stage_a_v1.json").read_bytes()
        check(raw["schema"] == "WSHLX_MANUAL_NATIVE_2027_V1"
              and final["schema"] == "WSHLX_MANUAL_STAGE_A_2027_V1"
              and raw["mode"] == "legacy" and raw["scope"] == final["scope"] == scope
              and raw["registration_sha256"] == digest(reg)
              and raw["bet_authorized"] is False and raw["model_hashes"] == json.loads(reg)["model_hashes"]
              and final["review"]["input_manifest_sha256"] == digest(inputs), "unregistered publication")
        odds_blind([raw, final])
    check(utc(inputs["as_of_utc"]) <= utc(final["frozen_at_utc"]), "input postdates freeze")
    check(final["history_through"] == raw["history_through"] == inputs["history"]["history_through"]
          and raw["dataset_hashes"] == inputs["history"]["files"], "wrong inference history")
    check(raw["input_manifest_sha256"] == digest(inputs), "source provenance mismatch")
    fights = reference_rows(stage_bytes, raw_bytes, inputs["event_id"])
    for f, (x, y, n, wc) in zip(fights, matches, strict=True):
        check([f["id_a"], f["id_b"], f["scheduled_rounds"], f["native"]["final"]["weight_class"]]
              == [x, y, n, wc], "identity or format mismatch")
        for side, fid in (("a", x), ("b", y)):
            performance = f["native"]["final"]["evidence_density"][side+"_prior_ufc_bouts"]
            total = f["native"]["raw"].get("verified_ufc_counts", {}).get(side, performance)
            check(f[side] == profiles[fid]["name"] and type(performance) is int
                  and 0 <= performance <= total == profiles[fid]["prior_ufc_bouts"],
                  "profile or prior count mismatch")
        check(f["posture"] in ("PASS", "LEAN", "SIDE"), "unknown posture")
    return validate_stage(dict(schema="WSHLX_2027_FROZEN_INPUT_V1", scope=scope,
        event_id=inputs["event_id"], event=final["event"], event_date=final["event_date"],
        frozen_at_utc=final["frozen_at_utc"], published_at_utc=published_at_utc,
        first_fight_utc=final["first_fight_utc"], history_through=raw["history_through"],
        source_sha256=digest(stage_bytes), config_sha256=fingerprint(raw["registration_sha256"]),
        model_sha256=digest(raw["model_hashes"]), forecast_sha256=digest(fights),
        stage_a_frozen=True, odds_used=False, inputs=inputs, fights=fights))


def verified_publication(blob, run, artifact, now):
    """Check the exact remote archive supplied by the operator, never local timestamps."""
    check(type(run["id"]) is int and run["id"] > 0 and type(artifact["id"]) is int and artifact["id"] > 0
          and re.fullmatch(r"[0-9a-f]{40}",text(run["head_sha"])), "invalid publication identity")
    check(run["repository"]["full_name"] == REPO and run["head_branch"] == BRANCH
          and run["status"] == "completed" and run["conclusion"] == "success"
          and run["run_attempt"] == 1 and run["event"] == "push"
          and run["path"] == ".github/workflows/ufc-2027-stage-a-publication.yml", "wrong run")
    check(run["id"] == artifact["workflow_run"]["id"] and
          run["head_sha"] == artifact["workflow_run"]["head_sha"] and
          artifact["expired"] is False and artifact["name"] == f'ufc-2027-stage-a-{run["id"]}-1'
          and artifact["digest"] == "sha256:"+digest(blob)
          and len(blob) == artifact["size_in_bytes"] < 25_000_000, "artifact mismatch")
    with zipfile.ZipFile(BytesIO(blob)) as z:
        names = {"stage_a_model_raw_three_view.json", "stage_a_final_selection.json", "inputs.json"}
        check(len(z.namelist()) == 3 and set(z.namelist()) == names
              and sum(i.file_size for i in z.infolist()) < 50_000_000, "unrecognized bundle")
        inputs = json.loads(z.read("inputs.json"))
        a = published_panel(z.read("stage_a_model_raw_three_view.json"),
                            z.read("stage_a_final_selection.json"), inputs, artifact["created_at"])
    check(utc(run["run_started_at"]) <= utc(a["frozen_at_utc"]) <= utc(artifact["created_at"])
          <= utc(run["updated_at"]) <= now < utc(a["first_fight_utc"]), "publication chronology")
    a["publication"] = {"run_id": run["id"], "commit": run["head_sha"], "artifact_id": artifact["id"],
                        "archive_sha256": digest(blob)}
    return a


def authenticate_panel(a, proof):
    check(isinstance(proof, dict) and set(proof) == {"archive", "run", "artifact"},
          "authenticated GitHub publication required")
    observed = verified_publication(proof["archive"], proof["run"], proof["artifact"],
                                    datetime.now(timezone.utc))
    check(digest(observed) == digest(a), "not the published forecast")
    reg = (ROOT/"research/config/2027_manual_stage_a_v1.json").read_bytes()
    check(a["config_sha256"] == digest(reg) and a["model_sha256"] == digest(json.loads(reg)["model_hashes"]),
          "wrong operational panel")
    with zipfile.ZipFile(BytesIO(proof["archive"])) as z:
        raw = json.loads(z.read("stage_a_model_raw_three_view.json"))
        lock = json.loads(z.read("stage_a_final_selection.json"))
    check(raw.get("schema") == "WSHLX_MANUAL_NATIVE_2027_V1"
          and lock.get("schema") == "WSHLX_MANUAL_STAGE_A_2027_V1", "unregistered live archive")
    return lock["review"]
