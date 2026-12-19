"""Full-size synthetic card and fresh history. Never use these rows in the live ledger."""
import argparse
from collections import Counter
from copy import deepcopy
from pathlib import Path
import json
import shutil
from tempfile import TemporaryDirectory

from run_2027_comprehensive_stage_a_shadow import load_context
from prepare_2027_sources import shadow, regional_pair
from wshlx_ufc.historical_data import SOURCE_FILENAMES, bout
from wshlx_ufc.season_inputs import lineup
from wshlx_ufc.season_markets import digest

SOURCE = dict(reference="SYNTHETIC ONLY", sha256=digest("test"),
              observed_at_utc="2027-01-01T10:00:00Z", verified=True)


def rehearsal(dataset, legacy, directory, ctx):
    f = json.loads((legacy/"stage_a_final_selection.json").read_bytes())["fights"]
    for file in SOURCE_FILENAMES.values():
        shutil.copyfile(dataset/file, directory/file)
    # Only these two artificial histories are added to a temporary copy.
    for tab, lines in {
        "events": ["FIXTURE HISTORY,,2026-12-20,TEST"],
        "fighters": [f"Fixture Prior {side},,,,,,https://ufcstats.com/fighter-details/ef0000000000000{i}"
                     for i, side in enumerate(("One","Two"))],
        "results": ["FIXTURE HISTORY,Fixture Prior One vs. Fixture Prior Two,W/L,Lightweight Bout,"
                    "Submission,1,2:31,3 Rnd (5-5-5),,,"],
    }.items():
        file = directory/SOURCE_FILENAMES[tab]
        extra = "" if file.read_bytes().endswith(b"\n") else "\n"
        with file.open("a") as handle:
            handle.write(extra+"\n".join(lines)+"\n")
    files = {k:digest((directory/k).read_bytes()) for k in SOURCE_FILENAMES.values()}
    h = dict(training_through="2026-12-12", history_through="2026-12-20", checked_through="2026-12-31",
             source=SOURCE, complete=True, files=files)
    counts = Counter(n for b in ctx["t"]["results"].BOUT for n in (bout(b) or ()))
    data = dict(scope="FIXTURE", event_id="TEST_ONLY", event="Synthetic input verification",
                event_date="2027-01-01", first_fight_utc="2027-01-01T18:00:00Z",
                as_of_utc="2027-01-01T11:00:00Z", history=h, schedule_source=SOURCE,
                profiles=[], fights=[])
    regional = {}

    def add(pair, n, wc):
        frow = dict(source=SOURCE, rounds=n, weight_class=wc)
        for side, (fid, name, alias, count, rid) in zip("ab", pair, strict=True):
            data["profiles"].append(dict(profile_id=fid, name=name, aliases=[alias], prior_ufc_bouts=count,
                 height=70 if rid == 900001 else None, reach=None, dob=None, stance=None,
                 source=SOURCE, regional_id=rid))
            frow[side] = dict(profile_id=fid, name=alias)
        data["fights"].append(frow)

    for r in f:
        if "Catchweight" in r["weight_class"]:
            continue
        add([(p["ufcstats_profile_id"], p["source_name"], p["display_name"], counts[p["source_name"]],
              p["regional_id"]) for p in r["identities"]], r["scheduled_rounds"], r["weight_class"])
    add([("ef00000000000000","Fixture Prior One","Prior A",1,None),
         ("ef00000000000001","Fixture Prior Two","Prior B",1,None)], 3, "Lightweight Bout")
    newcomers = [("fe00000000000001","Fixture Debut One","Debut A",0,900001),
                 ("fe00000000000002","Fixture Debut Two","Debut B",0,900002)]
    add(newcomers, 3, "Lightweight Bout")
    for fid, _, _, _, rid in newcomers:
        rows = [dict(date="2026-11-04", sequence=0, promotion="Fixture regional", result="W",
                     method="Submission")]
        regional[fid] = dict(profile_id=fid, regional_id=rid, identity_verified=True, complete=True,
                            source=SOURCE, rows=rows, rows_sha256=digest(rows))
    return data, regional


def smoke(dataset, matrix, refit, legacy, dest):
    training = {k:digest((dataset/k).read_bytes()) for k in SOURCE_FILENAMES.values()}
    ctx = load_context(dataset, matrix, refit)
    files = {k:digest((refit/k).read_bytes()) for k in ctx["ref"]["files"]}
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        data, regional = rehearsal(dataset, legacy, directory, ctx)
        profiles, matches = lineup(data)
        assert len(matches) == 13 and {n for _,_,n,_ in matches} == {3,5}
        pair = matches[-1][:2]
        assert regional_pair(regional,profiles,pair,data) is not None
        for mutation in ("wrong_id","count","history","future"):
            bad = deepcopy(regional)
            item = bad[pair[0]]
            if mutation == "wrong_id":
                item["regional_id"] += 1
            elif mutation == "count":
                item["rows"][0]["promotion"] = "UFC"
                item["rows_sha256"] = digest(item["rows"])
            elif mutation == "future":
                item["rows"][0]["date"] = data["event_date"]
                item["rows_sha256"] = digest(item["rows"])
            else:
                item["rows_sha256"] = "0"*64
            assert regional_pair(bad,profiles,pair,data) is None
        out = shadow(ctx, directory, data, regional)
        assert len(out["shadow"]["fights"]) == 13
        assert all(len(f["components"]) == 10 for f in out["shadow"]["fights"])
        assert out["original_training_through"] == "2026-12-12"
        assert out["inference_through"] == "2026-12-20"
        assert out["profiles"][pair[0]]["filled"] == ["height"]
        assert "reach" in out["profiles"][pair[0]]["missing"]
        assert sum(v["origin"]=="new" for v in out["profiles"].values()) == 2
        assert sum(p["status"]=="PAIRED_SHADOW" for p in out["regional"]) == 1
        assert {"compact_control","compact_regional"} <= set(out["regional"][-1])
        assert all(p["status"].startswith("UNAVAILABLE") for p in out["regional"][:-1])
        assert ctx["ref"]["history_through"] == "2026-12-12"
    assert files == {k:digest((refit/k).read_bytes()) for k in files}
    assert training == {k:digest((dataset/k).read_bytes()) for k in training}
    dest.mkdir(parents=True, exist_ok=False)
    artifact = dest/"synthetic-shadow.json"
    artifact.write_text(json.dumps(out, indent=2, allow_nan=False)+"\n")
    report = dict(schema="WSHLX_SEASON_INPUT_REHEARSAL_V1", fixture=True, synthetic_fights=13,
        shadow_components=130, paired_regional=1, unavailable_regional=12, rejected_regional=4,
        new_profiles=2, missing_reach_preserved=True, history_extension_fights=1,
        training_through=out["original_training_through"], inference_through=out["inference_through"],
        model_files=files, original_files_unchanged=True, output_sha256=digest(artifact.read_bytes()),
        real_card_predictions=0, live_certified=False, production_changes=False, prospective_credit=0)
    (dest/"manifest.json").write_text(json.dumps(report,indent=2)+"\n")
    print("SEASON_INPUTS", json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("dataset","matrix","refit","legacy","output"):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    smoke(args.dataset,args.matrix,args.refit,args.legacy,args.output)
