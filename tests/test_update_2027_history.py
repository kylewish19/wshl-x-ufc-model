"""Append-only history updater: synthetic sources, cross-check refusal, quarantine, byte-for-byte prefix."""
import hashlib, json, subprocess, sys
from pathlib import Path
import pandas as pd
import pytest

TOOL = Path(__file__).resolve().parents[1]/"tools/update_2027_history.py"
HEAD = {"events": "EVENT,URL,DATE,LOCATION",
        "results": "EVENT,BOUT,OUTCOME,WEIGHTCLASS,METHOD,ROUND,TIME,TIME FORMAT,REFEREE,DETAILS,URL",
        "stats": "EVENT,BOUT,ROUND,FIGHTER,KD,SIG.STR.,SIG.STR. %,TOTAL STR.,TD,TD %,SUB.ATT,REV.,CTRL,HEAD,BODY,LEG,DISTANCE,CLINCH,GROUND",
        "fighters": "FIGHTER,HEIGHT,WEIGHT,REACH,STANCE,DOB,URL"}
FILES = {"events": "ufc_event_details.csv", "results": "ufc_fight_results.csv",
         "stats": "ufc_fight_stats.csv", "fighters": "ufc_fighter_tott.csv"}
STAT = "0 of 0,---,0 of 0,0 of 0,---,{s},{r},0:00,0 of 0,0 of 0,0 of 0,0 of 0,0 of 0,0 of 0"


def stats(ev, bout, a, b, kd="0.0"):
    return [f"{ev},{bout},Round 1,{n},{kd},{STAT.format(s=kd, r=kd)}" for n in (a, b)]


def write(d, rows, manifest=None):
    d.mkdir()
    for k, f in FILES.items():
        (d/f).write_text("\n".join([HEAD[k], *rows[k]]) + "\n")
    if manifest is not None:
        manifest["files"] = {f: hashlib.sha256((d/f).read_bytes()).hexdigest() for f in FILES.values()}
        (d/"manifest.json").write_text(json.dumps(manifest))


def wiki(d, date, bouts):
    (d/"raw").mkdir(parents=True)
    body = "==Results==\n" + "".join(
        f"{{{{MMAevent bout\n|Lightweight\n|[[{a}]]\n|{res}\n|[[{b}]]\n|{m}\n|{r}\n|{t}\n|\n}}}}\n" for a, res, b, m, r, t in bouts)
    h = hashlib.sha256(body.encode()).hexdigest()
    (d/"raw"/f"{h}.wikitext").write_text(body)
    (d/"pages.jsonl").write_text(json.dumps(dict(no=2, title="UFC X", resolved="UFC X", label="UFC X", date=date, revid=1, sha256=h)) + "\n")


def sources(tmp, wiki_time="1:30"):
    old = "UFC A,u1,2026-12-12,Las Vegas"
    base = dict(events=[old], results=["UFC A,Al One vs. Bo Two,W/L,Lightweight Bout,KO/TKO,1,1:00,3 Rnd (5-5-5),R,D,u"],
                stats=stats("UFC A", "Al One vs. Bo Two", "Al One", "Bo Two"),
                fighters=["Al One,--,155 lbs.,--,,--,f1", "Bo Two,--,155 lbs.,--,,--,f2", "Cy Three,--,155 lbs.,--,,--,f3", "Di Four,--,155 lbs.,--,,--,f4"])
    write(tmp/"base", base, dict(history_through="2026-12-12"))
    new = dict(events=['UFC B,u2,"January 16, 2027",Dallas', old],
               results=["UFC B,Cy Three vs. Ed Five,NC/NC,Lightweight Bout,Could Not Continue,1,0:30,3 Rnd (5-5-5),R,D,u",
                        "UFC B,Al One vs. Cy Three,L/W,Lightweight Bout,Submission,2,1:30,3 Rnd (5-5-5),R,D,u", *base["results"]],
               stats=stats("UFC B", "Cy Three vs. Ed Five", "Cy Three", "Ed Five") + stats("UFC B", "Al One vs. Cy Three", "Al One", "Cy Three", kd="1") + base["stats"],
               fighters=base["fighters"] + ["Ed Five,--,155 lbs.,--,,--,f5"])
    write(tmp/"greco", new)
    wiki(tmp/"wiki", "2027-01-16", [("Cy Three", "def.", "Al One", "Submission (rear-naked choke)", 2, wiki_time),
                                    ("Cy Three", "NC", "Ed Five", "NC (accidental eye poke)", 1, "0:30")])


def run(tmp, out="out"):
    return subprocess.run([sys.executable, str(TOOL), "--base", str(tmp/"base"), "--greco", str(tmp/"greco"), "--greco-commit", "0"*40,
                           "--wiki", str(tmp/"wiki"), "--checked-through", "2027-01-16", "--output", str(tmp/out)],
                          capture_output=True, text=True)


def test_appends_verified_event_and_quarantines_no_contest(tmp_path):
    sources(tmp_path)
    r = run(tmp_path)
    assert r.returncode == 0, r.stderr
    m = json.loads((tmp_path/"out/manifest.json").read_text())
    assert m["appended_events"] == ["UFC B"] and m["history_through"] == "2027-01-16"
    assert m["appended_rows"] == {"events": 1, "results": 1, "stats": 2, "fighters": 0}
    assert [q["bout"] for q in m["quarantined"]] == ["Cy Three vs. Ed Five"]
    for f in FILES.values():   # old rows byte-for-byte
        old = (tmp_path/"base"/f).read_bytes().splitlines()
        assert (tmp_path/"out"/f).read_bytes().splitlines()[:len(old)] == old
    s = pd.read_csv(tmp_path/"out/ufc_fight_stats.csv", dtype=str)
    assert s.KD.iloc[-2:].tolist() == ["1.0", "1.0"]          # count format normalized
    assert "Ed Five" not in pd.read_csv(tmp_path/"out/ufc_fighter_tott.csv").FIGHTER.tolist()  # only kept bouts add fighters


def test_refuses_when_sources_disagree(tmp_path):
    sources(tmp_path, wiki_time="2:45")
    r = run(tmp_path)
    assert r.returncode != 0 and "source disagreement" in r.stderr
    assert not (tmp_path/"out/manifest.json").exists()
