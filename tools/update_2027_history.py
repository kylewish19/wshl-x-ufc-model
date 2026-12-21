"""Append verified post-snapshot UFC events to an inference history snapshot (append only).

Inputs: the current verified snapshot (4 UFCstats-format CSVs + manifest), a fresh download of
Greco1899/scrape_ufc_stats pinned to a commit, and archived Wikipedia raw pages for the same
events (tools/fetch_wikipedia_ufc_events.py). Every new bout must agree with its Wikipedia
results table on fighters, winner, method class, round and time. Old rows are copied byte for
byte; new rows are appended in card order (first bout first). No-contests, draws, DQs and
overturned results are quarantined, as for UFC 335. Never used for training; inference only.
"""
import argparse, hashlib, json, re, sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_2027_fight_week import split_top, templates, unlink  # noqa: E402
from join_2027_fight_week import norm, similar  # noqa: E402

FILES = {"events": "ufc_event_details.csv", "results": "ufc_fight_results.csv",
         "stats": "ufc_fight_stats.csv", "fighters": "ufc_fighter_tott.csv"}


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def method_class(m):
    m = str(m).lower()
    if m.startswith(("ko", "tko")) or "doctor" in m:
        return "KO_TKO"
    if m.startswith("sub") or "submission" in m:
        return "SUB"
    if m.startswith("decision") or m.startswith("dec"):
        return "DEC"
    return "OTHER"


def wiki_bouts(text):
    out = []
    for body in templates(text, "MMAevent bout"):
        p = split_top(body)
        if p and p[0] == "":
            p = p[1:]
        p = [x for x in p if "=" not in x.split("[[")[0] or x.startswith("[[")]
        if len(p) < 7:
            continue
        res = p[2].strip().lower()
        out.append(dict(a=unlink(p[1]), b=unlink(p[3]), result=res, method=method_class(unlink(p[4])),
                        round=int(re.sub(r"\D", "", p[5]) or 0), time=re.sub(r"[^0-9:]", "", p[6])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--greco", type=Path, required=True)
    ap.add_argument("--greco-commit", required=True)
    ap.add_argument("--wiki", type=Path, required=True)
    ap.add_argument("--checked-through", required=True, help="last day verified as complete (day before the card's as-of)")
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    assert not a.output.exists(), "no overwrite"
    base = {k: pd.read_csv(a.base/f, low_memory=False, dtype=str, keep_default_na=False) for k, f in FILES.items()}
    new = {k: pd.read_csv(a.greco/f, low_memory=False, dtype=str, keep_default_na=False) for k, f in FILES.items()}
    for k in FILES:
        assert list(base[k]) == list(new[k]), f"layout changed: {k}"
    bman = json.loads((a.base/"manifest.json").read_text())
    for f, h in bman["files"].items():
        assert sha(a.base/f) == h, f"base drift {f}"
    through = pd.Timestamp(bman["history_through"]); checked = pd.Timestamp(a.checked_through)
    assert checked >= through
    ev = new["events"].copy(); ev["d"] = pd.to_datetime(ev.DATE, format="mixed")
    base_names = {norm(x) for x in base["events"].EVENT}
    todo = ev[(ev.d > through) & (ev.d <= checked)].sort_values("d")
    assert not any(norm(x) in base_names for x in todo.EVENT), "event already in base"
    pages = [json.loads(l) for l in open(a.wiki/"pages.jsonl")]
    out = {k: [] for k in FILES}; quarantine = []; audit = []; normalized = [0]
    roster = set(base["fighters"].FIGHTER.str.strip())
    for e in todo.itertuples(index=False):
        day = e.d.strftime("%Y-%m-%d")
        page = [p for p in pages if p["date"] == day]
        assert len(page) == 1, f"need exactly one Wikipedia page for {day}"
        text = (a.wiki/"raw"/f"{page[0]['sha256']}.wikitext").read_text()
        assert sha(a.wiki/"raw"/f"{page[0]['sha256']}.wikitext") == page[0]["sha256"]
        wb = wiki_bouts(text)
        r = new["results"][new["results"].EVENT.str.strip() == e.EVENT.strip()].iloc[::-1]   # card order
        s = new["stats"][new["stats"].EVENT.str.strip() == e.EVENT.strip()]
        assert len(r) and len(wb) == len(r), f"bout count mismatch {e.EVENT}: {len(r)} vs {len(wb)}"
        kept = []
        for _, rs in r.iterrows():
            row = rs.rename(lambda c: c.replace(' ', '_').replace('.', '_'))
            x, y = [n.strip() for n in re.split(r"\s+vs\.\s+", row.BOUT.strip())]
            same = lambda u, v: norm(u) == norm(v) or similar(norm(u), norm(v))
            exact = lambda w: {norm(w["a"]), norm(w["b"])} & {norm(x), norm(y)}
            m = [w for w in wb if exact(w) and ((same(w["a"], x) and same(w["b"], y)) or (same(w["a"], y) and same(w["b"], x)))]
            assert len(m) == 1, f"no unique Wikipedia bout for {row.BOUT}"
            w = m[0]
            outcome = row.OUTCOME.strip()
            winner = x if outcome == "W/L" else y if outcome == "L/W" else None
            mc = method_class(row.METHOD)
            ok_side = winner is not None and w["result"].startswith("def") and same(w["a"], winner)
            agree = dict(winner=ok_side or winner is None and not w["result"].startswith("def"),
                         method=mc == w["method"] or mc == "OTHER", round=int(row.ROUND) == w["round"],
                         time=row.TIME.strip() == w["time"])
            audit.append(dict(event=e.EVENT, bout=row.BOUT, **agree))
            assert all(agree.values()), f"source disagreement {row.BOUT}: {agree} wiki={w}"
            if winner is None or mc == "OTHER" or "overturned" in row.METHOD.lower() or "dq" in row.METHOD.lower():
                quarantine.append(dict(event=e.EVENT, bout=row.BOUT, outcome=outcome, method=row.METHOD))
                continue
            kept.append(row.BOUT)
            out["results"].append(pd.DataFrame([rs])[list(base["results"])])
            sr = s[s.BOUT == row.BOUT]
            assert len(sr) % 2 == 0 and len(sr) > 0, f"stats rows {row.BOUT}"
            sr = sr.copy()
            for c in ("KD", "SUB.ATT", "REV."):
                fix = sr[c].str.fullmatch(r"\d+")
                normalized[0] += int(fix.sum())
                sr.loc[fix, c] = sr.loc[fix, c] + ".0"   # match the snapshot's existing count format
            out["stats"].append(sr)
            for n in (x, y):
                if n not in roster:
                    t = new["fighters"][new["fighters"].FIGHTER.str.strip() == n]
                    assert len(t) == 1, f"new fighter profile missing or ambiguous: {n}"
                    out["fighters"].append(t); roster.add(n)
        out["events"].append(new["events"][new["events"].EVENT.str.strip() == e.EVENT.strip()])
    a.output.mkdir(parents=True)
    for k, f in FILES.items():
        df = pd.concat([base[k]] + out[k], ignore_index=True) if out[k] else base[k]
        df.to_csv(a.output/f, index=False)
        # byte-for-byte prefix: old rows unchanged
        old = (a.base/f).read_bytes().splitlines(); newb = (a.output/f).read_bytes().splitlines()
        assert newb[:len(old)] == old, f"old rows changed in {f}"
    added = todo.d.max().strftime("%Y-%m-%d") if len(todo) else bman["history_through"]
    man = dict(schema="WSHLX_2027_INFERENCE_HISTORY_V1", base_history_through=bman["history_through"],
               base_manifest_sha256=sha(a.base/"manifest.json"), history_through=added,
               checked_through=a.checked_through, greco_commit=a.greco_commit,
               greco_files={f: sha(a.greco/f) for f in FILES.values()},
               wikipedia_pages={p["date"]: dict(title=p["resolved"], revid=p["revid"], sha256=p["sha256"])
                                for p in pages if through.strftime("%Y-%m-%d") < p["date"] <= a.checked_through},
               appended_events=list(todo.EVENT.str.strip()), appended_rows={k: int(sum(len(x) for x in v)) for k, v in out.items()},
               quarantined=quarantine, cross_check=audit, count_cells_normalized_to_float_text=normalized[0], files={f: sha(a.output/f) for f in FILES.values()},
               training_changes=False, inference_only=True)
    (a.output/"manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    print("HISTORY_UPDATE", json.dumps({k: man[k] for k in ("base_history_through", "history_through", "checked_through", "appended_events", "appended_rows")}),
          "quarantined", len(quarantine), "cross-checked", len(audit))


if __name__ == "__main__":
    main()
