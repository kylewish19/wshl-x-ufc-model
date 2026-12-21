"""Download raw wikitext of every past UFC event page listed on 'List of UFC events' (archive for audits).

Writes raw/<sha>.wikitext plus pages.jsonl (title, resolved title, revid, timestamp, sha256, event no, date).
Polite: 20 titles per API request (POST), 1 s between requests. Read-only archive; no parsing decisions here.
"""
import hashlib, json, re, sys, time, subprocess, urllib.parse
from pathlib import Path

OUT = Path(sys.argv[1]); RAW = OUT/"raw"; RAW.mkdir(parents=True, exist_ok=True)
LIST = OUT/"list_of_ufc_events.wikitext"
if not LIST.exists():
    r = subprocess.run(["curl", "-s", "-f", "-m", "120", "https://en.wikipedia.org/w/index.php?title=List_of_UFC_events&action=raw"],
                       capture_output=True, check=True)
    LIST.write_bytes(r.stdout)
lst = LIST.read_text()
past = lst.split("==Past events==", 1)[1].split("==Number of events by year==", 1)[0]
MON = {m: i for i, m in enumerate("Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(), 1)}
events = []
for block in past.split("\n|-")[1:]:
    cells = [c.strip() for c in block.strip().split("\n|") if c.strip()]
    cells = [c.lstrip("|").strip() for c in cells]
    num = next((c for c in cells if re.fullmatch(r"\d+", c)), None)
    link = next((re.search(r"\[\[([^\]|]+)(?:\|([^\]]+))?\]\]", c) for c in cells if c.startswith("[[")), None)
    dts = next((re.search(r"\{\{dts\|(\d{4})\|(\w{3})\w*\|(\d{1,2})", c) for c in cells if "{{dts" in c), None)
    if not (num and link and dts):
        continue
    events.append(dict(no=int(num), title=link.group(1).strip(), label=(link.group(2) or link.group(1)).strip(),
                       date=f"{dts.group(1)}-{MON[dts.group(2)[:3]]:02d}-{int(dts.group(3)):02d}"))
print("events parsed", len(events), "numbers", min(e["no"] for e in events), max(e["no"] for e in events), flush=True)


def get(titles):
    q = dict(action="query", prop="revisions", rvprop="content|ids|timestamp", rvslots="main",
             titles="|".join(titles), format="json", formatversion="2", redirects="1")
    for attempt in range(3):
        r = subprocess.run(["curl", "-s", "-m", "120", "-X", "POST", "--data", urllib.parse.urlencode(q),
                            "https://en.wikipedia.org/w/api.php"], capture_output=True)
        if r.returncode == 0 and r.stdout.strip().startswith(b"{"):
            return json.loads(r.stdout)
        time.sleep(5)
    raise RuntimeError(f"API failed for {titles[:2]}: rc={r.returncode} body={r.stdout[:200]!r}")


titles = sorted({e["title"] for e in events})
pages = {}
for i in range(0, len(titles), 20):
    batch = titles[i:i+20]
    data, cont = get(batch), None
    norm = {n["from"]: n["to"] for n in data["query"].get("normalized", [])}
    redir = {n["from"]: n["to"] for n in data["query"].get("redirects", [])}
    got = {p["title"]: p for p in data["query"]["pages"]}
    for t in batch:
        r = redir.get(norm.get(t, t), norm.get(t, t))
        p = got.get(r)
        if p is None or p.get("missing") or "revisions" not in p:
            pages[t] = dict(title=t, resolved=r, missing=True); continue
        rev = p["revisions"][0]; text = rev["slots"]["main"]["content"]
        h = hashlib.sha256(text.encode()).hexdigest()
        (RAW/f"{h}.wikitext").write_text(text)
        pages[t] = dict(title=t, resolved=r, revid=rev["revid"], timestamp=rev["timestamp"], sha256=h, bytes=len(text))
    print("batch", i//20 + 1, "of", (len(titles)+19)//20, flush=True)
    time.sleep(1)
with open(OUT/"pages.jsonl", "w") as fh:
    for e in sorted(events, key=lambda e: e["no"]):
        fh.write(json.dumps(dict(e, **{k: v for k, v in pages[e["title"]].items() if k != "title"})) + "\n")
miss = [e for e in events if pages[e["title"]].get("missing")]
shared = len(events) - len({pages[e["title"]].get("resolved") for e in events})
print("pages", len(pages), "missing", len(miss), "events sharing a page", shared, [m["title"] for m in miss][:10])
