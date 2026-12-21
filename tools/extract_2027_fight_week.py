"""Extract pre-fight fight-week facts from archived Wikipedia UFC event pages (raw wikitext).

Per fighter-bout: replacement (stepped in), opponent changed, notice days (event date minus the
earliest citation date on the sentence that reports the change), short-notice wording, missed
weight with pounds over, catchweight. Names are matched only against that event's own results
table. Rule-based and auditable: every flag keeps the source sentence. No outcomes are read from
the prose; bout results are taken from the results template only to identify the bouts.
"""
import argparse, hashlib, json, re, unicodedata
from datetime import date
from pathlib import Path
import pandas as pd

WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
         "eleven": 11, "twelve": 12, "half": .5, "a half": .5}


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().casefold()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s)).strip()


def unlink(s):
    s = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", s)
    s = re.sub(r"\{\{(?:sortname|nowrap)\|([^}|]*)\|([^}|]*)[^}]*\}\}", r"\1 \2", s)
    s = re.sub(r"\{\{[^{}]*\}\}", "", s)
    s = re.sub(r"'{2,}", "", s)
    return re.sub(r"\s*\((?:c|ic|uc)\)", "", s).strip()


def split_top(body):
    """Split template parameters on | that are not inside [[...]] or {{...}}."""
    parts, cur, depth_l, depth_t, i = [], [], 0, 0, 0
    while i < len(body):
        two = body[i:i+2]
        if two == "[[": depth_l += 1; cur.append(two); i += 2; continue
        if two == "]]": depth_l = max(0, depth_l-1); cur.append(two); i += 2; continue
        if two == "{{": depth_t += 1; cur.append(two); i += 2; continue
        if two == "}}": depth_t = max(0, depth_t-1); cur.append(two); i += 2; continue
        if body[i] == "|" and depth_l == 0 and depth_t == 0:
            parts.append("".join(cur)); cur = []; i += 1; continue
        cur.append(body[i]); i += 1
    parts.append("".join(cur))
    return [x.strip() for x in parts]


def templates(text, name):
    """Bodies of every {{name ...}} template with balanced braces."""
    out, start = [], 0
    pat = re.compile(r"\{\{\s*" + re.escape(name) + r"\s*(?=[|\n}])", re.I)
    while True:
        m = pat.search(text, start)
        if not m:
            return out
        i, depth = m.start(), 0
        while i < len(text):
            if text.startswith("{{", i): depth += 1; i += 2; continue
            if text.startswith("}}", i):
                depth -= 1; i += 2
                if depth == 0: break
                continue
            i += 1
        out.append(text[m.end():i-2]); start = i


def bouts(text):
    out = []
    for body in templates(text, "MMAevent bout"):
        parts = [p for p in split_top(body)]
        if parts and parts[0] == "":
            parts = parts[1:]
        parts = [p for p in parts if "=" not in p.split("[[")[0] or p.startswith("[[")]
        if len(parts) < 4:
            continue
        out.append(dict(weight_class=unlink(parts[0]), a=unlink(parts[1]), result=parts[2].strip(), b=unlink(parts[3])))
    return out


def refs_to_markers(text):
    """Replace refs with [[REFDATE:YYYY-MM-DD]] markers; named reuse resolved to the first definition."""
    named = {}
    def date_of(body):
        m = re.search(r"\|\s*date\s*=\s*([^|}]+)", body)
        if not m:
            return None
        d = pd.to_datetime(m.group(1).strip(), errors="coerce")
        return None if pd.isna(d) else d.date().isoformat()
    for m in re.finditer(r'<ref\s+name\s*=\s*"?([^">/]+)"?\s*>(.*?)</ref>', text, re.S):
        named.setdefault(m.group(1).strip(), date_of(m.group(2)))
    def sub_full(m):
        d = date_of(m.group(2))
        return f" ⟦{d}⟧ " if d else " "
    text = re.sub(r"<ref(\s[^>]*)?>(.*?)</ref>", sub_full, text, flags=re.S)
    def sub_named(m):
        d = named.get(m.group(1).strip())
        return f" ⟦{d}⟧ " if d else " "
    return re.sub(r'<ref\s+name\s*=\s*"?([^">/]+)"?\s*/>', sub_named, text)


def sentences(text):
    t = text.replace("vs.", "vs").replace("U.S.", "US").replace("Jr.", "Jr").replace("St.", "St").replace("Sr.", "Sr")
    out = []
    for para in t.split("\n"):
        para = para.strip()
        if not para or para.startswith(("{", "|", "!", "=", "[[File", "[[Image")):
            continue
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z\[\u27e6])", para):
            out.append(s)
    # attach ref markers that begin a sentence to the previous one
    merged = []
    for s in out:
        if merged and s.startswith("⟦"):
            mk = re.match(r"((?:⟦[^⟧]*⟧\s*)+)(.*)", s)
            merged[-1] += " " + mk.group(1); s = mk.group(2)
            if not s.strip():
                continue
        merged.append(s)
    return merged


def find_names(sent, names):
    """Positions of card names in the normalized sentence (full name or unique surname)."""
    ns = " " + norm(sent) + " "
    hits = {}
    last = {}
    for n in names:
        parts = norm(n).split()
        if parts:
            last.setdefault(parts[-1], []).append(n)
    for n in names:
        k = " " + norm(n) + " "
        i = ns.find(k)
        if i >= 0:
            hits[n] = i
    for sur, ns_ in last.items():
        if len(ns_) == 1 and ns_[0] not in hits and len(sur) > 3:
            i = ns.find(" " + sur + " ")
            if i >= 0:
                hits[ns_[0]] = i
    return hits, ns


def lbs(text):
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:pounds?|lbs?\.?)\s+over", text)
    if m:
        return float(m.group(1))
    m = re.search(r"(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|half)(?:\s+and\s+(?:a\s+)?(half|quarter))?\s+(?:a\s+)?pounds?\s+over", text)
    if m:
        return WORDS[m.group(1)] + (.5 if m.group(2) == "half" else .25 if m.group(2) == "quarter" else 0)
    return None


def extract(page_text, event_date):
    card = bouts(page_text)
    names = sorted({x for b in card for x in (b["a"], b["b"]) if x})
    bg = page_text.split("==Results==")[0]
    bg = re.sub(r"\{\{Infobox.*?\n\}\}", "", bg, flags=re.S)
    sents = sentences(refs_to_markers(bg))
    facts = {n: dict(replacement_in=False, opponent_changed=False, short_notice_phrase=False, notice_days=None,
                     missed_weight=False, lbs_over=None, notice_source=None, evidence=[]) for n in names}
    ed = date.fromisoformat(event_date)
    for idx, s in enumerate(sents):
        plain = unlink(re.sub(r"⟦[^⟧]*⟧", "", s))
        ref_dates = [date.fromisoformat(d) for d in re.findall(r"⟦(\d{4}-\d{2}-\d{2})⟧", s)]
        ref_dates = [d for d in ref_dates if d <= ed]
        hits, ns = find_names(plain, names)
        low = plain.lower()
        repl = re.search(r"replaced by|(?:stepped|step|stepping) in (?=(?:as|to face|for|against|on short|on two|on one|on three|on a week|with))|took the bout|take the bout|taking the bout|as a replacement|as his replacement|as her replacement|in place of", low)
        other_event = re.search(r"slated to step in|had been (?:slated|scheduled) to|before being moved|as a replacement at ufc", low)
        if repl and hits and "referee" not in low and not other_event:
            k = repl.start()
            cut = ns.find(" " + norm(plain[k:k+40]).split()[0] + " ") if norm(plain[k:k+40]) else -1
            after = [n for n, i in hits.items() if i > cut] if repl.group(0) in ("replaced by", "in place of") and cut >= 0 else []
            before = [n for n, i in hits.items() if i < cut] if cut >= 0 else []
            after = sorted(after, key=lambda n: hits[n])
            if repl.group(0) in ("replaced by",):
                newcomers = after if "respectively" in low else after[:1]
            elif repl.group(0) == "in place of":
                newcomers = before[-1:] if before else []
            else:
                newcomers = sorted(before, key=lambda n: hits[n])[-1:] if before else sorted(hits, key=hits.get)[:1]
            for n in newcomers:
                f = facts[n]; f["replacement_in"] = True
                explicit = re.search(r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)[ -](day|days|week|weeks)['\u2019]?s?\s+notice", low)
                if explicit:
                    q = explicit.group(1); q = int(q) if q.isdigit() else WORDS[q]
                    f["notice_days"] = int(q*(7 if explicit.group(2).startswith("week") else 1)); f["notice_source"] = "explicit"
                elif ref_dates and f.get("notice_source") != "explicit":
                    nd = (ed - min(ref_dates)).days
                    f["notice_days"] = nd if f["notice_days"] is None else min(f["notice_days"], nd); f["notice_source"] = "citation_date"
                f["evidence"].append(("replacement", plain[:300]))
                if "short notice" in low or "short-notice" in low:
                    f["short_notice_phrase"] = True
        wkey = re.search(r"weighed in|missed weight|missing weight|came in (?:at|over)|missed the [a-z\- ]*(?:limit|mark)|failed to make weight|over the [a-z\- ]*(?:limit|mark)", low)
        if wkey and re.search(r"\bover\b|missed|failed", low) and hits:
            k = wkey.start()
            cutn = len(norm(plain[:k]))
            before = [n for n, i in hits.items() if i <= cutn + 1]
            multi = re.search(r"missed weight|missing weight|both|\band\b[^,.]*missed", low[:k + 20]) and "weighed in at" not in low[:k + 15]
            targets = before if multi else ([max(before, key=lambda n: hits[n])] if before else [])
            for n in targets:
                f = facts[n]; f["missed_weight"] = True
                v = lbs(low) if len(targets) == 1 else None
                if v is not None:
                    f["lbs_over"] = v if f["lbs_over"] is None else max(f["lbs_over"], v)
                f["evidence"].append(("weight", plain[:300]))
    rows = []
    for b in card:
        cw = re.search(r"catch\s*weight", b["weight_class"], re.I)
        cwl = re.search(r"(\d{3}(?:\.\d)?)\s*(?:lb|pounds)", b["weight_class"])
        for me, op in ((b["a"], b["b"]), (b["b"], b["a"])):
            fm, fo = facts[me], facts[op]
            rows.append(dict(fighter=me, opponent=op, weight_class=b["weight_class"], catchweight=bool(cw),
                             catchweight_lbs=float(cwl.group(1)) if cw and cwl else None,
                             replacement_in=fm["replacement_in"], notice_days=fm["notice_days"], notice_source=fm["notice_source"], short_notice_phrase=fm["short_notice_phrase"],
                             opponent_replacement=fo["replacement_in"], opponent_notice_days=fo["notice_days"],
                             missed_weight=fm["missed_weight"], lbs_over=fm["lbs_over"],
                             opponent_missed_weight=fo["missed_weight"], opponent_lbs_over=fo["lbs_over"],
                             evidence=json.dumps(fm["evidence"])))
    return rows, len(sents)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wiki", type=Path); ap.add_argument("out", type=Path)
    a = ap.parse_args()
    pages = [json.loads(l) for l in open(a.wiki/"pages.jsonl")]
    all_rows, seen = [], set()
    for p in pages:
        key = (p["sha256"], p["date"])
        text = (a.wiki/"raw"/f"{p['sha256']}.wikitext").read_text()
        assert hashlib.sha256(text.encode()).hexdigest() == p["sha256"]
        if p["sha256"] in seen:
            continue  # shared page listed for several events: extract once
        seen.add(p["sha256"])
        rows, ns = extract(text, p["date"])
        for r in rows:
            r.update(event_no=p["no"], wiki_title=p["resolved"], date=p["date"], revid=p["revid"], page_sha256=p["sha256"])
        all_rows += rows
    df = pd.DataFrame(all_rows)
    df.to_csv(a.out, index=False)
    print("rows", len(df), "bouts", len(df)//2, "pages", len(seen))
    for c in ("replacement_in", "short_notice_phrase", "missed_weight", "catchweight"):
        print(c, int(df[c].sum()))
    print("notice_days known", int(df.notice_days.notna().sum()), "lbs_over known", int(df.lbs_over.notna().sum()))


if __name__ == "__main__":
    main()
