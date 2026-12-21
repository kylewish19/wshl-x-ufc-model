"""Join extracted fight-week rows to our fight perspectives (labels.csv keys), tiered and audited.

Tier 1: same date, both names exact (normalized). Tier 2: date +-1 day, both names exact.
Tier 3: same date (+-1), one name exact and the other similar (difflib >= 0.5 or a shared token
of 4+ letters); a fighter fights once per date, so the exact name fixes the bout.
Unmatched perspectives are left missing (unknown), never treated as 'no event'.
"""
import argparse, difflib, re, unicodedata
import pandas as pd


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().casefold()
    s = re.sub(r"\[.*?\]", " ", s)
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s)).strip()


def similar(a, b):
    if difflib.SequenceMatcher(None, a.replace(" ", ""), b.replace(" ", "")).ratio() >= .5:
        return True
    return bool({t for t in a.split() if len(t) >= 4} & {t for t in b.split() if len(t) >= 4})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fight_week"); ap.add_argument("labels"); ap.add_argument("out")
    a = ap.parse_args()
    w = pd.read_csv(a.fight_week); l = pd.read_csv(a.labels)
    w["nf"], w["no"] = w.fighter.map(norm), w.opponent.map(norm)
    w["d"] = pd.to_datetime(w.date)
    by = {}
    for i, r in w.iterrows():
        by.setdefault((r.d, r.nf), []).append(i)
    tiers, match = [], []
    for r in l.itertuples(index=False):
        d = pd.Timestamp(r.date); nf, no = norm(r.fighter), norm(r.opponent)
        hit, tier = None, None
        for k, shifts in ((1, [0]), (2, [1, -1])):
            for s in shifts:
                c = [i for i in by.get((d + pd.Timedelta(days=s), nf), []) if w.at[i, "no"] == no]
                if len(c) == 1:
                    hit, tier = c[0], k; break
            if hit is not None:
                break
        if hit is None:
            for s in (0, 1, -1):
                dd = d + pd.Timedelta(days=s)
                c = [i for i in by.get((dd, nf), []) if similar(w.at[i, "no"], no)]
                if not c:
                    c = [i for i in w.index[(w.d == dd) & (w.no == no)] if similar(w.at[i, "nf"], nf)]
                if len(c) == 1:
                    hit, tier = c[0], 3; break
        match.append(hit); tiers.append(tier)
    l["wiki_row"] = match; l["match_tier"] = tiers
    cols = ["catchweight", "catchweight_lbs", "replacement_in", "notice_days", "notice_source", "short_notice_phrase",
            "opponent_replacement", "opponent_notice_days", "missed_weight", "lbs_over", "opponent_missed_weight",
            "opponent_lbs_over", "wiki_title", "revid", "page_sha256", "evidence"]
    ok = l.wiki_row.notna()
    for c in cols:
        l[c] = None
        l.loc[ok, c] = w.loc[l.loc[ok, "wiki_row"].astype(int), c].to_numpy()
    # both perspectives of a fight must match the same wiki bout
    pair = l[ok].groupby("fight_id").size()
    bad = pair[pair != 2].index
    l.loc[l.fight_id.isin(bad), ["match_tier"] + cols] = None
    l.drop(columns=["wiki_row"]).to_csv(a.out, index=False)
    l["y"] = l.date.str[:4].astype(int)
    print("tiers", l.match_tier.value_counts(dropna=False).to_dict(), "one-sided matches dropped", int(len(bad)))
    print("coverage by year", l.groupby("y").match_tier.apply(lambda s: round(s.notna().mean(), 3)).loc[2005:].to_dict())


if __name__ == "__main__":
    main()
