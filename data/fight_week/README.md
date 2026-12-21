# Fight-week facts from Wikipedia UFC event pages

- `pages.jsonl`: every past event on "List of UFC events" (downloaded 2026-12-20), its Wikipedia page, revision id and SHA-256 of the raw wikitext used. Any page can be re-downloaded at that exact revision.
- `fight_week_extracted.csv`: per fighter-bout facts from `tools/extract_2027_fight_week.py`, with the source sentence as evidence.
- `fight_week_joined.csv`: the same facts joined to our 17,196 fight perspectives by `tools/join_2027_fight_week.py`; unmatched rows are unknown.

Evidence sentences are short excerpts of Wikipedia text, licensed CC BY-SA 4.0 by Wikipedia contributors (https://en.wikipedia.org). Facts only; no outcomes are read from the prose.
