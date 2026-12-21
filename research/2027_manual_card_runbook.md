# WSHL_X UFC 2027 manual event procedure

Use the existing branch `feature/historical-conditional-rates`. The private season database belongs outside this repository. The season begins with no events, tickets, or forecasts. Do not initialize a second season when returning to the project.

## Resuming after a chat change

1. Recover the latest private `WSHL_X_UFC_2027.sqlite`, last independently saved journal head, evidence and export. Open a working copy outside Git. Never put a ticket, screenshot, or real database in repository data or Actions artifacts.
2. Run the verification command below with the last saved head. Check the season and entry count. In a disagreement, inspect both copies and the prior export before writing anything. Each change must build on the latest head. A new analyst should be able to recover the same entries and report.
3. After each command, preserve its returned head and a fresh exclusive export. Save the updated private database as the next version of the same file. Keep recovery exports independently. A checkpoint file or correction never replaces a frozen prediction.
4. Restore only into a previously unused path. Use the trusted head from the original export. The restore command checks the scope, terms, sequence, canonical payloads and chain before publishing the new file. Preserve the original and compare the reports.

Run with the repository installed in editable mode or `PYTHONPATH=src`. These commands operate on private files, with shell variables set to their actual paths and hashes.

```bash
python tools/season_2027.py "$DB" LIVE verify --head "$HEAD"
python tools/season_2027.py "$DB" LIVE report --head "$HEAD" --output "$NEW_REPORT"
python tools/season_2027.py "$DB" LIVE export --head "$HEAD" --output "$NEW_EXPORT"
python tools/season_2027.py "$NEW_DB" LIVE restore --head "$HEAD" --request "$NEW_EXPORT"
```

## Before the card

- Confirm the event identity, date, first-fight UTC time, rounds, rules, weight classes, roster, aliases, UFCStats profile IDs, weigh-in changes and dated matchup research. Keep original source bytes privately under the SHA-256 of each file. A hash detects changes. The operator still needs to read and confirm the source.
- Check the history through the day preceding the input cutoff, with no event-day results. Start from the pinned December 12 data, append verified intervening history, and preserve old rows. Record missing physical data as null. Keep UFC records distinct from the Reference performance count, which may exclude nonperformance outcomes. Unresolved identities cannot be priced.
- Use the original nine registered binaries, Reference selection and native Historical and Unified views. Keep all comparison forecasts under their own name and version, with independent pre-fight evidence. The December refits and comprehensive challenger remain research. Attach regional comparisons only as a matched, identity-verified pair. Unavailable research never becomes a wager.
- Follow the input types in `season_inputs.lineup`, the review fields in `build_2027_stage_a.review_for`, and the policy in `research/config/2027_manual_stage_a_v1.json`. Do not put any book or price data in the Stage A files. Recheck publication within 72 hours before first fight. Require a clean event-specific source revision.

```bash
python tools/build_2027_stage_a.py --dataset "$BASELINE" --current "$CURRENT" \
  --inputs "$INPUTS" --review "$REVIEW" --evidence "$EVIDENCE" --output "$NEW_BUNDLE"
```

A local bundle has no live standing. When the real card is available, use the project’s one-shot, pre-event GitHub publication process. The registered workflow path is `.github/workflows/ufc-2027-stage-a-publication.yml`. Publish only inputs.json, stage_a_model_raw_three_view.json and stage_a_final_selection.json under `ufc-2027-stage-a-<run_id>-1`. No live publication runs during preseason. Accept the original successful push attempt only. Verify branch, revision, archive SHA-256 and times from independent GitHub metadata. Save the downloaded ZIP, run and artifact JSON. Submit their local paths as `archive`, `run`, and `artifact`. Use the returned freeze digest for subsequent operations. If a fighter or the format changes, publish a new pre-start version with explicit `supersedes` and `reason`. Do not overwrite the earlier publication.

```bash
python tools/season_2027.py "$DB" LIVE stage --head "$HEAD" --request "$STAGE_REQUEST" --evidence "$EVIDENCE"
```

## FanDuel and issued selections

Recheck the [Virginia house rules](https://policies.fanduel.com/SB/VA/2026-10-15T12-42-58.html) on event day. Keep a copy of the applicable rules. Stop automatic interpretation of a changed rule until it has been reviewed against that market. Manually verify every screenshot, side, line and timestamp. Omit unverified offers and document missing coverage. A screenshot without a trustworthy capture time cannot establish a priced pick.

The `card` request carries `freeze`, `at` and `transcription`. The latter includes scope, event ID, freeze hash, FanDuel, VA, confirmation that the board was reviewed, sources, outcomes, and a reason by bout ID for missing boards. Source files are addressed by their SHA-256 under the private evidence directory. Each outcome retains its exact displayed label, source key, bout and ordered profile IDs, rounds, normalized market type, side, exact line, signed American odds or null, and status. See `season_board.transcribe`. The normalized market labels are operator-entered codes. Never guess the spec from text.

| Market | Fighter ID | Selection | Line |
| --- | --- | --- | --- |
| Moneyline | Selected ID | null | null |
| Method of Victory | Selected ID | KO_TKO, SUB or DEC | null |
| Double Chance | Selected ID | Array of two distinct methods | null |
| Total Rounds | null | OVER or UNDER | Exact decimal string |
| Fight to Go the Distance | null | YES or NO | null |
| Fight to Start Round | null | YES or NO | Integer round |

- Store the moneyline and exact method from Stage A even without prices. Use only eligible timing outcomes in the current board. The proposed full-card ranking uses highest probability at the quoted line, with expected profit per unit as a tiebreaker. No eligible timing market means an unavailable slot. Keep all diagnostic lines out of the selection count.
- A later `snapshot` preserves the original card. Use `issue` for an additional pick and `tag` for Best Bet or another name on an existing pick. A parlay has its own price and ticket, with references to the existing leg IDs. No duplicate tickets for diagnostic legs.
- Use `official` only with the existing reviewed two-tier gate. Empty reviews approve nothing. A SIDE or LEAN label alone has no stake. Use `ticket` only for independently reported, confirmed FanDuel slips with prices and exact stakes. Keep the ticket ID stable across retries.
- Update the saved head after every write. The request for each action follows its named method in `season_journal.Season`.

```bash
python tools/season_2027.py "$DB" LIVE "$ACTION" --head "$HEAD" --request "$REQUEST" --evidence "$EVIDENCE"
```

## After the event

Use `result` for official fight facts and `settle` for verified exceptional prices, ticket outcomes and parlay payouts. Supply source, hash and time. Preserve the announced result and distinguish verified transcription errors from later appeals. A correction must reference the latest record digest, state a reason and carry a later time. Ambiguous outcomes stay pending.

- At exactly 2:30 the half-round total settles Under. A round starts on the referee signal. Going the distance requires completion of all scheduled rounds. A technical decision can settle DEC without going the distance.
- Record W, L, push, void, pending and unavailable separately. Exclude pushes and voids from ROI risk. Returned stakes include refunds. Win percentage uses wins and losses only. Units are exact fractions until presentation. Missing odds contribute no units.
- `full_card` contains the current primary slots. `all_issued` also retains additional and superseded issued selections. `official` is a flat comparison for the approved subset. `official_recommended_stakes` uses reviewed stakes. `actual` uses reported tickets only. These overlapping views must never be summed. The one-unit comparison is a provisional reporting convention only.
- Check `forecast_accuracy` and `diagnostic` independently of book settlements. Compare methods, exact results and the top two through five without reranking after results. Keep the timing subgroups within the timing total. Reject prospective credit for any fixture, backtest, reconstructed or unverified publication.

## Fight-week facts and the fight-week shadow column

- In the Stage A review, each fight may carry an optional `fight_week` block (see `src/wshlx_ufc/fight_week.py`): for each side `replacement`, `notice_days` (only for a replacement), `missed_weight` and `lbs_over`; plus `catchweight_lbs`, `altitude_1200m`, `weigh_ins_complete` and a verified `source`. Unknown is null. Weigh-in fields stay null until `weigh_ins_complete` is true; use the existing pre-start superseding freeze after weigh-ins.
- The build attaches informational `caution_notes` to the frozen row after the pick is assembled. Notes never change a pick, probability, posture, Stage B selection or stake.
- The separate `fight_week_winner_shadow_v1` column (`research/config/2027_fight_week_winner_shadow_v1.json`, artifact `artifacts/v2027_fight_week_shadow/`) is a user-authorized shadow. It did not meet the registered advance rule. Produce it with `tools/fight_week_shadow_2027.py` from the same card and review facts once the comprehensive shadow's live inputs are certified, keep it under its own name and version, and grade it with `forecast_accuracy`. It is never the official pick.

## Weekly history update (before each card)

1. Download the four UFCstats-format files from `Greco1899/scrape_ufc_stats` and record the commit (`git ls-remote https://github.com/Greco1899/scrape_ufc_stats HEAD`).
2. Archive Wikipedia event pages: `python tools/fetch_wikipedia_ufc_events.py "$WIKI_DIR"` (fresh, empty directory).
3. Append only verified new events, checked through the day before the card's as-of date:

```bash
python tools/update_2027_history.py --base "$LAST_SNAPSHOT" --greco "$GRECO_DIR" --greco-commit "$COMMIT" \
  --wiki "$WIKI_DIR" --checked-through "$DAY_BEFORE" --output "$NEW_SNAPSHOT"
```

The tool refuses to run if any new bout disagrees with its Wikipedia results table (fighters, winner, method class, round, time), if an old row would change, or if a new fighter's profile is missing or ambiguous. No-contests, draws, DQs and overturned results are quarantined and listed in the manifest. Use `$NEW_SNAPSHOT/manifest.json` values for the card input's `history` block (`history_through`, `checked_through`, file hashes); the pipeline's `verified_tables` re-checks every old row. Training data and model versions never change.
