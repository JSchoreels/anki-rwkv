# Donations dataset (SM177)

`scripts/donations_to_dataset.py` turns the donated Anki collections into the anki-revlogs-10k layout, one user per donor, so that training and scoring can read them like the 10k dataset. It is needed before any model trained only on donations (MIT-licensable weights) can be trained. CPU only; nothing here touches the GPU.

## Output

`data/donations-YYYYMMDD/` (under `data/`, which is gitignored; never commit it):

| Path | Content |
|---|---|
| `revlogs/user_id=N/data.parquet` | `card_id`, `day_offset`, `rating`, `state`, `duration`, `elapsed_days`, `elapsed_seconds`, `review_time` (all int64) plus the pandas index column `__index_level_0__`: the schema of `data/anki-revlogs-10k` (the `-id` variant, builder flags `--raw-ids --show-time --emit-review-time`) |
| `cards/user_id=N/data.parquet` | `card_id`, `note_id`, `deck_id` (int64; deck = original deck for cards in a filtered deck) |
| `decks/user_id=N/data.parquet` | `deck_id`, `parent_id`, `preset_id` (int64; normal decks only, parent 0 when none) |
| `sources.parquet` | one row per user: `user_id`, `source` (campaign / LMSherlock / Expertium / Fushi), `files` merged, `reviews_unique` (the inventory's count), `reviews_after_review_dedup` and its parts (`reviews_second_precision_copies`, `reviews_near_duplicates`, `reviews_cross_donor_copies`; rule 9), `reviews` (rows kept), `cards_reviewed`, `reviews_deleted_cards`, `cards`, `decks`, and the day boundary used (`day_rule`, `rollover_hour`, `rollover_source`, `utc_offset_minutes_west`, `offset_source`) |
| `summary.json` | aggregate counts, the count check and the loader check |

- **User ids** are 1,000,001, 1,000,002, ... in the inventory's donor-group order, so they cannot collide with the 10k dataset (1..10,000). They are per snapshot: a rerun with new files can renumber donors.
- **Entity ids** are the raw Anki ids, as in the `-id` variant. The model only uses them as keys (`docs/SMALL_MODEL_INTEGRATION.md` 6.1).
- **Answer-time layout** (`--answer-time-out DIR`): the same users in the layout of `data/anki-revlogs-10k-original-20261011` (no `review_time`; `day_offset` and the intervals from the answer time, i.e. the builder without `--show-time`). The training run (`scripts/run_full_training.py`) and the held-out scorer read that layout; the show-time queries come from `--inputs e2s-query` there.

## Merge rules

1. **Files** are read with `scripts/donor_inventory.py`'s own functions (`iter_sources`, `read_collection`): `.apkg`, `.colpkg`, `.anki2`/`.anki21`, `.zip` archives of packages (zstd via Git's `libzstd.dll`) and `.revlog` research exports (see below). Other files are ignored, by the inventory too.
2. **Donors** are the inventory's groups (`donor_inventory.group_donors`, the same code its report uses): files that share 10%+ of their review ids, review in the same sessions, or come from one archive belong to one donor. Exact duplicates fall into their original's group. "Same sessions" (window rule, tightened 11-29) = at least 30 shared 10-minute windows, at least half of the smaller file's windows, and at least 1.5 times as many shared windows as with one file shifted by 1-3 days: two people who both study at the same hours every day match as well at a 1-day shift, and a file of a few sessions no longer chains heavy daily users together (the 11-29 audit split 5 such chains).
   - Card and note ids are **not** used as same-person evidence: shared decks keep their ids across people (hundreds of unrelated pairs share 50%+ of their card ids), and Fushi's feed remaps card ids.
   - A shared deck exported with its history carries its author's reviews into other collections (a few % of either file, below the 10% rule): those donors stay apart, and the inventory's `reviews_unique` counts each copied review once (`reviews_copied_across_donors`: same review id, rating and duration in two donors). Since 11-29 the converter also keeps such a review in one user only (rule 9). Ids shared by chance (different rows; some clients write whole-second ids) stay separate reviews.
3. **Reviews**: a donor's reviews are the union of the answered review ids (ease 1-4) of its files, each review once. When several files hold the same review id, the row comes from the first file (in priority order) that still has the card, else from the first file. Priority order = the file with most answered reviews first, then file order.
4. **Cards and decks** come from the first file in priority order that holds them. The cards table holds every card of the donor's files, the decks table every normal deck, as the research export does.
5. **Deleted cards**: reviews whose card is in none of the donor's files are kept and the card stays out of `cards`, as in the 10k dataset. The loader then gives such a card its own note (`314159265358979323 + card id`), the shared placeholder deck and preset, and the flags 13-15.
6. **Dataset-builder rules** (anki-revlogs-dataset-builder `e299465`, `process_revlogs`; the export side is rslib `export_dataset`):
   - kept: `ease` 1-4 (the export's `button_chosen >= 1`), every review type 0-5, except filtered-deck rows without rescheduling (type 3 with factor 0);
   - per card, in (card id, review id) order: only the rows from the card's last Learning start (a type-0 row whose previous row of the card is not type 0); a card without a Learning start is dropped entirely;
   - `state` = review type + 1, 0 on that Learning start;
   - `duration` = the revlog `time` in ms as rslib decodes it (a value that is not an integer in u32 range becomes 0), no cap;
   - `review_time` = review id - duration (show time); `day_offset` = trunc((review_time / 1000 - next_day_at) / 86400), shifted so the user's first day is 0;
   - `elapsed_days` = `day_offset` difference and `elapsed_seconds` = trunc(review_time difference / 1000), clamped at 0 (seconds only), from the card's previous kept row in (card id, review id) order; -1 on state 0;
   - rows sorted by `review_time` (stable sort; ties keep the card/review order; the builder's sort has no tie-break).
7. **Impossible timestamps** (added 11-27): answered reviews whose review id (answer time) is before 2006-01-01 UTC
   are dropped after the count check and before the builder rules (`MIN_REVIEW_MS`). Anki did not exist yet; the
   rows come from a wrong device clock (one collection dated 2000) or a zeroed id (1970), and their intervals of
   decades run off the model's interval grid (exp(21) s, about 42 years): the GPU scorer then fails with a
   device-side assert. `sources.parquet` counts them per user (`reviews_dropped_bad_time`), `summary.json` in total.
   A card whose only Learning start was such a row loses its other rows too (rule 6). In the 11-26 build: 106 rows
   of 2 donors, plus 274 rows of 74 cards that lost their Learning start; `data/donations-20261126-timefix` is that
   build with the rule applied in place (SM178's `sm178_timefix.py`, same users and ids).
8. **Counts**: `reviews_unique` is the inventory's unique count (`donor_inventory.merge_group`); `reviews` is smaller because of the review-level dedup (rule 9), the 2006 rule (rule 7) and the builder rules in 6 (cram rows, history before the last Learning start, cards never in Learning).
9. **Review-level dedup** (added 11-29, `scripts/review_dedup.py`, DQ06 in `docs/DATA_QUALITY.md`), after the union of rule 3 and before rule 7; the inventory's published `reviews_after_review_dedup` counts the same rows:
   - **(b) near-duplicates**: rows of one card with the same rating, each at most 1 s after the previous, are one review (a double-logged answer or a re-import); the row with a ms id is kept before a whole-second one, then the earliest.
   - **(c) whole-second copies**: a row whose id is another row's ms id truncated to whole seconds, with the same rating and duration, is a copy (the card id may differ: an import remapped it). Two different reviews less than 1 s apart with the same rating and duration are common when durations are rounded, and one ms id in 1,000 ends in 000 by chance, so the rule applies only when a donor has 50+ such matches and 10x the chance count.
   - **(a) inherited history across donors**: the same review in two donors (same answer second, rating and duration; card ids and intervals are not compared: imports remap cards, and the interval differs in about 20% of exact copies) is counted once when the two donors share an uninterrupted block of 20+ such reviews (consecutive in one donor's history, in the same order in the other's) or the same ms id. The review stays with the donor that has most of its own reviews within 30 days of it (the author, who was studying then); ties go to the bigger donor. Matches without a block or a ms id (chance, mostly rounded durations) stay.
   - The recipient's later reviews of an inherited card stay; when the inherited part held the card's Learning start, the builder rule 6 drops the card's remaining rows in that user, as for any card without a Learning start.

## Research exports (`.revlog`, added 11-28)

A `.revlog` file is what Anki's "export dataset for research" writes (rslib `scheduler/fsrs/params.rs` `export_dataset`): an uncompressed protobuf `anki.stats.Dataset` (`proto/anki/stats.proto`) with `revlogs` (id, cid, usn, button_chosen, interval, last_interval, ease_factor, taken_millis, review_kind), `cards` (id, note_id, deck_id), `decks` (id, parent_id, preset_id) and `next_day_at`. It is the export the anki-revlogs-10k dataset was built from.

- **Ids are not anonymised or remapped**: the export copies Anki's own review, card, note, deck and preset ids (only `usn` is written as 0). A donor's `.revlog` therefore shares its review ids with a `.colpkg` of the same collection, and the usual same-donor rule (rule 2) groups them.
- **Rows exported**: revlog rows with ease 1-4 plus ease 0 with factor 0 (manual entries, which the pipeline drops like any ease 0 row); every card (deck = original deck for cards in a filtered deck); normal decks only. No deck names, no note text.
- **Decoding**: `scripts/anki_dataset_proto.py`, a pure-Python decoder (varints and length-delimited fields; fixed 32/64-bit fields and unknown field numbers are skipped; `--self-test` round-trips a synthetic message with unknown fields). The inventory converts each file to a temporary SQLite in its scratch folder (`revlog_to_sqlite`) with the tables it already queries: `revlog` (`button_chosen` -> `ease`, `review_kind` -> `type`, `taken_millis` -> `time`, `ease_factor` -> `factor`), `cards` (`odid` 0), `decks` (empty name, exported parent and preset ids), empty `notes` / `notetypes`, and a `research_export` table that marks the file and keeps `next_day_at`. Counting, duplicates and same-donor grouping run unchanged on it; the SQLite is deleted after reading.
- **Subject**: "Unknown" for all its reviews (no names or text to classify). When the same reviews also come from a collection with a known subject, the known subject wins; a donor's main subject is "Unknown" only when nothing else names it.
- **Decks** in the converted user keep the exported `parent_id` / `preset_id` (the converter does not rebuild parents from names, which are missing).
- **Day boundary**: see below.

## Day boundary

The 10k export takes `next_day_at` from Anki's `timing_today` on the exporting machine: the next rollover at the rollover hour in the machine's current UTC offset, with fixed 86,400 s days (no daylight-saving shifts). The converter rebuilds it from each donor's collection config (the top-priority file that has one):

- **rollover hour**: config `rollover` (modern `config` table, or legacy `col.conf`); missing = 4, the value Anki itself writes when a v2 collection lacks it (`rollover_source = default-4`);
- **UTC offset**: config `localOffset` (minutes west of UTC; Anki's `timing_today` rewrites it whenever the machine's timezone differs from the stored value, a missing value counting as UTC, so it is the donor's last-used timezone); if missing `creationOffset`; if both are missing **UTC** (`offset_source = fallback-utc`): the days then roll over at the rollover hour UTC;
- **Campaign uploads carry neither `localOffset` nor `rollover`** (checked 2026-12-03 on the archived originals). The fork's campaign exporter (`rslib/src/import_export/campaign.rs`) builds a fresh snapshot collection and copies only `crt`, `creationOffset` and the campaign id, as Anki's `.apkg` export does. These donors therefore get `creationOffset` and rollover 4. Only full collections sent outside the campaign (Dropbox folders, survey and partner collections) keep both keys: 277 of the 3,942 conformed collections. The revlog-only conformer keeps both keys when the original has them. On a sample of 70 full collections where both are known, `creationOffset` equals `localOffset` for 66%, differs by one hour (daylight saving) for 26%, and `rollover` is not 4 for 41%. Using `creationOffset` and rollover 4 instead of the true values moves a median of 0% and a mean of 2.5% of a collection's reviews to another day (56 collections);
- **v1 scheduler** (`schedVer` 1): days start at the collection creation time `crt` + k days, as Anki's v1 timing does (`day_rule = v1-crt`);
- `next_day_at` = the first such boundary after the donor's last review. Only its phase matters, since `day_offset` is shifted to start at 0.
- **`.revlog` research exports** have no config, only Anki's `next_day_at` at export time. Its phase (seconds after UTC midnight) is the rollover hour in the exporting machine's UTC offset; rollover and timezone cannot be told apart. The converter takes the timezone as UTC (the missing-config fallback) and the rollover as the UTC time of that phase (`day_rule = export-next-day-at`, `rollover_source = export-utc-phase`, `rollover_hour` = its UTC hour, `offset_source = fallback-utc`), so the boundary is exactly the exported one, as the 10k dataset builder uses it. A file with no `next_day_at` (0) gets rollover 4 at UTC. When a donor also sent a collection, the top-priority file (most answered reviews) gives the boundary, as for any merge.
- The 2006 rule (rule 7) applies to research exports too.

`summary.json` (`day_boundary`) counts the users per rule and fallback.

## First build (2026-11-26)

`data/donations-20261126` (and `-answer-time`), from the 264 collections of the three folders (0 read errors), 321 s, peak 1.1 GB:

| Source | Users | Unique reviews (inventory) | Reviews kept |
|---|---:|---:|---:|
| campaign | 51 | 13,505,432 | 12,954,035 |
| LMSherlock | 107 | 19,071,378 | 18,096,822 |
| Expertium | 60 | 9,375,952 | 8,840,564 |
| **total** | **218** | **41,952,762** | **39,891,421** |

- 224 donor groups; 6 have no answered review and get no user. 218 users, ids 1,000,001 to 1,000,218.
- **Count check**: the converter's union count equals `merge_group`'s for all 218 donors (0 mismatches), and the totals per source equal the published inventory aggregate of the same files (`pages/data/donations.json`, 19:49).
- **Loader check**: 5 users (221 to 253,125 rows) build their features with `get_rwkv_data` in both layouts; the only non-finite column is `label_review_th` on each card's last row, as for the 10k dataset.
- **Day boundary**: rollover from the config for 176 users, default 4 for 42; offset from `localOffset` 176, `creationOffset` 38, UTC fallback 4; no v1 collection.
- **Smoke test** (information only): the six-layer Tiny two-head model (SM130), w8+s8, on 20 users spread over sizes up to 400k reviews (1,621,900 benchmark test reviews), CPU, the 732-set protocol (answer-time layout, `--inputs e2s-query`, `--deleted-cards neighbour`, FSRS-6 benchmark test reviews built with `rwkv/find_equalize_test_reviews.process` on the converted users): review-weighted LogLoss curve 0.3345 and instant 0.3237, against 0.3014 and 0.2780 on the 732 set. Per-user median curve 0.344 vs 0.307. Different users, so this is no accuracy comparison; the run only shows that the converted data scores end to end without errors. About 2,900 review-evaluations/s on 2 threads.

## Build 2026-11-29 (four folders, review-level dedup)

`data/donations-20261129` (and `-answer-time`), from the 359 collections of the four folders, Fushi included
(0 read errors), 562 s, peak 3.9 GB:

| Source | Users | Unique reviews (union) | After review-level dedup | Reviews kept |
|---|---:|---:|---:|---:|
| campaign | 107 | 25,865,338 | 25,850,735 | 23,804,249 |
| LMSherlock | 109 | 17,411,459 | 17,406,695 | 16,797,423 |
| Expertium | 57 | 9,055,647 | 9,048,439 | 8,529,036 |
| Fushi | 24 | 1,088,810 | 1,088,680 | 1,079,467 |
| **total** | **297** | **53,421,254** | **53,394,549** | **50,210,175** |

- 305 donor groups; 8 have no answered review. 297 users, ids 1,000,001 to 1,000,297 (renumbered from the 11-26/27 builds).
- Review-level dedup (rule 9): 10,260 inherited copies across donors, 9,385 near-duplicates, 7,060 whole-second
  copies; the total equals the inventory's published `reviews_after_review_dedup`. 115 rows dated before 2006 dropped (rule 7).
- **Count check**: the union count equals `merge_group`'s for all 305 donors (0 mismatches). **Loader check**: 5 users
  build their features with `get_rwkv_data`.

## Privacy

- The donation folders are opened read-only. Packages are extracted, read and deleted one at a time in a temp folder outside the repository; the per-file arrays live there too and the whole folder is deleted at the end (`--keep-scratch` keeps it, for debugging only).
- The output holds no donor name, file name, deck name or note text: ids, ratings, times and the source label only. `sources.parquet` and `summary.json` are local data like the rest of `data/`.
- Source labels (campaign / LMSherlock / Expertium / Fushi) are the folder a donor's reviews mostly came from; a donor is never labelled by name.
- Never commit `data/donations-*`; published pages show aggregates only (`scripts/publish_donations_page.py`). Never read the live Anki profile folder (`%APPDATA%\Anki2`).

## Rerun

```
OMP_NUM_THREADS=4 .venv/Scripts/python -X utf8 scripts/donations_to_dataset.py \
    --out data/donations-YYYYMMDD --answer-time-out data/donations-YYYYMMDD-answer-time --validate 5
```

`--folder` (repeatable) and `--source-labels` replace the four default folders (campaign, LMSherlock, Expertium, Fushi; the same as `scripts/publish_donations_page.py`, Fushi added 11-29) and their labels. The output folders must be new or empty. The process runs at below-normal priority with at most 4 threads per library; memory stays well below 6 GB (one collection at a time in pass 1, one donor at a time in pass 2; review ids as numpy arrays).

Validation built in: the per-donor union count must equal `donor_inventory.merge_group`'s count (`count_check`), and `--validate N` builds the training features of N users (spread over sizes) with `rwkv.data_processing.get_rwkv_data` (`loader_check`).
