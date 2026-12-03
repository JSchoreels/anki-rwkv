# Do donated reviews train as well as the 10k dataset? (SM196)

Exploration screen (rule: improve LogLoss or shrink the models). Data quality only: no release, no go/no-go on shipping.
Models trained on donations are screen artifacts: never uploaded or published.

## Question

The campaign has collected about 3,760 donors with reviews and about 437M unique reviews (revlog-only copies,
`D:/anki-rwkv-revlog-only`, 2026-12-03 03:45). The MIT-licensed model will train only on donations. Before that: are
donated reviews as useful for training as the 10k dataset's, review for review, or do they need filtering (duplicates,
other apps, odd histories)?

## Base and recipe

- **Base:** six-layer Tiny Instant-Only with session inputs (SM183), `E89-F65e-F77a/master.pth` (sha256 `8756f467...`).
- **Recipe:** the write-back screen's control (SM189 `b-ctl`) unchanged: instant head, AdamW, phase A trunk frozen,
  phase B all, one step per 2 users, each user's first reviews from a zero state as one batch (cap 81,920), seed 2025,
  batch seed = seed + slot user (+10,000 in phase B), GPU cap 0.8. Run tree `wt/sm196-run` = SM194's `1ad7cd22` plus two
  opt-in commits (`3c68c52a` donor plan, `59e9cc57` per-user loss log); unset, the trainer is SM194's exactly (C1).

## Arms (and why b-ctl is not reused)

`b-ctl` trains on 5,000 gate users (500 in phase A, 2,750 steps, 222,527,100 reviews). A matched donor arm would need
5,000 donors; there are about 3,760 with reviews and about 3,180 after the leak exclusion. So both arms are retrained
at half the size, same recipe, seed and step count, differing only in the data:

- **(A) `a-10k`:** `--phase-a-users 250 --phase-b-users 2500`: the first 2,500 gate users of SM189's seeded order
  (phase A = the first 250, phase B = the 2,500 reshuffled), 1,375 steps, 109,511,913 reviews (99,603,332 + 9,908,581).
  The phase lists and batches are SM189's code path (C1).
- **(D) `d-don`:** the same phase lists slot for slot; each gate user ("slot") is replaced by its own donor, truncated
  to the slot's review count (`SM196_PLAN`: slot -> donor user, reviews). So every optimizer step sees exactly as many
  reviews in D as in A, and the totals are equal (C4). Batch seeds stay the slot's.
- `b-ctl` (5,000 users) is kept as report-only context: each arm vs b-ctl shows what halving the data costs.

## Donor users (`sm196_donors.py`)

One donor = one user, built with the pipeline's own functions (imported read-only from main; nothing in main, the
watcher, its cache or the donation folders is written):

1. **Grouping:** `donations_incremental.group_cols` on a copy of the watcher's cached pairs (the inventory's donor
   grouping: shared review ids, same sessions, same archive). 4,264 collections -> 3,843 donor groups, 3,761 with
   reviews, 437,503,746 union reviews (2 collections not yet compared by the watcher left out).
2. **Review-level dedup (DQ06):** within each donor (near-duplicates, whole-second copies) and across donors
   (inherited history, `review_dedup.cross_donor` over all donors with hash ranges, as the inventory): 163,476 rows
   within donors, 710,127 copies across donors (2,070 donors give some up). Peak memory of the cross step 6.1 GB
   (slightly over the 6 GB rule; run once, read only).
3. **Build:** per sampled donor, `donations_to_dataset`'s pass 2 (merge rules, the 2006 rule, the dataset builder's
   rules: filtered-deck rows without rescheduling dropped, history from the card's last Learning start, states,
   `day_offset` from the donor's own rollover and UTC offset, intervals), both layouts (answer-time for the trainer,
   show-time for the session inputs), aligned by the parquet row index. `.revlog` research exports are kept: the
   loader gets every column it needs from them (day boundary from the exported `next_day_at`).
4. **Ids (a confound found and fixed):** the 10k training export (`anki-revlogs-10k-original-20261011`) holds
   order-preserving small integer ids (card ids 0..n), the donations export raw Anki ids (ms timestamps). Ids are only
   keys, except one place: the loader's placeholder note of a deleted card is `314159265358979323 + card id` in a
   float64 column, which rounds to steps of 64, so deleted cards with nearby ids share a note (DQ07). With raw ids the
   grouping would differ from the 10k users'. The donor ids are therefore remapped to dense order-preserving ranks
   (cards over the cards table plus every reviewed card, notes, decks over the decks and cards tables, presets), like
   the 10k export. The deleted-card "neighbour" rule uses the id order, which the remap keeps.
5. **Size-matched sample (seed 0):** slots in decreasing review count; for each, a random unused eligible donor whose
   size is within x1.25 of the slot user's own (uncapped) size, widened x1.5, 2, 3, 5, then any donor with at least
   the slot's reviews. Donors whose built size comes out below the slot's count are redrawn. Matching the size keeps
   the share of complete histories (and of truncated ones) similar in both arms; a plain random sample with equal
   totals would give fewer, bigger donors and fewer steps.

## Leak check (`sm196_donors.py overlap`)

- Every donor's unique reviews are matched against every review of the 1,488 evaluation users (723 of the 732 set and
  765 decisive users, 98,541,132 reviews) on (answer ms, rating, duration); the answer ms of a 10k review = show time +
  duration in the `-id` export.
- **Rule (strict, as asked): a donor with any match is excluded.** 576 of 3,761 donors are excluded; they touch 736
  evaluation users (349 of the 732 set).
- **Chance level:** ms answer times are dense, so the same match with the donor's times shifted by +1 day already
  flags 552 donors (45,427 matches against 257,162 real). Only about 63-84 donors match far above chance (real overlaps:
  the same person or inherited shared-deck history). The strict rule therefore also removes many donors that only
  collide by chance, mostly large ones (440 of the 1,308 donors with 90k+ reviews). This shifts the eligible pool
  (fewer donors active in the 10k dataset's years); it cannot leak. Reported, not corrected.
- **Validation:** the five evaluation users of the earlier independent donor-vs-10k audit are all caught, each with
  20+ matches. C3 repeats the check on the built training rows of every planned donor (0 matches) and on a synthetic
  overlap (an injected copy is caught, a 1-second shift and a different duration are not).

## Columns (C2)

Same loader, same inputs (`e2s-query`, deleted cards `neighbour`, session columns from the show-time layout with the
fixed SM179 scale constants). Built the same way as the 10k export: durations as rslib decodes them (no cap), states,
day offsets (donor rollover and timezone; research exports use the exported boundary), intervals. Known differences,
reported in `sample.json` and C2 (aggregate): the share of reviews of deleted cards, research-export donors (no deck
config; boundary as exported), Fushi donors (another app; time values may be capped at 60 s in older Fushi builds; the
row-level app origin is not kept in the revlog-only copies, so the share of other-app reviews is only visible by source).

## Evaluation and rule

- Scorer exactly as SM189 (`--inputs e2s-query --split-existing --deleted-cards neighbour`, prior buckets): the 732 set
  at REF (w8+s8hx8), the decisive users at REF, the 732 set at T24 (w8+lr2.16.4q8x8). All are 10k users neither arm
  trained on.
- **Pre-registered:** D vs A instant LogLoss change per read-out, paired user bootstrap 95% (2,000 draws, seed 0):
  "donations train as well" if the CI upper bound is at most +0.05%; "donations train better" if the change is at
  most -0.05% with the CI below 0; "donations train worse" otherwise. The overall line is the weakest read-out.
- **Report only:** existing / deleted cards, 128+ answers, each arm vs b-ctl, T24 vs REF, and the training-loss
  breakdowns: each slot's loss before the step that uses it (phase B, slots not in phase A, i.e. first sight), D
  against A on the same slots, by donor source, donor size, research-export donors, slot size (groups of 5+ donors).

## Doubts

- **Novelty:** the gate users are among the base's own 8,000 training users, so arm A repeats data the base has seen
  while arm D is new to it. This favours D; a "worse" result is then a strong signal, a "better" one may be novelty.
- **Selection:** the strict leak rule and the size matching select donors (about 85% of donors are eligible); the
  sample is not all donations.
- **Truncation:** each donor gives its first reviews up to the slot's count (median kept share in `sample.json`).
- Half the training size of b-ctl: differences may be smaller than at 5,000 users.

## Proofs

CPU (`sm196_check.py cpu` -> `check-cpu-sm196.json`): C0 trees, C1 arm A = SM189 bit for bit, C2 arm D columns and
ranges vs A, C3 leak exclusion (synthetic + built rows), C4 equal totals, C5 CPU trainer with the plan, C6 slot-for-slot
phase lists. GPU smoke (`sm196_gpu_check.py`): both arms' memory on an 81,920-review slot, b-ctl reproduced from the
new run tree, scorer on both checkpoints.

## Privacy

Per-donor data (groups, file paths, overlap counts, the plan, build results, the per-user loss logs) stays in
`%LOCALAPPDATA%/anki-rwkv-donations/sm196/`; the built users in `wt/sm196/data/` (never committed). Committed: this
design, the scripts, aggregate JSON (`overlap.json`, `sample.json`, `check-cpu-sm196.json`), rows of the 10k
evaluation users and aggregate results.
