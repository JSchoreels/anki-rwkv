# Data quality

Track dataset anomalies, audit methods, and proposed filtering rules here. Keep
pending and completed investigations visible, with supporting evidence and next
steps. GPU and training optimization tracks belong in
[GPU_OPTIMIZATIONS.md](GPU_OPTIMIZATIONS.md).

## Investigation tracks

| ID | Investigation | Status | Evidence | Next step |
|---|---|---|---|---|
| DQ01 | Audit repeated review patterns | Pending; feasibility inspection only | Raw reviews contain chronological card order, day offsets, ratings, learning states, answer durations and per-card elapsed times. No detector or thresholds have been tested. | Rank repeated long card sequences and ordering of shared cards across days, with rating/duration evidence. Inspect examples before choosing anomaly thresholds; report supporting review ranges. |
| DQ02 | Exact history containment, uninterrupted common blocks, and user graph | Implemented; functional checks and full 10,000-user audit complete | [Detector](../scripts/review_relations.py), [checks](data-quality/checks.json), [full-cohort measurements](data-quality/benchmarks/optimized-full-cold.json), and [D3 results](data-quality/index.html). 727,738,650 events; two equal-history groups, 18 strict containment edges and 14,880 common-block edges. | Inspect related components before proposing any filtering. Training impact remains unmeasured. |
| DQ03 | Improve exact relation detector speed | R14 retained; stopped below updated 20% threshold | [Matched measurements](data-quality/performance.json): final full trial **270.77 seconds**, **4.88%** below the faster R13 control (308.58 / 284.65 seconds); 413.1 MiB sampled peak process RSS. Complete candidates and exact outputs agree. Controls varied by 7.75%, limiting precision of the speedup estimate. Earlier rounds and inconclusive trials remain in [continuation records](data-quality/performance-continuation.json). | Keep bounded two-worker preparation and the final viewer. No further rounds under the user's updated 20% stopping rule; preserve R15 as unmeasured. |
| DQ04 | Freeze benchmark dataset identity during active-folder replacement | Resolved for GPU batch F01–F08; no filtering | The first short runner check stopped before updates with `review_time not found` after the timestamped export replaced the active folder. [Failed check](../artifacts/diagnostics/gpu-batch1-smoke/baseline/control/result.json), [replacement record](../artifacts/data/dataset-inspection/anki-revlogs-10k-id/replacement.json). The original export and count artifact share revision `75299740cff05894ef42d7ad990666691efdd2da`. | Pin the 500-user GPU batch to `data/anki-revlogs-10k-original-20261011` and record that path/revision. Timestamp-export training compatibility remains a separate, untested change. |
| DQ05 | Explain the large high-coverage common-block cluster | Investigated; user decision: retain users and inherited reviews | [Findings](data-quality/cluster-95.html): 43 users / 40 groups / 447 links; 13,784 inherited events, 11,804 present in all users. Common deck hierarchy and 200,511 distinct personal reviews support copied history followed by separate activity. All 4,493 missing old review rows occur on cards with later learning restarts, consistent with the export's last-sequence filter. | Keep all currently exported histories, including inherited reviews. Lineage flags remain descriptive. The original package is unidentified; any future exclusion/deduplication needs a new decision and any claimed training benefit remains unmeasured. |
| DQ06 | Review-level duplicates in the donated collections | Implemented 11-29 on request; applied to the inventory figure and the donations training data | [Detector](../scripts/review_dedup.py), [checks](../scripts/check_review_dedup.py), [section below](#dq06-review-level-duplicates-in-the-donations). 359 collections, 53,421,254 donor-union reviews: (a) 10,260 inherited copies across donors (99 donors give one up), (b) 9,385 near-duplicate rows (166 donors), (c) 7,060 whole-second copies (1 donor). 53,394,549 after review-level dedup (-0.05%). | Watch the counts as donations grow. Training impact unmeasured. The 10k dataset keeps its inherited reviews (DQ05 decision). |
| DQ07 | Deleted cards' placeholder note IDs collide at scoring time | Measured 12-02 (SM194): no fix needed | The scorer stores IDs as int32 (`rwkv/data_processing.py:498-503` in the run tree `wt/sm189-run`); the placeholder note IDs of deleted cards overflow, so all of a user's deleted cards share one note stream when scored, while training kept int64 IDs and separate streams. About 17% of reviews belong to deleted cards. Recorded in `artifacts/small-model/sm192/design.md` point 5g (branch sm192). Precise mechanism (SM194): the placeholder note id is held in float64 and rounds in steps of 64, so deleted cards fall into note groups of up to 64, which the int32 cast then gives one shared code; training had the same collision. Scoring with separate codes: -0.0015% [-0.0034, +0.0006]; one note per deleted card: +0.031% (worse, never seen in training). | None: keep the scorer as is (it matches training); the fork cannot have the collision (every scored card has a real note, i64 ids). Revisit only if the training loader changes. |
| DQ08 | [Fixed training exclusion](#dq08-fixed-training-exclusion) | Extended on December 16 and checked on both pinned exports | [Original decision](decisions/DECISIONS-full.md#d-1213-12---exclude-one-fixed-training-interval-and-flag-future-anomalies-for-review-you) and [CPU checks](../scripts/check_training_exclusion.py). The current rule removes 2,356,738 reviews from one history. | Verify each new factory trainer and matched control against the filtered input before dispatch. Accuracy impact unknown. |
| DQ09 | Human anomaly review | Decision recorded December 16. Resume the factory. | [Public screening evidence](#dq09-public-training-screen), [detector](../scripts/review_anomalies.py) and [checks](../scripts/check_review_anomalies.py). | Exclude only the longest adjacent stretch in addition to the original exclusion. Retain all other flags. January donation readiness stays separate. |
| DQ10 | [Long sessions and campaign checks](#dq10-long-sessions-and-campaign-checks) | December 14 comparison complete. Descriptive flags only. | [Distributions](data-quality/index.html#distribution), [aggregates](data-quality/patterns.json), [screen](../scripts/review_sessions.py) and [checks](../scripts/check_review_sessions.py). | Prioritize repeated long sessions under short breaks for review. Keep the existing exclusion and donation rules unchanged. |

DQ01 was originally recorded as F12 in `GPU_OPTIMIZATIONS.md` and moved here because it concerns data quality.

## DQ08 Fixed training exclusion

The [reported public history](https://github.com/JSchoreels/anki-rwkv/issues/10) has 2,834,738 reviews. In original file order, reviews 2,334,739 through 2,834,738 included 499,982 Good ratings and two Again ratings. Median duration was 580 ms. The two exports agree on the ordered source indices, day offsets, ratings, states and durations throughout this interval, even though their card identifiers and elapsed-time representations differ. The cause and the effect on accuracy remain unknown.

Jonathan approved the original 500,000-review exclusion on December 13. On December 16 he approved extending it by the [adjacent 1,856,738 reviews](#december-14-review) and resuming the factory. Exclude original reviews 478,001 through 2,834,738 inclusive from future training. Retain the first 478,000 reviews, any later additions and all other flagged intervals. Raw data, existing checkpoints, evaluation and donor rules remain unchanged. The two exports agree on the source indices, ratings, states, day offsets and durations in each of the retained and excluded intervals after matching by source index. Some adjacent rows within the extension have different physical order.

[Training input preparation](../scripts/training_exclusion.py) checks the source revision and partition SHA-256, then removes the fixed zero-based range `[478000, 2834738)` before features and next-review labels are built. Each view has a new revision and receipt under `artifacts/training-data/dq08-v2/`. The retained partition is independent. All other Parquet files are hard links, so treat both trees as read-only and keep them on the same volume. A new or reordered export needs a verified mapping of the original interval before training. Never drop a moving tail.

New full runs, accuracy tiers and cool-downs use the filtered training view when the affected history is in the training split. The LMDB recipe creates separate training labels and batches. Check both local views and the CPU tests with the following commands.

```powershell
.venv/Scripts/python.exe -B scripts/training_exclusion.py --source data/anki-revlogs-10k-original-20261011
.venv/Scripts/python.exe -B scripts/training_exclusion.py --source data/anki-revlogs-10k
.venv/Scripts/python.exe -B scripts/check_training_exclusion.py --local
```

For a new isolated Tiny trainer, use `prepare_two_pass(protocol, decay)` on a fresh first-pass template in both arms. Derive pass two from that filtered first pass. Check each frozen protocol using `scripts/training_exclusion.py --protocol <path>` from the main checkout with absolute dataset paths. Point any separate extra-pass loader at the same filtered path before building features, even when it caps the history. Check cache keys, label bounds, effective workers' data paths, model lineage and budgets separately. Hold a launch if any path is unverified. Historical controls trained on the original reviews cannot serve as matched controls.

The December 16 checks matched every retained value and the schema in both exports. All 29,933 other Parquet files per export shared the source file identity. A synthetic next-review test removed labels crossing the cutoff. The in-memory Tiny template check changed one of 8,000 training rows. The schedule preserves a separate 14-review trim. These checks cover preparation. The effect on accuracy remains unmeasured.

| Training revision | Reviews removed | Nominal reviews | Reviews per trimmed pass | Two passes |
|---|---:|---:|---:|---:|
| December 13, `dq08-v1` | 500,000 | 581,442,738 | 581,442,724 | 1,162,885,448 |
| December 16, `dq08-v2` | 2,356,738 | 579,586,000 | 579,585,986 | 1,159,171,972 |

## DQ09 Public training screen

The December 14 results below and the [session comparison](#dq10-long-sessions-and-campaign-checks) describe the first exclusion (`dq08-v1`). The December 16 decision removes one of the 19 merged intervals. The other 18 intervals from that screen, totalling 447,449 reviews, stay in the training set. They are historical flags. A fresh screen can produce different windows at a changed boundary.

On December 14, 2026, an exploratory CPU check found that the [reported pattern](https://github.com/JSchoreels/anki-rwkv/issues/10) extends well before the fixed training exclusion (DQ08). The **1,800,000 retained reviews immediately preceding the cutoff** included 1,799,928 Good and three Again ratings across 412 active days. Both public exports agree on the ratings and day offsets. Median recorded duration was 560 ms and the timestamped export gave a median 588 ms between successive answer timestamps. The last million retained reviews alone included 999,968 Good and zero Again ratings. The 1.8 million span is an inspection window, not an estimated onset. It accounts for 0.31% of a filtered full training pass. Neither automation nor an accuracy effect has been established.

The screen used only the 8,000 public training histories in the original export after the fixed exclusion, in physical review order. It checked full windows every fifth of a window and included the final window. Each flag required at least 99.9% of one rating, at most 0.01% Again and more than half of all durations strictly positive and at most one second. These exploratory settings count a missing duration as no evidence of speed. Merge overlapping windows within a history and window size. The totals below overlap across sizes.

| Reviews per window | Eligible histories | Histories flagged | Reviews covered by flags | Reviews in other histories |
|---:|---:|---:|---:|---:|
| 100,000 | 1,635 | 1 | 1,854,738 | 0 |
| 50,000 | 2,951 | 2 | 2,018,187 | 53,449 |
| 10,000 | 6,635 | 11 | 2,238,738 | 222,000 |

### December 14 review

Jonathan [brought this review forward](decisions/DECISIONS-full.md#d-1214-04---review-public-training-anomalies-this-week-you) ahead of the next expensive training comparison. The detector reproduced the exploratory counts. The union across window sizes contains 19 intervals in 11 histories, covering 2,304,187 distinct retained reviews (0.396% of the training input). The known history accounts for 2,078,738 of these reviews (90.2%). The other ten account for 225,449. The two exports matched on source index, rating and duration after aligning each interval by source index. The timing check uses consecutive differences in the [reconstructed answer timestamps](#verified-timestamp-semantics).

- **Largest interval.** In the known history, the merged flag from original review 478,001 through 2,334,738 includes 1,856,738 retained reviews on 425 active days, with 1,856,664 Good and three Again ratings. Median answer spacing was 589 ms. The immediately preceding 10,000 reviews contain 6,028 Good and 3,972 Easy, zero Again and a similar median spacing of 587 ms. The boundary reflects a change in grade mix. It does not establish when the behaviour began.
- **Very short or regular gaps.** In another history, two stretches totalling 24,000 reviews had 23,989 Hard ratings and median answer gaps of 88 and 95 ms. A separate 10,000-review stretch contained only Good ratings. Its 25th, 50th and 75th percentiles for answer gaps were 200, 200 and 201 ms. Inspect these alongside the large interval.
- **Potential false positives.** In a 53,449-review flag, 46,758 durations were positive whole seconds and 2,274 answer gaps were nonpositive. Recording precision complicates the timing evidence. At 10,000 reviews the rating criteria alone would flag 59 histories. Requiring at least 90% of all durations to be positive and at most one second leaves seven. The flags depend on the threshold. Neither a uniform rating nor a short duration by itself proves automated reviewing.

The report includes the grade and timing context for up to 10,000 reviews on each side of each flag. Keep the per-history report local. The screen reads only the pinned public training split after the fixed exclusion. It does not inspect held-out or donor histories, change any input, or establish a change in accuracy. Any new filtering requires Jonathan's decision. January donation readiness (SM176) is separate.

Run the synthetic checks and generate a local review under a fresh folder name with the following commands. Omit `--timing` when only the original filtered export is available.

```powershell
.venv/Scripts/python.exe -B scripts/check_review_anomalies.py
.venv/Scripts/python.exe -B scripts/review_anomalies.py --timing --out dq09-timing-dq08-v2
```

## DQ10 Long sessions and campaign checks

The [data quality page](data-quality/index.html#sessions) compares 8,000 public training histories after DQ08 (581,442,738 reviews) with 7,736 nonempty groups of campaign uploads received before 2026-12-13 15:30 UTC (855,503,333 reviews). The campaign screen used the inventory's numeric event cache. It grouped repeat backups, merged exact review IDs and applied DQ06 within each group. It preserved shared reviews across groups to keep sessions intact. The campaign-only grouping excludes partner files, so its counts can differ from the combined inventory's attribution. The two sources have different preprocessing and histories of different lengths.

Sort by answer time. Measure elapsed time from the first card display to the last answer. A gap from the previous answer to the next display of at least the chosen break starts a new session. Ignore nonpositive timers and timers as long as the break when reconstructing the display time. Public answers use the timestamped export's review time plus duration. Campaign answers use the review ID. Histories with more reviews have more chances to record a long session.

| Break | Public histories with a 4h+ session | Campaign histories with a 4h+ session | Public 4h+ sessions | Campaign 4h+ sessions |
|---|---:|---:|---:|---:|
| 30 minutes | 3,427 (42.8%) | 3,513 (45.4%) | 41,292 / 7,288,822 | 55,784 / 8,194,300 |
| 10 minutes | 894 (11.2%) | 905 (11.7%) | 3,348 / 9,982,840 | 5,150 / 11,808,904 |
| 5 minutes | 197 (2.5%) | 221 (2.9%) | 480 / 12,960,708 | 1,511 / 15,426,183 |

With five-minute breaks, six public histories and ten campaign groups reached four hours at least ten times. Eight public histories and ten campaign groups reached eight hours at least once. Long elapsed sessions can include pauses. Duration alone cannot establish automation.

The [rapid repetition screen](data-quality/index.html#review-flags) flagged 11 of 6,635 eligible public histories (0.166%) and nine of 5,907 eligible campaign groups (0.152%). It uses DQ09's three window sizes and criteria. Only histories with at least 10,000 reviews enter the rapid screen and the overall speed and rating distributions. Each history has equal weight. The public charts combine sparse neighbouring bins and withhold small campaign counts. No campaign identifiers, per-donor flags or raw reviews are exported. No new exclusions were applied.

Run the following checks and local screen after DQ09 with the current inventory cache and a fresh output name. Review the aggregate `summary.json` before updating `docs/data-quality/patterns.json` and rebuilding the viewer with `scripts/publish_review_relations.py`. Keep `public-flags.json` local. Load it using **Inspect public training flags locally** in the [graph](data-quality/index.html#relations) or use the publisher's `--local-flags` option with a fresh output under `artifacts/data/`. Highlighting uses the 30-minute break and includes histories with no graph links. The original shared-history audit still covers all 10,000 public histories.

```powershell
.venv/Scripts/python.exe -B scripts/check_review_sessions.py
.venv/Scripts/python.exe -B scripts/review_sessions.py --out dq10-dq08-v2
```

## DQ06: review-level duplicates in the donations

**User request 11-29:** count each donated review once (the real review total) and give the training data each
review once. `scripts/donor_inventory.py` already counted each review id once per donor (the union of a
donor's files). [`scripts/review_dedup.py`](../scripts/review_dedup.py) removes three kinds of duplicates that
survive that union. It reuses DQ02's event identity, hashes and `compare_histories` from
[`review_relations.py`](../scripts/review_relations.py), with the answer second in place of the ms id and no card id.

| Kind | Rule | Reviews | Donors |
|---|---|---:|---:|
| (a) inherited history across donors | the same answer second, rating and duration in two donors, counted once when the pair shares a block of 20+ such reviews or the same ms id; kept by the donor with most of its own reviews within 30 days | 10,260 | 99 give up copies; 105 hold shared reviews |
| (b) near-duplicate rows | the same card and rating, each at most 1 s after the previous; one row kept | 9,385 | 166 |
| (c) whole-second copies | an id equal to another row's ms id truncated to whole seconds, with the same rating and duration; only for systematic copies (50+ matches and 10x the chance count) | 7,060 | 1 |

All counts are from the 11-29 snapshot (359 collections, 297 donors with reviews). The donors' unions hold
53,421,254 reviews; **53,394,549** remain after review-level dedup, 26,705 fewer (0.05%). The earlier
`reviews_unique` (53,410,970) had already removed most of (a), the copies with the same ms id.

- **(a)** 63 donor pairs share 20+ matching reviews. 31 of them hold an uninterrupted block of 20+ reviews, up to
  2,568 reviews long, and all 31 also pass DQ02's strict rule (consecutive in both histories). Every removed copy also has
  the same ms id in the other donor; no inherited sequence with changed ids was found. 1,516 matches stay
  separate: the same second, rating and duration in two donors without a block or a shared ms id, spread over
  876 pairs (at most 41 in one pair). In the largest of those pairs the cards differ, the interval differs on 40 of 41
  matches, the matches span 621 days, and 86% of all such matches have durations rounded to whole seconds: chance. The interval is
  not part of the identity, because it differs in about 20% of the exact-id copies (10,284 -> 8,179 when
  required).
- **(b)** 2,561 of these rows are within 10 ms of each other (ids bumped by 1 ms on import); 2,750 also have
  the same duration. The count of same-card same-rating rows grows to 22,579 within 2 s and 69,625 within 5 s.
  Those are kept: the 1 s bar is the requested one, and a card can be shown again after a few seconds.
- **(c)** Only one collection holds both a ms and a whole-second copy of the same history, with new card ids. Whole-second
  ids make up 46% of its rows, and 7,060 of its 7,079 matches are exact truncations. In other donors, ms/whole-second
  matches occur at the chance rate (about 2 in 1,000 of the 316,401 pairs of different reviews less than 1 s
  apart with the same rating and duration) and are kept. No such copy was found between two files of one donor.
- **Cross-check:** an independent count by another agent gave 27,029 (0.05%). It included 374 chance
  whole-second matches in other donors and 595 chance whole-second matches between donors, which the rules above
  keep, and counted 645 fewer near-duplicates (b). The cause of that last gap was not checked.

**Where it applies.** The inventory publishes `reviews_after_review_dedup` (aggregate only; the page shows it
under "Unique reviews", and the milestones use it when it is lower). `scripts/donations_to_dataset.py` applies the
same rules before the 2006 rule and the builder rules, so a review appears in one user only. A recipient keeps
its own later reviews of an inherited card. If the inherited part held the card's Learning start, the builder
drops the card's remaining rows in that user. This differs from the DQ05 decision for the 10k dataset, which
keeps inherited reviews; that decision is unchanged. Training impact is unmeasured.

## DQ05: the large 95% common-block component

The user's current viewer settings were **Common blocks, minimum block 20,
minimum coverage 95%, Either user, All groups**, with no user search. The same
filters applied to the full SQLite audit yield 74 groups and 500 links. The
largest component has **40 representative groups, 43 actual users and 447
links**. An edge passing the Either threshold need cover only one endpoint;
connectivity does not imply 95% coverage for every pair or for both endpoints.

The public [aggregate investigation](data-quality/cluster-95.html) and
[JSON findings](data-quality/cluster-95-summary.json) describe the evidence.
Private event ranges, timestamps, card/deck IDs and metadata checksums remain
in [the local investigation](../artifacts/data/data-quality/cluster-95-either/investigation.json).
Reusable scripts are [component inspection](../scripts/inspect_review_clusters.py),
[event/metadata investigation](../scripts/investigate_review_cluster.py), and
[aggregate publishing](../scripts/publish_review_cluster.py).

### Inherited review history and deck structure

- The component's repeated-event union contains **13,784 distinct events**
  from 2017–2020. Every event occurs in **34–43 users**. All **43 users** share
  11,804 exact events concerning 4,747 card IDs. Identity includes recovered
  answer timestamp, card ID, rating and duration, not merely card order.
- This union exactly equals the reference history of user 449. Users 449,
  2066, 6812 and 7872 have equal exported histories consisting of those events.
  Twenty-two users retain the entire reference event set; 21 have some gaps.
- The shared events occupy **588,219 review rows** across these collections.
  The other **200,511 events** occur in exactly one user each within the
  component. Of the 39 users with additional events, 35 add them only after
  the inherited history ends. Four also have earlier/interleaved activity.
  This supports an inherited history followed by separate studying, including
  imports into already active collections.
- **24 users** retain all 46 non-default deck IDs in the reference hierarchy;
  **22** also retain all parent links. Those IDs lie in a **160-millisecond
  allocation batch in November 2020**, shortly after the common history ends.
  IDs indicate allocation, not each user's import date. **21 users** retain
  the same 2,730 reviewed card IDs with identical note/deck assignments.

The strongest working explanation is a deck package distributed with review
history, or another copy/transfer of the same collection. Anki's
[export documentation](https://github.com/ankitects/anki/blob/main/docs-site/manual/exporting.mdx)
states that scheduling exports can include review history, and its
[import documentation](https://github.com/ankitects/anki/blob/main/docs-site/manual/importing/packaged-decks.mdx)
describes adopting another author's learning progress. These establish a
supported mechanism, not proof of the exact package, donor, import route or
intent. Shared history alone does not imply misconduct or shared user identity.

### User decision: retain users and inherited reviews

**2026-10-11, explicitly requested by the user:** continue using these users
and their currently exported review histories, including the repeated inherited
events. Do not exclude users or deduplicate/remove their shared reviews on the
basis of this cluster. Imported past history can be present in a real user's
revlog and therefore be part of the history available to the model in use.

The common-history evidence is an explanation and an audit annotation, not an
exclusion rule. This decision does not establish that the inherited reviews
measure each recipient's own memory or that retaining them improves training
quality. No filtering or training comparison has been performed. Any future
proposal to remove or deduplicate these events requires reconsidering this
decision; claimed training benefits still require the separately authorized
validation phase in `AGENT.md`.

### A shared prefix is different from exact containment

The follow-up [prefix investigation](../artifacts/data/data-quality/cluster-95-either/prefix-investigation.json)
rechecks the 43 sources and shows that **all 43 exported histories begin with
the same 1,672 consecutive reference events**. None has a non-reference review timestamp
before that event. This does not establish when each person's collection
actually began: importing old revlogs inserts events at their original review
times, not at the import time.

Relative to the complete 13,784-event reference history:

- **21 users** retain it as a complete chronological prefix, including the
  four users whose exported histories equal the reference exactly.
- **18 users** have only later additional reviews but are missing some old
  reference events. The retained old part comes first, but is incomplete.
- **4 users** (7123, 7249, 7934 and 9124) have additional reviews interleaved
  during the reference's 2017–2020 period. Their initial uninterrupted
  reference prefixes contain 7,810, 7,400, 7,766 and 7,398 reviews respectively.

An imported deck in an already active collection can therefore explain why
common events are not one uninterrupted prefix. It does **not**, by itself,
break the detector's subset relation: `[1, 2, 3]` is still an exact subset of
`[1, x, 2, 3, y]`. User **7934** demonstrates this: all 13,784 reference events
are present despite interleaving, so reference 449 is an exact subset, while
their longest uninterrupted common block is only 7,766 reviews.

The other three interleaved histories are missing 93, 91 and 42 reference
events respectively. Together with the 18 later-only histories with gaps,
these account for all 21 failures of complete reference containment. The
learning-restart/export-filter pattern below explains the missing events.
The 11,804-event intersection is an exact subset of all 43 histories, but it
need not form one uninterrupted block in any of them.

### Why the inherited history develops gaps

Across the 21 users with gaps, **4,493 missing reference review rows** belong
to **1,229 whole card histories** (counts sum across users). Every affected
card has a later exported learning start, and none has a partially retained
old reference history. Conversely, no reference card has a later learning
start while retaining its old reference events.

The dataset's exact
[builder revision](https://github.com/open-spaced-repetition/anki-revlogs-dataset-builder/blob/e29946556796443283bf9c8e9d21f4502cb2e9c1/build_parquet.py)
keeps only the last learning sequence per card. That filter explains the
observed pattern: later learning restarts can remove old inherited events
from the export, splitting otherwise matching chronological sequences into
common blocks. This is a much stronger explanation for these gaps than random
rating edits. The filtered export cannot establish whether every missing
event still exists in its original raw collection.

### Verification, limits and next steps

All 43 selected review source SHA256s were checked against the complete audit.
Rebuilding canonical events from their Parquet files matched the cached arrays
exactly. Card/deck source SHA256s, the source manifest checksum and initial
Git/source-snapshot provenance are preserved in the private report. Publisher
assertions check the event-ownership and learning-restart interpretations.
The run's initial Git commit and dirty source snapshot appear in the public
JSON; a later implementation commit is not substituted for the run revision.

Current metadata is incomplete for the inherited cards: 14 users retain none
of the reference reviewed card IDs in their current cards table. The builder's
[join example](https://github.com/open-spaced-repetition/anki-revlogs-dataset-builder/blob/e29946556796443283bf9c8e9d21f4502cb2e9c1/process_dataset.py)
explicitly accounts for review logs surviving deleted cards. Metadata absence
therefore does not refute inherited review history.

Deck names, note text, package identities and import logs are absent. They
would be needed to identify the named deck and confirm distribution. Event
ownership and deck lineage can support proposed inherited-review labels.
Removing whole users would discard 200,511 unique reviews; no filtering has
been applied and no training benefit has been measured.

For this audit, use raw chronological reviews before feature processing sorts or
filters them. Account for deck and note structure, learning states, legitimate
scheduler ordering, and capped answer durations. Repeated order alone is
insufficient evidence of suspicious activity. In the original dataset, elapsed
times are per-card intervals. The timestamp variant below adds absolute timing.

The first deliverable is a ranked audit report with examples. No users have been
classified or excluded. Any later training filter needs a separately requested
matched quality/time comparison under the validation requirements in
[AGENT.md](../AGENT.md); its training benefit is unmeasured.

## DQ02: timestamped review identity and containment

### Verified timestamp semantics

The active dataset is `data/anki-revlogs-10k`, from `open-spaced-repetition/anki-revlogs-10k-id`. Its README records builder commit `e29946556796443283bf9c8e9d21f4502cb2e9c1` with `--raw-ids --show-time --emit-review-time`. The complete download is pinned to revision `93a7e8242690022d75943f67943901f81c556b0e`: 29,937 source files, 21,363,150,385 bytes and 727,738,650 reviews across all 10,000 users. Integrity checks covered all source sizes, all 29,934 Parquet SHA-256 hashes, all Parquet schemas and footer row counts. Cards metadata is absent for 66 users, as in the source inventory; all users have reviews and decks metadata. [Verification](../artifacts/data/dataset-inspection/anki-revlogs-10k-id/download_verification.json), [per-file sizes and checksums](../artifacts/data/dataset-inspection/anki-revlogs-10k-id/remote_files.json). Both the local copy and its NAS mirror were replaced on 2026-10-11 after full verification. The NAS read-back checked every source file and the download manifest against SHA-256; the original datasets are preserved as sibling `anki-revlogs-10k-original-20261011` folders. [Replacement record](../artifacts/data/dataset-inspection/anki-revlogs-10k-id/replacement.json), [NAS verification](../artifacts/data/dataset-inspection/anki-revlogs-10k-id/nas_verification.json), [five-user CPU loader smoke check](../artifacts/data/dataset-inspection/anki-revlogs-10k-id/loader_compatibility_full_download.json). The full manifest was unavailable during the earlier five-user probe. Complete file integrity does not establish the full dataset's duplicate rate or model quality.

The verified timestamp variant was subsequently promoted to the active
`data/anki-revlogs-10k` directory (also on the NAS), with the original dataset
preserved in a dated backup. The performance work below uses that active local
path. [Replacement record](../artifacts/data/dataset-inspection/anki-revlogs-10k-id/replacement.json).

Anki normally assigns the revlog ID from the answer timestamp in epoch
milliseconds. IDs are unique within a collection, not globally across users;
the storage code can adjust an ID on a collision.
[Anki manual](https://docs.ankiweb.net/manual/stats#manual-analysis),
[answer logging](https://github.com/ankitects/anki/blob/main/rslib/src/scheduler/answering/revlog.rs),
[collision handling](https://github.com/ankitects/anki/blob/main/rslib/src/storage/revlog/add.sql).

This variant writes `review_time = revlog.id - taken_millis` and preserves
`duration = taken_millis`. Consequently, recover the original event ID with
`revlog_id = review_time + duration`. This arithmetic is reversible even when
the recorded duration was capped: capping affects the estimated show time,
but not recovery of the stored ID.
[Pinned builder source](https://github.com/open-spaced-repetition/anki-revlogs-dataset-builder/blob/e29946556796443283bf9c8e9d21f4502cb2e9c1/build_parquet.py).

Use signed int64 values throughout. Compare event identity `(card_id, revlog_id)`
and verify the stored rating and duration. For strict event-set containment, use
the tuple `(card_id, revlog_id, rating, duration)`. Record identical identities
with conflicting payloads separately. Neither a timestamp nor a shared card ID
alone establishes a duplicated history.

Exclude `day_offset`, elapsed intervals, transformed `state`, and current
deck/note metadata from this key: they can depend on the export's origin,
retained predecessors, learning resets, or later collection edits. The builder
filters some raw events and retains only certain learning histories, so exact
containment proves a relationship between the **retained exported events**.
It does not recover all reviews in the original collections or establish that
two collection IDs belong to the same person.

### Exact containment algorithm

1. Freeze the input cohort and manifest. For each user's distinct event set,
   record its size, time bounds, duplicate rows and identity/payload conflicts.
   Select a few deterministic anchor events, for example the three lowest
   deterministic 64-bit event hashes. Keep the original tuples as anchors;
   hashes only select them. Keep empty histories separate.
2. Scan the histories again to index which users contain each selected anchor.
   Only anchors need postings; use compact user-ID bitmaps and bounded batches
   rather than a Python dictionary containing every event in the dataset.
3. For each nonempty history A, intersect the owner lists for all of A's anchors.
   Candidate supersets B must also have at least A's distinct event count and
   time bounds covering A's. Every exact superset contains every anchor, so this
   candidate step has **no false negatives for exact containment**, provided the
   input manifest and event-key semantics are consistent.
4. Verify candidates against all original event tuples, using timestamp binary
   searches followed by full-tuple checks (full-tuple searches at timestamp ties) and reusable disk caches. Anchor matches or hash matches alone
   never establish an edge. Count shared events and record both directional
   coverage values: `shared / size(A)` and `shared / size(B)`.
5. Collapse identical sets into equivalence groups. Add a directed edge
   `A -> B` only when `A` is a proper subset of `B`. These groups form a directed
   acyclic graph. The implementation retains all verified containment edges;
   transitive reduction is a possible future display option. Multiple supersets
   are allowed, including diverging snapshots.

The candidate step avoids exhaustive intersections of every pair of full
histories. Read cost requires at least two passes; verification cost depends on
candidate count and history size. A dense relationship graph can still have
quadratically many edges. The full-cohort runtime and memory measurements are recorded below.

The reusable pair API `is_history_subset(A, B)` uses vectorized binary searches
on canonical arrays in bounded batches, stops at the first missing event, and
takes `O(|A| log |B|)` time. The empty set is a subset in this API; empty
histories are recorded separately and omitted from the graph. Equality groups
use SHA-256 to shortlist candidates and exact tuple comparison before collapsing.

### Uninterrupted common blocks

Per the user's definition, a common block requires matching events at
**consecutive positions in both histories**. Matching reviews separated by
other reviews contribute to shared coverage, but cannot bridge a block.
Canonical histories contain distinct event tuples, sorted by recovered answer
ID, with the other key fields breaking ties. Input row order and redundant
copies of the same event do not define additional reviews. Every block range
uses zero-based, half-open indexes in that canonical sequence.

Candidate discovery selects the minimum event hash from every sliding window
of `L` reviews and stores each selected hash once per history. Any identical
block of at least `L` reviews contains an identical window; that window selects
the same hash in both histories. This has **no false negatives for exact blocks
of length at least L**, regardless of where they start. A linear-time
prefix/suffix minimum calculation generates the window minima, followed by
deduplication. Hash collisions add candidates and never establish a match.

Hash/user postings are sharded on disk. SQLite deduplicates candidate pairs,
then `compare_histories(A, B)` compares the original tuples and splits shared
position pairs wherever either history's index jumps. It reports all maximal
blocks at least `L`, their timestamps, shared review counts, and coverage of
both histories. This costs `O(min(|A|, |B|) log max(|A|, |B|))` per candidate.
The longest-block count includes runs shorter than the reporting minimum.
Full containment remains detectable below `L` and with interleaved extra reviews
because it has its own exact-anchor candidate path.

The default minimum is 20 reviews and can be changed. This block graph does not
enumerate pairs whose only overlap consists of isolated reviews or shorter
blocks. Such pairs require the separate overlap investigation below.

### Run the detector

From the repository root, with the timestamp variant downloaded:

```powershell
# Functional checks and a synthetic graph showing each relation type.
.\.venv\Scripts\python.exe scripts/check_review_relations.py

# Bounded audit of users 1–100.
.\.venv\Scripts\python.exe scripts/review_relations.py --data data/anki-revlogs-10k --limit-users 100 --min-segment 20

# Complete verified cohort.
.\.venv\Scripts\python.exe scripts/review_relations.py --data data/anki-revlogs-10k --min-segment 20
```

Equivalent recipes are `just check-review-relations` and
`just review-relations --data data/anki-revlogs-10k --min-segment 20`.
Use `--users 32,41` for selected users. The active path is now `data/anki-revlogs-10k`. Default `review_time`
interpretation is show time; `--time-kind answer` supports exports already
containing answer time. Explicit `revlog_id` or `id` columns are always used
directly. Missing absolute timestamps, invalid integers, and overflow fail
explicitly.

Each run uses a fresh artifact directory and records the frozen user/file
selection, SHA-256 of every selected source file, source stats, cache metadata,
and process-start provenance. It refuses changed inputs during the run or an
existing result directory. A snapshot taken during a download covers only the
selected files; it does not claim the incoming files were included.

Outputs include:

- `input_manifest.json`: inputs and per-user duplicate-row/payload counts.
- `relations.sqlite` and `relations.jsonl`: every verified relation and block.
- `nodes.json`: related groups and all their equivalent user IDs.
- `summary.json`: completed audit counts, configuration, timing, and provenance.
- `graph.html` and `graph.json`: offline D3 viewer and its embedded graph data.

The viewer groups equal histories, draws arrows from subset to superset, and
uses dashed links for partial histories with common blocks. User, relation,
block-length, and visible-group filters narrow the view; selecting a link shows
coverage and exact review ranges. D3 and its license are bundled locally. The
minimum coverage filter applies to the shared-review fraction for both users
by default, or either user when selected. It filters drawn links and the table;
it does not change the detector's complete audit. For example, a 5% threshold
with "Both users" hides a relation whose directional coverage is 5.2% / 3.4%,
while "Either user" retains it. Reset restores a 0% threshold and "Both users".
The
default viewer cap is 5,000 strongest edges and explicitly reports truncation;
the SQLite/JSONL outputs retain all edges. Increase `--graph-edge-limit` if needed.

Canonical caches are memory mapped and use 32 bytes per distinct event, plus
NumPy headers. Preparation and window selection still need working memory
proportional to the largest single user's history. `--index-memory-mib` bounds
per-shard index processing with headroom; it is not a whole-process RAM limit.
An oversized shard fails explicitly with instructions to increase `--partitions`
(a power of two) or the budget. No candidates are silently discarded. Cache
reuse still checks each source file's checksum. Dense related cohorts can
generate quadratically many candidates and edges.

### Implementation checks and 100-user evidence

The eight current functional check methods compare 100 seeded random history pairs and a
27-user random cohort against independent brute-force references. Fixtures
cover equality, nested containment, large size imbalance, partial common
blocks, interleaved supersets, histories below the minimum, empty histories,
changed payloads, timestamp recovery, 64-bit precision, multi-file users, and
cache invalidation. Extra cases check repeated timestamps, signed-int64 bounds,
and the candidate hash calculation against an independent integer reference.
Forcing all candidate hashes to collide still produces the
same exact graph. The checks also exercise the offline graph and explicit
viewer truncation. [Raw check results](../artifacts/data/data-quality/relation-checks.json).

The first real audit selected users **1–100**, with **5,226,500** distinct review
events, no redundant event rows, and no cache hits. It examined **one candidate
pair out of 4,950** possible pairs. Users **32 and 41** share **761 exact events**
(1.2636% and 0.8776% of their histories), including nine maximal blocks of at
least 20 reviews. The longest contains **145** consecutive reviews: user 32
range `[5379, 5524)` and user 41 range `[14346, 14491)`. There were no equal
histories or full-containment edges in this cohort. This is evidence of shared
exported history, not a classification of suspicious users.

Measured audit time was **6.69 seconds** on this workspace, including input
checksums, provenance capture, canonical preparation, candidate indexing, exact
verification, and the final source-stat check. HTML rendering and final summary
writing are outside that timing. It is a single bounded data audit; it does not
establish full-dataset throughput or model quality. No training was run.

Historical planning estimate, superseded by the measured full-cohort run below: the complete cohort has 727,738,650 reviews,
139.24 times the measured 100-user sample. Linear review-count extrapolation
gives **15.53 minutes**. Allow roughly **20–40 minutes** for a first local run
with the same minimum block length (20), assuming sparse candidate relations.
This is an estimate, not a full-cohort measurement or upper bound: the anchor
lookup work grows with both users and selected anchors, and large shared-history
clusters increase exact pair verification. The canonical cache alone would use
about 23.29 GB before deduplication, plus temporary indexes and results.

The original 100-user process recorded Git HEAD
`020e2fac1e62fe8e69c2d8daa36a81c881919a95`, a dirty working tree, and preserved
source snapshot `b63d6348c6cba56f61a0d8aa3a8045e4f937e6bc43451b86bd4bf6c763f92fb5`.
[Summary](../artifacts/data/data-quality/relations-100-users/summary.json),
[exact relation/block evidence](../artifacts/data/data-quality/relations-100-users/relations.jsonl),
[interactive graph](../artifacts/data/data-quality/relations-100-users/graph.html).
An [independent Python-tuple check](../artifacts/data/data-quality/relations-100-users/verify_source_pair.py)
also recovered the pair's keys directly from the original Parquet files and
verified all nine maximal blocks, shared count, longest length, and endpoint
timestamps. Its [raw result](../artifacts/data/data-quality/relations-100-users/source_verification.json)
records the separate verification and updated viewer-render provenance.

### DQ03: measured optimization rounds

Further rounds are in progress under the user's stop rule: continue while a
round reduces matched end-to-end audit time by more than 10%, with unchanged
canonical, node, and complete relation digests. Compare sequential controls and
trials on users 1–1000, then verify substantial gains on the complete cohort.
The first new trial (R05) indexes only the lowest-hash anchor, then checks the
other two anchors only for possible supersets. Its 1,000-user median was
16.25 seconds versus a sequential round-3 control of 15.79 seconds (three
repetitions each). Full-cohort times were 451.05 versus 494.40 seconds,
with identical canonical, node and relation digests. The full comparison was
confounded by competing CPU preparation workers in the control; it does not
establish a speedup. R05 is not retained.

R06 filters timestamp matches before fetching complete tuples and reuses a
contiguous timestamp column during exact pair verification. It retains
complete tuple verification and the same candidate-recall guarantees.

R07 restricts exact searches to overlapping timestamp bounds. R08 tests a native
Arrow timestamp hash join for large, comparable-sized histories; all fields
are verified afterwards, and repeated timestamps use the binary-search
fallback to avoid a Cartesian explosion. Both have passed the existing eight
functional checks; R08 also passed an independent 72,000-event join/payload and
timestamp-tie check. End-to-end gains are pending. A separate GPU training run
had four CPU workers active during the first new full-cohort control; that run
is preserved but cannot by itself establish a matched speedup.

An interleaved diagnostic on 140 real candidate pairs (seed 51273, three
repetitions, rotated execution order) returned identical exact results for
every pair. Median pair-comparison totals were 0.967 seconds for the original
verification path, 0.744 for R06, 0.696 for R07, and 2.029 for R08. This excludes
preparation, discovery, indexing, mapping and graph generation; it is not an
end-to-end gain. R08 is slower in this diagnostic and is not retained. R07's
three 1,000-user end-to-end trials took 26.30, 15.39 and 15.17 seconds;
the median is only 2.5% below the earlier control, with identical outputs.
It is not retained. Full-cohort verification and further indexing ideas remain
pending. These candidates are based on retained round 3 rather than the
rejected R05 anchor experiment. [Continuation records](data-quality/performance-continuation.json)
preserve reports and immutable sources; the performance report links the
historical measurements and the current retained implementation.

R09 (exact full-cohort outputs confirmed, speed gain provisional): reuse the event-hash scan for both anchor selection and block
minimizers, rather than reading and hashing every canonical event twice.
Preserve all three actual anchors and complete minimizer postings, then verify
unchanged candidate pairs and exact outputs. The eight independent functional
checks pass, including forced hash collisions and empty histories. End-to-end
three-repeat 1,000-user median is 15.59 seconds versus 18.20 seconds for its
preceding control (14.3% less elapsed time). Canonical, node and complete
relation digests agree. Its subset stage falls from a 4.07-second median to
1.32 seconds; common-block indexing includes both shared hash computation and
anchor selection. System work remains uncontrolled, so a following control and
full-cohort trials are needed before promotion. The following control's median
was 18.26 seconds, also yielding more than 10% improvement (14.6%). All nine
control/trial outputs have identical complete candidate rows and flags, in
addition to canonical, node and relation digests. The full-cohort control and
R09 trial ran sequentially from the same existing canonical cache. Their
phase order differs because R09 obtains anchors during block-index creation;
this is part of its implementation rather than a discarded timing cost.

The new full-cohort control completed in **496.36 seconds (8 minutes 16
seconds)** using 10,000 canonical-cache hits. Its stages were 81.36 seconds
for input checksums/preparation, 172.47 for subset candidates, 79.63 for common
blocks, 118.58 for exact verification and 0.73 for graph generation (plus
other audit overhead). Complete candidate flags and all three output digests
match the original full audit. The immediately following R09 trial completed
in **446.61 seconds (7 minutes 27 seconds)**: preparation 73.52 seconds, common
blocks plus shared anchor selection 112.24, subset candidate membership 98.80,
verification 117.83, and graph generation 0.79 (plus other audit overhead).
It used 10,000 cache hits and 394.1 MiB sampled peak process RSS. Complete
candidate rows/flags, canonical identities, nodes and relations are identical.
The **10.02%** elapsed reduction is barely above the requested cutoff, and
preparation was also 7.83 seconds faster. This single pair is provisional;
R09 is not promoted yet. R10/R11 full trials and a following R09 control are
next. These timings do not replace the earlier fresh-cache measurements.
The sequential follow-up queue has now started the R10 native-anchor full
trial, with R11 verification and an R09 control queued behind it; they share
the same canonical cache and do not overlap one another.

Archived R05–R08 trial implementation commit:
[a19266cfff7d83efb45750691cce2b50bd6b337c](https://github.com/JSchoreels/anki-rwkv/commit/a19266cfff7d83efb45750691cce2b50bd6b337c).
This is separate from their measured process HEADs and dirty source snapshots.
Archived R09/R10 trial implementation commit:
[25179f4bce9efa7b61735da626f6fd86571191f5](https://github.com/JSchoreels/anki-rwkv/commit/25179f4bce9efa7b61735da626f6fd86571191f5).
Their 1,000-user measurements started at full HEAD
`a19266cfff7d83efb45750691cce2b50bd6b337c` with a dirty workspace; the reports
preserve exact per-process source archives and immutable implementation hashes.
The later archive commit does not replace those measured revisions.

R10 (exact full-cohort outputs confirmed, incremental speed below 10%): use a single-threaded native Arrow hash join on all four exact
event fields to locate global anchors in each history. Anchors and canonical
histories are distinct full tuples, so there is no timestamp-tie cross product.
Preserve the three-anchor intersections and complete verification. Its benefit
and memory cost on the full cohort are unmeasured; this differs from R08's pair
timestamp join. The 1,000-user median was 17.00 seconds versus R09's 15.59,
with identical outputs. Sampled peak process RSS reached 343.6 MiB versus
254.2 MiB for R09. It is not retained; full-cohort anchor lookup remains a
possible separate diagnostic, without an established end-to-end gain.
The full trial completed in **425.51 seconds (7 minutes 6 seconds)** with
identical complete candidate flags and exact outputs. Its subset-membership
stage took 63.85 seconds versus R09's 98.80, but whole-audit time was only
4.72% lower than R09's preceding full trial. Sampled peak process RSS was
451.7 MiB. Four unrelated CPU workers started at 14:48:44 local time,
about 14 seconds into this trial, and remained active when it ended; disclose
that load difference before interpreting either the incremental result or
the 14.27% reduction versus the earlier round-3 control. It is not promoted
yet. R11 and the following R09 control results are recorded below.

R11 (exact full-cohort outputs confirmed, not retained): combine R09's shared hash scan with R07's timestamp-bound
restriction and reusable timestamp column for pair verification. The isolated
R07 diagnostic improves large real candidate pairs, but the earlier 1,000-user
end-to-end screen did not exceed 10%. Measure the combination against R09 on
the full cohort rather than projecting a combined gain from separate tests.
The combination passes the eight independent functional checks, including
random-cohort candidate recall and forced hash collisions. Its preserved
implementation SHA-256 is
`c7611386a787b7da47cbb13b780c80a5eca3cefb961ab40f2add36f1487b3ad6`.
The full trial took **471.68 seconds**, with unchanged complete candidate
flags and exact outputs. Exact verification was 117.30 seconds versus R09's
117.83 (about 0.5% less), despite the promising pair diagnostic. The small
sample did not predict the full workload. Preparation was 82.50 seconds,
common blocks 112.01, subset candidates 102.07 and graph generation 0.82,
plus other audit overhead. Four unrelated CPU workers remained active.
R11 is not retained. The following control completed in **417.46 seconds**, with
identical outputs and candidate flags. Its preparation was 84.78 seconds,
common blocks 103.05, subset membership 91.79 and verification 100.43.
The unchanged R09 implementation is faster than R10's 425.51-second trial in
this later observation; neither R10 nor R11 establishes a robust incremental
gain above 10%. The CPU preparation workers had disappeared by the post-queue
process inventory. Preserve this drift rather than averaging unlike load
conditions into a claimed algorithm speedup.
Archived R11 trial implementation commit:
[ebdfc083d9518ae3db750693ab58dcd2beecf34a](https://github.com/JSchoreels/anki-rwkv/commit/ebdfc083d9518ae3db750693ab58dcd2beecf34a).
The test report and later full benchmark retain their own measured process
HEADs, dirty-workspace source snapshots and implementation hashes.

R12 (correctness checked, timing pending): use native full-tuple anchor lookup
only when there are at least 12,000 global anchors. Below that, retain direct
exact lookup to avoid the native join's observed small-cohort overhead. This
crossover is a heuristic, not a measured optimum. The initially proposed
combination with R11 verification is deferred after R11's full trial showed
no material verification gain. Its untested prototype is preserved separately;
R12's current source retains the original pair verifier.
Both the default branch and forced native lookup pass the eight independent
checks, including brute-force cohort comparisons and forced hash collisions.

R13 (retained after its round; included in R14; correctness and full bracketing comparisons passed): process two histories at a time during hash/minimizer creation
and two candidate pairs at a time during verification, using bounded ordered
thread queues. Keep owner-ordered shard writes and sorted relation output in
the main thread; workers read immutable arrays and do not access SQLite.
Measure the memory increase and complete elapsed time. Never overlap separate
benchmark processes, and preserve complete candidate flags and output digests.
For its benchmark, distinguish summed concurrent function-call durations from
phase elapsed time; use synchronized counters and an ordered-map phase timer.
Complete end-to-end time remains the acceptance metric.
The default and forced-native configurations both pass the eight independent
checks. The updated benchmark runner synchronizes concurrent timing sums and
records ordered-map phase elapsed separately. Sequential before/trial/after
controls on users 1–1000 (three repetitions each), followed by the same order
on all 10,000 users, are now queued from the same corresponding canonical
caches. Only the trial uses two indexing/verification workers.
The completed 1,000-user medians are **13.36 seconds** before, **11.94 seconds**
for R13, and **13.32 seconds** after (three repetitions each): a **10.34%**
reduction against the faster control median. Every complete candidate row/flag,
canonical digest, node digest and relation digest agrees across all nine runs.
R13's common-block stage median is 5.12 seconds versus 6.17 before and 6.23
after. Parallel pair-call time sums are not the pair phase wall time; the latter
is recorded as `verify_pair_phase_elapsed`. The completed full-cohort
before/trial/after measurements are recorded below.
Archived R12/R13 implementations and synchronized benchmark instrumentation:
[67b3df0003459ede4a21ec2e507d7c955c999d11](https://github.com/JSchoreels/anki-rwkv/commit/67b3df0003459ede4a21ec2e507d7c955c999d11).
This later archive commit is separate from the measured initial HEADs and
dirty-workspace snapshots in each report. Unmeasured combined-verifier
prototypes remain archived with explicit `unmeasured` names.

The first full-cohort R12 control completed in **410.72 seconds**. R13's
following full trial completed in **317.00 seconds (5 minutes 17 seconds)**,
an observed **22.82% reduction**. All complete candidate rows/flags and the
canonical, node and relation digests agree. Both used 10,000 canonical-cache
hits. Sampled process peak RSS was 452.6 versus 452.9 MiB. R13 stages included
84.40 seconds of preparation, 75.50 for common blocks (62.08 for ordered
index creation/writing), 65.71 for subset membership and **87.43 seconds**
for the complete ordered verification phase, including main-thread result
emission. Its concurrent pair-call duration sum is 108.15 seconds and must
not be read as phase elapsed. Promotion waited for the bracketing comparison.
The following control
completed in **401.60 seconds**, confirming a **21.07% reduction** against the
faster full control. All complete candidate flags and actual output-file
digests agree across the three full runs. R13 became the default detector;
the graph at that stage retained all 14,898 derived relations and showed the 317.00
second measurement with explicit canonical-cache reuse and integrity-check
scope. The preserved and production detector SHA-256 is
`753c93b6e5f2f74b983e3b48eb958775698ae5c7e747216047edb75366b86a68`.
Production promotion and updated viewer implementation commit:
[f81dfd120a8a3de4435669235b394339108ab651](https://github.com/JSchoreels/anki-rwkv/commit/f81dfd120a8a3de4435669235b394339108ab651).
This later delivery commit is separate from the preserved experiment revisions.

R14 (retained; stopped below updated 20% threshold): use the same bounded two-worker ordered queue for history
preparation and source checksums. R13's full trial still spends 84.40 seconds
there. Preserve complete checksum/stamp checks, sorted user ordering and
atomic per-history cache writes; do not substitute metadata-only integrity
checks. Measure the whole audit against R13 before deciding on the gain. Both
default and forced-native configurations pass the eight independent checks.
The completed 1,000-user screen has median **10.28 seconds**, versus R13
controls **10.93 / 11.39 seconds** (three repetitions each), a **5.89%**
reduction against the faster control. Recomputed canonical manifests,
actual node/relation files and every candidate row/flag agree across all nine
runs. Full-cohort controls and trial ran sequentially on the same
cache, with all source checksums preserved. Concurrent GPU training and its
CPU workers remain external timing influences; the initial control repetition
was 21.42 seconds, followed by 10.93 / 10.54 seconds. Use the recorded median,
not that outlier. Retention waited for both full controls.
[Screen reports and parity evidence](data-quality/performance-continuation.json).
The full R13 preceding control completed in **308.58 seconds** (83.27 seconds
preparation, 68.94 common-block candidates, 61.97 subset candidates and 90.43
ordered verification). Complete candidate rows/flags and actual output files
also match the previously retained R13 full trial. Before the R14 full trial and
following control finished, this preceding control alone implied a 277.72
second upper bound for clearing the original 10% threshold, before considering the following control.
The R14 full trial completed in **270.77 seconds**, **12.25%** below that
preceding control. Preparation phase wall time is 48.98 seconds; overlapping
`prepare_history` call durations sum to 91.59 seconds and are not phase elapsed.
Common-block candidates take 71.67 seconds, subset candidates 55.31 and ordered
verification 90.68. The following R13 control completed in **284.65 seconds**,
so the final observed reduction is **4.88%** against the faster control. Controls
varied by **7.75%**; the observed elapsed difference is not a precise independent
speedup estimate. Preparation phase wall time was 48.98 seconds versus 83.27 /
88.63 seconds in the controls; other stages varied with system conditions.
All complete candidate rows/flags, canonical manifest digests and recomputed
node/relation file digests agree across all three full runs. Both versions
produce **1,685 related groups, 18 strict subsets and 14,880 common-block links**.
R14 is retained as the faster observed, exact implementation; sampled peak
process RSS was **413.1 MiB**. Its production and archived SHA-256 is
`91d0e736932552e821323628b5470bb471bb92ecc5d5565852d954a564d40629`.
The final viewer publishes the 270.77-second measurement, keeps all 14,898 links
and coverage controls, and explicitly labels canonical-cache reuse plus source
checksums and graph generation. No fresh-cache R14 full-cohort timing is claimed.
The production entry point also passed all eight independent checks after
promotion; [final check report](data-quality/benchmarks/final-production-checks.json).
Final production promotion and viewer implementation commit:
[634d3542e14e9923629cdc2b4d555178ca0f7bd3](https://github.com/JSchoreels/anki-rwkv/commit/634d3542e14e9923629cdc2b4d555178ca0f7bd3).
This delivery commit is separate from the recorded experiment initial revisions
and preserved source snapshots; its detector bytes match the measured R14 copy.

R15 (not pursued under the updated 20% stopping threshold): move hash-shard partition sorting
and packed posting allocation into the existing two index workers. Allocate one
posting array per history instead of one per occupied shard; consume slices on
the main writer in the same ascending-owner order. Allow four bounded pending
results while retaining only two active workers, to overlap worker preparation
with main-thread writes. Preserve the complete postings, SQLite ownership and
shard read limit. Measure full elapsed time and peak RSS against bracketing R14
controls; the index phase remains about 60 seconds in the current full trial.
Do not project a full-audit gain from that phase cost.
The user changed the per-round stopping threshold from 10% to **20%** while
R14's following control was running. R14's gain against the faster bracketing
control cannot exceed its 12.25% gain against the preceding control, so this
round already fell below the updated stopping threshold. The following control
confirmed the complete output parity and remained slower than the trial. Further
rounds were stopped. R15 remains an unmeasured idea; it was not implemented or
benchmarked. The stopping threshold governs further iteration, not whether a
smaller, exact observed improvement may be retained.

The previously retained round-3 implementation audited **all 10,000 users and 727,738,650 reviews
in 417.67 seconds (6 minutes 58 seconds)**, including graph generation, from an
empty canonical cache. Sampled peak process RSS was **656.5 MiB**; memory-mapped
file pages in the OS cache are outside that figure. The on-disk canonical cache
occupies approximately **23.29 GB**, plus temporary postings and audit outputs.
No training or data filtering was run.

Matched users 1–1000 contain 71,400,715 reviews. Each cache-hit variant ran three
times sequentially, with the same canonical cache and settings: 20-review block
minimum, three anchors, 256 posting partitions, and a 256 MiB shard-processing
budget. Medians and observed ranges include the complete detector and graph
writing, but exclude benchmark setup, initial source snapshot capture, and
subsequent result hashing. OS file caches and other system work were uncontrolled.
These are measurements on this computer, not a full-dataset baseline speedup.

| Variant | Change | Median seconds | Observed range | Baseline / variant |
|---|---|---:|---:|---:|
| Baseline | Full-tuple searches and sorts, general posting groups | 31.27 | 25.03–31.76 | 1.00× |
| Round 1 | Search signed-int64 answer timestamps, then check all fields; full-tuple fallback at ties | 23.90 | 22.28–24.29 | 1.31× |
| Round 2 | Sort full tuples only at timestamp ties; discard adjacent repeated window minima before final deduplication | 19.62 | 18.93–20.45 | 1.59× |
| Round 3, retained | Reuse hash scratch buffers; stable integer posting sort; skip singleton groups and batch two-owner pairs | 12.42 | 12.31–12.44 | **2.52×** |
| Round 4, experimental | 4 MiB timestamp bucket filter for anchor lookup | 14.15 | 13.37–22.80 | 2.21× |

Separate single runs on users 1–1000 with empty canonical caches took **54.64
seconds baseline** and **23.80 seconds round 3**, a measured **2.30×** difference.
The original baseline was not run over all 10,000 users.

The fourth experiment initially slowed the 1,000-user case, then used an
adaptive threshold of 2,048 users to preserve direct lookup on small cohorts.
Its full run took **468.20 seconds (7 minutes 48 seconds)**. Anchor discovery
fell from 133.04 to 104.76 seconds, but unchanged preparation, block indexing,
and verification phases also slowed. Its end-to-end benefit is **inconclusive**;
round 3 remains the default, and the trial source and results are preserved.

| Full-cohort stage | Retained round 3 seconds | Experimental round 4 seconds |
|---|---:|---:|
| Canonical preparation, input checksums and cache creation | 114.78 | 135.35 |
| Equality grouping | 0.05 | 0.05 |
| Subset candidates | 133.04 | 104.76 |
| Common-block candidates | 55.69 | 74.70 |
| Exact pair verification | 85.62 | 111.99 |
| Graph generation | 0.54 | 0.70 |
| Complete detector, including other discovery/report overhead | **417.67** | **468.20** |

Both full-cohort runs generated identical canonical-event, node, and relation
digests. All 1,000-user trials also agree on those three outputs. The eight
functional checks pass, including brute-force comparisons, forced hash
collisions, timestamp ties, and signed-int64 boundary cases. The full-cohort
graph has **9,996 distinct history groups**, **two equality groups**, **18 strict
subset edges**, **14,880 common-block edges**, and **1,685 related groups**.
Only **25,109 candidate pairs** were verified, from 49,955,010 possible group
pairs; 69,300,344 minimizer postings were indexed. Equality groups contain users
449/2066/6812/7872 and 8590/9576. These are exported-history relationships;
the results do not establish account ownership or suspicious behavior.

The [published D3 viewer](data-quality/index.html) embeds **all 14,898 computed
relations**, with shared counts, directional coverage, and longest-block
lengths. Review timestamps and detailed block ranges stay in the local audit,
in accordance with the dataset's restriction on public data redistribution.
The local full-evidence viewer retains its explicit 5,000-edge display cap;
its JSONL and SQLite reports contain every edge. The published graph can be
viewed from another computer through this
[GitHub Pages viewer](https://jschoreels.github.io/anki-rwkv/docs/data-quality/).
GitHub Pages is enabled; subsequent result commits update this view after deployment.

[Comparison and provenance](data-quality/performance.json),
[individual benchmark reports](data-quality/benchmarks),
[immutable detector implementations](data-quality/implementations), and
[functional check report](data-quality/checks.json) are committed research
results. Raw logs, complete review-range evidence, and complete workspace source
archives remain under ignored `artifacts/data/data-quality/relations-performance`
and `artifacts/sources/experiment-sources` in this workspace. The initial measured processes
recorded full Git HEAD **020e2fac1e62fe8e69c2d8daa36a81c881919a95** and a dirty
working tree; this later implementation commit is separate from that tested
revision. The retained detector SHA-256 is
**4427c42f6821f7739d43e7231fe8b25c6f0403cbe1b878dd96c6ad929c1a5287**.
The full run's preserved workspace snapshot is
**8de576ecbd5d50230a0dab5b192302f7f0e51078d38f19b067b4d65d7eaed4e3**.
Its recorded environment was Python 3.12.14, NumPy 2.5.4, PyArrow 26.0.0,
eight physical / sixteen logical CPU cores, and approximately 31.1 GiB RAM.

Implementation commit: [ef1d345c3d6b7db02e70e5b695b8db8193a62b4c](https://github.com/JSchoreels/anki-rwkv/commit/ef1d345c3d6b7db02e70e5b695b8db8193a62b4c)
contains DQ02/DQ03, the retained round-3 detector, archived trial implementations,
benchmark records, and the public D3 graph. The committed detector's SHA-256
matches the preserved full-run implementation. This commit records the code
after measurement; the earlier experiment HEAD and dirty source snapshots above
remain the identities of the measured runs.

To reproduce the measurements or publish a later completed audit:

```powershell
# Three sequential cache-hit trials on users 1–1000.
.\.venv\Scripts\python.exe scripts/benchmark_review_relations.py --label round3-repeat --repeats 3 --limit-users 1000

# A full audit with a fresh canonical cache (do not reuse an existing path).
.\.venv\Scripts\python.exe scripts/benchmark_review_relations.py --label full-repeat --limit-users 10000 --cache artifacts/data/data-quality/fresh-full-cache

# Aggregate research-results viewer for publication; exact evidence stays local.
.\.venv\Scripts\python.exe scripts/publish_review_relations.py --audit artifacts/data/data-quality/relations-performance/optimized-full-cold-1379b1/repeat-01 --benchmark artifacts/data/data-quality/relations-performance/optimized-full-cold-1379b1/benchmark.json
```

### Partial overlap and edited histories

Keep partial and near-containment relations separate from strict subset edges.
An ordinary Jaccard similarity cutoff can miss exact subsets: a 10,000-event
history inside a 100,000-event history has containment 1.0 but Jaccard 0.1.
Likewise, fixed anchors can miss approximate subsets when an anchor was deleted
or edited; the exact-containment guarantee does not extend to these cases.

For a complete exact-overlap graph, an event-to-users inverted index can count
shared events for every owner pair, using external sorting/partitioning for
the full dataset. For approximate candidate discovery at lower cost, investigate
containment-aware sketches or size buckets and disclose their recall limits.
Verify discovered overlaps against original tuples and store shared event/card
counts, both coverage fractions, matched time spans and payload conflicts.

Use confirmed overlap groups to inform train/test grouping before interpreting
model generalization. Diverging histories can each contain unique reviews;
selecting one largest history per connected component can discard those reviews.
Filtering rules remain a separate decision and require measured training impact.

### Bounded probe evidence

On 2026-10-11, the probe inspected all five complete review files available at
the initial inspection: users 1, 17, 1710, 1711 and 1712. Their 224,712 rows had
no identical rows within a user, no identity/payload conflicts, and no shared
card IDs or strict review events across users. This small, unrepresentative
snapshot does not establish the duplicate rate of the full dataset.

Seven synthetic histories in the earlier probe exercise equality, strict and very unequal-size
containment, partial overlap, empty histories and conflicting ratings. Exact
anchor verification agrees with brute-force containment. This is a prototype
check; the implementation and subsequent functional checks above supersede its
prototype algorithm. It was not a model-quality comparison.

[Probe source](../artifacts/data/data-quality/timestamp-overlap-probe/probe.py) and
[raw results](../artifacts/data/data-quality/timestamp-overlap-probe/results.json)
retain input checksums, source provenance and every pair's counts. No training
data was modified or excluded.
