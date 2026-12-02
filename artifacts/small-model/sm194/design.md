# obezag's creation-time inputs (SM194) and the DQ07 scoring check: design

Written Wed 2026-12-02 about 16:45, before any GPU ticket and before any score of the new models (only the data join check, the scale statistics and the CPU proofs ran first). Branch `sm194` (from `origin/sm193`, `7345981b`), worktree `C:/Users/jonat/workspace/wt/sm194`. Run tree: `C:/Users/jonat/workspace/wt/sm194-run`, branch `sm194-run` = the free inputs screen's (SM193) run tree `4ff6dd6e` plus one commit `1ad7cd22` (three files: `rwkv/extra_inputs.py`, `rwkv/data_processing.py`, `scripts/sm189_train.py`). SM189's run tree `wt/sm189-run` and SM193's `wt/sm193-run` are not touched. Track: small model, input screen. No model is shipped from this screen.

## Question

obezag (Anki RWKV Discord, RWKV4Anki v2o, `docs/OBEZAG_V2O_TRACKING.md`) reports gains from inputs built on card and note creation times. His IDs are kept exactly as he wrote them:

- **v2-xab**: the delay from card creation to the first review. -0.025% overall, about -1% on first reviews of cards created less than 1 hour earlier.
- **v2-xabd**: a rebuilt sibling-index flag (creation order, sibling count, trust flag). -0.019% overall, -0.078% on multi-card notes.
- **v2-xabdf**: batch and premade-deck flags (note creation times about 1 ms apart; card versus deck creation versus first review). -0.025% overall, -0.8% on early reviews.

Question: **does either input group make six-layer Tiny Instant-Only with session inputs (SM183) better by at least 0.02% (the free-change bar), when it is retrained with the same recipe and seed as the write-back screen's control (SM189)?** Part A also answers the data-quality question DQ07 by scoring only.

## Data: how the "-id" export joins (checked before this design, `sm194_join.py`, `join-check.json`)

The training pipeline reads `data/anki-revlogs-10k-original-20261011` (the original export, pinned since DQ04). The active folder `data/anki-revlogs-10k` is the "-id" export (revision `93a7e824...`), whose ids are the original Anki ids (creation times in epoch ms). The session inputs (SM179) already read its `review_time` column, aligned by the parquet row index.

The check ran on **all 10,000 users** (727,738,650 revlog rows, 208,432,491 cards) and found **0 users with a problem**:

- **Revlogs.** Both exports have the same number of rows and the same set of parquet row indices for every user. For 5,804 users the -id rows are stored in another order, so the join is by the row index, as the session inputs already do it. Rating, state and duration are identical on every row. The (training card id, -id card id) pairs are one to one for every user.
- **Derived columns differ, by design.** The -id export recomputes `day_offset` (18,621 rows differ), `elapsed_days` (31,748) and `elapsed_seconds` (540,049,276) from show times. We keep the training export's columns unchanged and take only the ids from the -id export.
- **Cards and decks tables.** Same length, row i is the same card in both (checked through the revlog bijection for every reviewed card), and the note and deck pairs are one to one. The deleted cards (revlog cards missing from the cards table) are the same set in both: 32,677,365 cards with 194,881,200 reviews (26.8% of all reviews).
- **Creation order.** For every user, the training export's factorised card id is the creation-order rank of the -id card id. So the deleted-card transform's "nearest card id" means "nearest in creation time" in both.
- **Ids that are not creation times.** 99.4% of card ids, 99.6% of note ids and 91.2% of deck ids fall in 2006-2025 (the Default deck has id 1). 111,114 cards (0.12% of reviewed cards with a valid id) have a first show earlier than their id.

The join is exact, so the screen goes ahead.

## Arms

Every arm is SM189's control command, unchanged: `scripts/sm189_train.py --arm ctl`, seed 2025, base `sm183-io-ses-p2` (sha256 8756f467...), `SM179_INPUTS=session`, 5,000 gate users, phase A on 500 users, at most 81,920 reviews per user, `--workers 6 --memory-fraction 0.8 --log-every 100`. The only difference is `SM194_INPUTS`. It adds input columns after the six session columns (input indices 30 onwards), and the card, note, deck and preset codes and the calendar move along. The trainer gives the base model zero weights on the new columns, so at step 0 each arm is exactly the base model (proof C4). The new weights belong to the first input layer (`features2card.0`, the trunk group): frozen in phase A, trained in phase B at the trunk learning rate, as in the free inputs screen (SM193).

| tag | model | inputs | trained |
|---|---|---|---|
| `b-ctl` | six-layer Tiny Instant-Only with session inputs (SM183), retrained by the write-back screen's control recipe, seed 2025 (SM189) | session | SM189 (12-01), reused read-only |
| `b-create` | the same with creation-time inputs (SM194, obezag's v2-xab and the batch part of v2-xabdf) | session + 4 columns | here |
| `b-sib` | the same with sibling inputs (SM194, obezag's v2-xabd) | session + 3 columns | here |

Matching: with the flags off, the new run tree gives SM189's batches bit for bit (proof C1), so both arms train on b-ctl's 5,500 users in b-ctl's order (222,527,100 reviews), and SM189's b-ctl rows are the matched control (GPU smoke G3 rescoring).

### Why two arms, split this way

The three IDs touch two different mechanisms. v2-xab and v2-xabdf are about how and when a card came into the collection (studied right after it was added, or imported long ago, or created in a batch); obezag's gains for both sit on first and early reviews. v2-xabd is about the other cards of the same note. Bundling all three would leave a NO GO uninterpretable and a GO unattributable; three arms would cost about 1.5 more GPU hours for an input (the batch flag) whose own effect obezag measured together with the premade flag. So: one arm for creation and batch, one arm for siblings. Both are free (below), so they have the same bar.

### What "at show time" means here

For review k of card c, shown at `show(k)` (the session inputs' show time): the arm reads the card's creation time (its -id card id), the card's first show (`<= show(k)`), and, from the cards table snapshot, only cards and notes whose creation time is `<= show(k)`. Nothing from review k's answer or any later review enters (proof C2), and cutting the snapshot tables to creation times `<= show(k)` changes no value (proof C2, second half).

### Arm C, creation-time inputs (`SM194_INPUTS=create`, 4 columns)

- `sm194_first_delay`: `ln(1 + max(0, first show of the card - card creation) / 1 s)`, z-scored. This is obezag's v2-xab, the same value on every review of the card. It is 0 (the mean) when the card id is not a creation time at show(k), that is before 2006 or after show(k).
- `sm194_card_bad`: 1 in that case, else 0. On 200 training users: 3.1% of existing-card reviews, 0.4% of deleted-card reviews.
- `sm194_batch_gap`: `ln(1 + ms between the card's note and the nearest other note created <= show(k))`, z-scored; 0 when there is none.
- `sm194_batch`: 1 when that gap is at most 10 ms (notes created in one batch, by an import or a generator; obezag's "about 1 ms apart"), else 0. On 200 training users: 23% of existing-card reviews.

**No deck input (the premade-deck part of v2-xabdf is left out).** The dataset's deck is the card's final deck. On 200 training users its creation time is after the review for 16% of existing-card reviews (the card was moved later into a newer deck) and 86% of deleted-card reviews (the deleted-card transform's neighbour deck). A deck creation time, a "card older than its deck" flag or a "deck not created yet" flag would therefore carry later moves and deletions into the inputs. The first version of this arm had them; the statistics showed the leak (deck flag 16% versus 86%) and they were removed before any training.

### Arm S, sibling inputs (`SM194_INPUTS=sib`, 3 columns)

From the cards table, the note's cards created `<= show(k)` (the card itself always counts):

- `sm194_sib_n`: `ln(number of those cards)`, z-scored. 28.5% of existing-card reviews are on multi-card notes.
- `sm194_sib_rank`: `ln(1 + number of those cards created before this card)`, z-scored: the creation order.
- `sm194_sib_trust`: 1 when all of those cards were created within 1 s of each other (one creation event, so the creation rank is the template order), else 0. 1 for a one-card note. 94.7% of existing-card reviews.

### Deleted cards

Deleted cards have no note in the data. Each is its own note created at its card id, as the loader's placeholder already gives each deleted card its own note: one card, rank 0, trust 1, and its card id is its note id for the batch gap. Their card creation time is known (the -id revlog keeps it). The remaining difference between deleted and existing cards (batch flag 43% versus 23%, partly because the siblings of a deleted multi-card note become separate one-card notes 1 ms apart) is guarded by the rule's existing-cards condition below.

Scale constants are the mean and standard deviation of each transformed value where it exists, from the first 200 users of the trainer's seed-2025 shuffle of the gate training pool (training users only), with each user's first 81,920 rows (`sm194_stats.py`, `stats-sm194.json`). They were written into the run tree before any training.

### Parameter count

Each new column adds `features_fc_dim` (128) weights to `features2card.0`: +512 for arm C, +384 for arm S, over 185,825.

## Which bar applies (fork evidence, `C:/Users/jonat/workspace/anki` `origin/main` `554d04a4f`, read only)

Both arms are **free: 0.02% bar** (decision D-1202-01, kept by the seed-noise check (SM191): seed noise 0.0075%). No input needs a stored byte per card:

- The fork's review input row already carries `card_id`, `note_id` and `deck_id` at show time (`rslib/src/scheduler/rwkv.rs` 514-518), and Anki assigns ids from the creation clock (`rslib/src/storage/card/mod.rs` `add_card`: `TimestampMillis::now()`). The fork already reads the card id as a creation time for an option (`rwkv.rs` 159 and 578-580, `first_review_elapsed_from_card_creation`).
- **Arm C.** On the card's first review the delay is `now - card_id`, computed live. On later reviews it is the card's first revlog time minus the card id: one indexed query (`ix_revlog_cid`, `rslib/src/storage/schema11.sql` 76), the same kind of lookup as the fork's existing latest-row fallback. The batch gap is two lookups of the neighbouring note ids on the notes table's primary key. Condition: if the fork stored the delay instead of querying it, that would be about 1-2 bytes per card and the arm would become costed (0.05%), so the report also says whether arm C passes 0.05%.
- **Arm S.** The note's cards come from one indexed query (`ix_cards_nid`, `schema11.sql` 72; `all_cards_of_note` in `rslib/src/storage/card/mod.rs` 757). Count, rank and the 1-second check follow from their ids.
- Compute: one or two indexed lookups per shown card and a few multiply-adds per new weight; negligible next to the model.

## Part A: the DQ07 check (scoring only)

**What the code does (checked on 732-set users 4, 5 and 31 before this design).** The deleted cards' placeholder note is `ID_PLACEHOLDER + card id`, computed in the float64 note column (`get_rwkv_data`), so it is rounded to steps of 64: the deleted cards fall into groups of up to 64 consecutive card ids (user 4: 362 deleted cards in 19 note groups). The note **streams** are built from these float64 values (`create_sample` -> `_module_group_locations`), so each group has its own stream. The int32 cast of `RWKVSample.ids` (`rwkv/data_processing.py` 498-503 in SM189's run tree) then maps every group to one value, so all of a user's deleted-card notes share one **id code** (user 4: 1,733 note streams, 1,715 distinct note ids). SM189's own training (the same loader) had the same collision; the base lineage's state-carry training used int64 ids (distinct codes per group).

**Two scorings of SM189's b-ctl on the 732 set at REF** (the same scorer flags as SM189; no training):

- `b-ctl-ids64` (`SM194_IDS64=codes`): int64 ids in the samples, so each float64 note group gets its own code, as the state-carry training gave them. The streams are unchanged. Because the code draw iterates over the set of ids, every code is redrawn too; the ID-leak audit (SM192) measured a full redraw on the 732 set at about -0.001%.
- `b-ctl-notes64` (`SM194_IDS64=notes`): also the placeholder note computed exactly in int64, so every deleted card has its own note stream and code (what the loader's comment intends: "fill them with a unique value individually").

Read-out (report only, compared with SM189's b-ctl rows): the change on all reviews, on existing cards and on deleted cards, with the paired bootstrap 95% CI. A change of at least -0.02% with the CI below 0 is reported as a fix for the scorer. The fork cannot have this collision: every card the app scores has a real note, and the fork keeps ids as `i64` (`rslib/src/rwkv/engine.rs` 1799-1802). Nothing in the fork is changed.

## Evaluation (as SM189 scored b-ctl)

Each arm is scored on three read-outs, with the scorer run from `wt/sm194-run` and its `SM194_INPUTS`:

- the 732 set at REF (`w8+s8hx8`, dumps with `--dump-scope all`);
- the decisive users (`users-decisive.json`, SM189's copy, sha256 3edad607...) at REF, with dumps;
- the 732 set at T24 (`w8+lr2.16.4q8x8`, the shipped format).

The scorer flags, users, pools and memory cap are SM189's (`sm194_report.py verify` checks the launcher strings against SM189's launcher). Every scoring keeps `--split-existing`, so each row also has the existing-card and deleted-card metrics.

## Rule (pre-registered; `sm194_report.py`)

Each arm is compared with `b-ctl`. The statistic is the instant LogLoss change in %: 100 x (sum of the arm's log-losses / sum of the control's log-losses - 1), over the users that both models scored with finite rows and the same number of answers (SM189's statistic). The confidence interval is a paired user bootstrap 95% CI (2,000 draws, `numpy.random.default_rng(0)`). Minimum users: 720 on the 732 set and 743 on the decisive users. Fewer users, or any non-finite row, make the read-out pending.

**An arm is GO when, on all four read-outs, the change is at most -0.02% AND the upper end of its 95% CI is below 0:** the 732 set at REF, the decisive users at REF, the 732 set at T24 (SM193's three), **and the existing cards of the 732 set at REF** (the `benchmark_existing` metrics, users with the same number of existing-card answers in both rows). Otherwise it is NO GO.

The fourth read-out is new in this screen. The app only scores existing cards, and deleted cards are where these inputs are least faithful (no note, siblings become one-card notes); a gain that does not hold on existing cards would be an artefact of the dataset, not something the app can use.

Also reported, without changing the verdict: whether each arm would pass 0.05%; the change on deleted cards (732 set, REF); the change on answers of cards with 128+ prior answers; instant LogLoss by gap bin (reviews since the card's previous review, from the REF dumps); each model's T24-versus-REF format cost; training reviews/s, minutes and peak memory; GPU minutes; the DQ07 table.

Read plainly: a creation-time input group earns a place only if it beats the control by more than twice the seed noise everywhere we look, including the cards the app can actually score, and the shipped T24 format keeps the gain.

## Proofs

CPU (`sm194_check.py cpu` -> `check-cpu-sm194.json`, run before any GPU ticket; the launcher refuses to start unless ALL OK):

- C0: run trees. `sm189-run` is at `37b5561b` without edits. `sm194-run` is one commit on `4ff6dd6e`, touches only the three files and is clean. SM189's b-ctl training is as recorded.
- C1: flags off equals SM189. Loader batches of 3 users (two phase-A users at 3,000 rows, plus the longest gate user at 81,920 rows with the phase-B seed) from `sm194-run` with `SM194_INPUTS` and `SM194_IDS64` unset are bitwise identical to `sm189-run`'s, every tensor. The trainer's phase lists are identical in both trees and for both arms.
- C1b: flags on. Removing the arm's n inserted columns from `start` gives the flags-off batch bit for bit. Labels, gathers and selects are identical.
- C1c: DQ07 modes on the scorer's samples of 732-set users 4 and 5. `codes`: same stream structure as flags off, int64 ids, one distinct note id per note stream. `notes`: more note streams (one per deleted card), one id per stream. Inputs finite.
- C2: leak-free. For 3 users and 150 random reviews k each, the arm's values of review k are recomputed (a) from reviews 0 .. k only, with review k's own rating and duration replaced by random ones, and (b) with the snapshot cards and notes cut to creation times `<= show(k)`. Both must equal the full-history values. The query row and the update row of every review must carry the same values.
- C3: ranges. Every scaled column is finite, with min, max, mean and std on 5 users, also split into existing and deleted cards, plus a worked example (first review of 8 cards).
- C4: model. The widened base has zero weights on the new columns and equals the base elsewhere. The parameter delta is n x `features_fc_dim`. The eval logits at step 0 on an arm batch equal the base's logits in SM189's run tree on the flags-off batch, within 1e-5.
- C5: trainer smoke per arm (CPU, 1 user, 600 rows, both phases). It finishes, records `SM194_INPUTS`, and the new-column weights move from 0.
- C6: control reuse. SM189's b-ctl rows and training are verified (`sm194_report.py verify`). `selftest` reproduces SM189's -0.090% / -0.079% / -0.058%.

GPU smoke (`sm194_gpu_check.py`, one ticket, -> `gpu/check-gpu-sm194.json`):

- G1: each arm's training on the longest gate user (6810) at 81,920 reviews stays within the 0.8 memory cap, and its new weights move.
- G3: SM189's b-ctl is scored from `wt/sm194-run` with the flags off on 3 users of the 732 set at REF. It must equal SM189's rows within 1.5e-6.
- G4: each G1 checkpoint (wider input) is scored with its flag on 1 user: finite LogLoss, larger parameter count.
- G5: SM189's b-ctl is scored with `SM194_IDS64=codes` and `=notes` on user 5 (1,776 deleted cards): finite LogLoss.

## Budget and ETA

SM193's arms took 47-48 GPU minutes of training and about 40 minutes of scoring each; the creation inputs add a cards-table read per user in the loader. Plan: smoke about 10 minutes, DQ07 2 x 12, two arms 2 x 95. That is **about 3.7 GPU hours** (the task's estimate was 3.5). The hard stop is 5 hours (`BUDGET_TOTAL` 300: no ticket starts if the minutes used plus its expected minutes exceed it). The GPU was free at 16:27 (SM193 finished 16:12; queue empty).

## Doubts

- The new weights start at zero and train only in phase B at the trunk learning rate, as in SM193. A NO GO close to the bar means "not shown at this recipe".
- obezag measured on his v1 base, without our session inputs and show-time intervals. The cumulative-elapsed input already tells our model how long ago the card was first reviewed, but not how old the card was then, so v2-xab is new information for us.
- The sibling count uses the final cards table: a sibling deleted later is missing at earlier shows. The app would count it. This is small (the deleted cards' notes are unknown anyway) and goes in the conservative direction.
- The batch flag for deleted cards is inflated by their one-card notes (43% versus 23%). The existing-cards condition keeps this from deciding a GO.
- DQ07 `codes` also redraws every id code (set iteration order). SM192's full-redraw effect (about 0.001%) is the noise floor of that comparison.
