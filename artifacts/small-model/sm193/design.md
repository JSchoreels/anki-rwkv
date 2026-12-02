# obezag's free inputs: wider clock and card history summaries (SM193): design

Written Wed 2026-12-02 about 13:45, before any GPU ticket and before any score of the new models (only the CPU proofs and the scale statistics ran first). Branch `sm193` (from `origin/sm191`, `74ce434a`), worktree `C:/Users/jonat/workspace/wt/sm193`. Run tree: `C:/Users/jonat/workspace/wt/sm193-run`, branch `sm193-run` = the top-down write-back screen's run tree (SM189) `37b5561b` plus one commit `4ff6dd6e` (three files: `rwkv/extra_inputs.py`, `scripts/sm31_inputs.py`, `scripts/sm189_train.py`). SM189's run tree `wt/sm189-run` is not touched. Track: small model, input screen. No model is shipped from this screen.

## Question

obezag (Anki RWKV Discord, RWKV4Anki v2o, `docs/OBEZAG_V2O_TRACKING.md`) reports gains from inputs that cost nothing to store. Two of them are not in our models yet. His IDs are kept exactly as he wrote them:

- **v2-xa** (extended here): a leak-free end-to-start clock. The time since the last review of the same card, note, deck, preset and user, with gaps under 5 minutes hidden. He reports -0.13% for the whole change. We already have the card clock (the interval inputs, at show time) and the user clock (the gap since the previous review of any card, from the session inputs (SM179)). The note, deck and preset clocks are missing.
- **v2-xabdfhijklmn**: card history summaries. These are the last successful interval, the longest successful interval and the number of distinct study days of the card. He reports -0.041%, mostly on reviews after a day or more.

Question: **does either input group make six-layer Tiny Instant-Only with session inputs (SM183) better by at least the bar of its cost class, when it is retrained with the same recipe and seed as the write-back screen's control (SM189)?**

## Arms

Every arm is SM189's control command, unchanged: `scripts/sm189_train.py --arm ctl`, seed 2025, base `sm183-io-ses-p2` (sha256 8756f467...), `SM179_INPUTS=session`, 5,000 gate users, phase A on 500 users, at most 81,920 reviews per user, `--workers 6 --memory-fraction 0.8 --log-every 100`. The only difference is `SM193_INPUTS`. It adds input columns after the six session columns (input indices 30 onwards), and the card, note, deck and preset codes and the calendar move along. The trainer gives the base model zero weights on the new columns, so at step 0 each arm is exactly the base model (proof C4). The new weights belong to the first input layer (`features2card.0`, the trunk group). Like every trunk weight in this recipe, they stay frozen in phase A and train in phase B at the trunk learning rate. That keeps the recipe identical to the control.

| tag | model | inputs | trained |
|---|---|---|---|
| `b-ctl` | six-layer Tiny Instant-Only with session inputs (SM183), retrained by the write-back screen's control recipe, seed 2025 (SM189) | session | SM189 (12-01), reused read-only |
| `b-clock` | the same with the wider clock inputs (SM193, obezag's v2-xa extension) | session + 6 clock columns | here |
| `b-hist` | the same with card history summaries (SM193, obezag's v2-xabdfhijklmn) | session + 4 history columns | here |

Matching: with the flags off, the new run tree gives SM189's batches bit for bit (proof C1). Both arms train on the same users in the same order as b-ctl: 222,527,100 reviews and 5,500 users. The scorer reproduces SM189's b-ctl rows from the new run tree (GPU smoke G3). So SM189's b-ctl rows are the matched control, and b-ctl is not retrained.

### Arm X, the wider clock (`SM193_INPUTS=clock`, 6 columns)

The inputs use show times. `show(j)` is the revlog's `review_time` from the show-time export (the session inputs' source), and `answer(j) = show(j) + duration(j)`, which is end-to-start. For review k, only the user's reviews j < k in revlog (answer) order are read:

- `sm193_note_gap`, `sm193_deck_gap`, `sm193_preset_gap`: `s` = max(0, show(k) - answer(the latest earlier review of the same note / deck / preset)) in seconds. The value is `ln(1 + max(s, 300))`, z-scored. When the entity has no earlier review, the value is 0, which is the training mean.
- `sm193_note_new`, `sm193_deck_new`, `sm193_preset_new`: 1 when the entity has no earlier review, else 0.

The note, deck and preset are the ids the model uses, taken after the deleted-card transform ("neighbour"). So the clock is computed after that transform, in `sm31_inputs.apply_frame`, the step that both the trainer and the scorer run.

**The 5-minute rule (obezag's "gaps hidden unless > 5 min"): we clamp, and we flag only "no earlier review".** A gap under 5 minutes becomes exactly 5 minutes, so the model learns only that the entity was touched within the last 5 minutes, not the exact seconds. Three reasons:

1. Within a study session, the deck and preset gaps are almost always a few seconds. Those seconds are the previous card's answer time and the display order, and the user-level gap (`sm179_gap`) already carries them unclamped. Clamping removes this duplicate and keeps the cross-session signal: hours or days since this deck was last studied.
2. For the note, a gap under 5 minutes means that a sibling was just answered. Its exact length mostly reflects Anki's queue order, not memory.
3. Clamping keeps "recent" distinguishable from "never". "Never" has its own flag. A hidden-as-missing encoding would merge the two.

On 200 training users, 91% of reviews have an earlier review of the same note, 99.85% of the same deck and 100% of the same preset (`stats-sm193.json`).

We add no user-level column, because `sm179_gap` is the user clock. We add no card-level column, because the interval inputs are the card clock at show time.

### Arm H, card history summaries (`SM193_INPUTS=hist`, 4 columns)

These use only the card's earlier reviews j < k. The interval of review j is end-to-start: show(j) - answer(the card's review before j). The card's first review has no interval.

- `sm193_last_ok`: `ln(1 + seconds)` of the interval of the card's most recent successful review (rating > 1, with an interval), z-scored. It is 0 when there is none.
- `sm193_max_ok`: the same for the longest interval of any successful review.
- `sm193_days`: `ln(1 + number of distinct day_offset values among the card's earlier reviews)`, z-scored. It is 0 on the card's first review.
- `sm193_ok_none`: 1 when the card has no successful review with an interval yet, else 0. This holds for 34% of reviews.

Scale constants are the mean and standard deviation of each transformed value where it exists. They come from the first 200 users of the trainer's seed-2025 shuffle of the gate training pool (training users only), with each user's first 81,920 rows (`sm193_stats.py`, `stats-sm193.json`). They are written into the run tree before any training.

### Parameter count

The first layer `features2card.0` is a Linear from the input width to `features_fc_dim`. Each new column adds `features_fc_dim` weights and nothing else. Proof C4 records the exact numbers. For this model it is a few hundred weights per arm, under 0.5% of the about 186,000 parameters, and the extra compute is negligible: one multiply-add per weight per review.

## Which bar applies (fork evidence, `C:/Users/jonat/workspace/anki` `origin/main`, read only)

What the fork stores today:

- One neural state blob per card, note, deck and preset, plus one global blob (`ReviewStateMaps`, `rslib/src/rwkv/engine.rs`).
- A collection-wide `FeatureState` with per-card maps: `card_set`, `last_new_cards`, `last_i`, `card_first_day_offset`, `card_elapsed_days_cumulative` and `card_elapsed_seconds_cumulative` (`write_cache_state_to`, about 88 bytes per card).
- The collection-wide session state of the session inputs (SM179) (`SessionState`, `rslib/src/rwkv/session_inputs.rs`).
- Per card, in the checkpoint segment: the previous review id, the previous scheduled interval and the number of reviews.

The query is built from the Anki card fields (`ivl`, `reps`, `lapses`, `last_review_time`, ...) and that stored state. As a fallback, it reads only the card's latest revlog row (`select ... from revlog where cid=? order by id desc limit 1`). Nothing stores a last review time per note, deck or preset, and nothing stores the rating history or the study days of a card.

- **Arm X (wider clock): free, 0.02% bar.**
  - The deck and preset clocks need one timestamp per deck and per preset, in the collection-wide feature state. That is a few bytes per deck or preset, not per card. Collections have tens to hundreds of decks.
  - The note clock can be read at show time with one indexed query: the latest revlog id of the note's cards, minus its duration. This is the same kind of lookup as the fork's existing latest-row fallback for a card, so it adds no per-card state.
  - Condition: if the fork chose to store the note clock instead, that would be 8 bytes per note, about one per card, and the change would become costed (0.05% bar). The report therefore also says whether arm X passes 0.05%.
- **Arm H (card history summaries): costed, 0.05% bar.**
  - The last successful interval, the longest successful interval and the distinct-day count cannot be derived from anything stored per card today. `ivl` is the scheduled interval, not the actual one, and no stored field remembers ratings or study days.
  - Kept incrementally, they need new per-card state: two intervals and a day counter, about 10 bytes per card. The card's last study day can come from `last_review_time`.
  - The alternative is to read the card's full revlog at every show. That changes the fork's incremental design and is not negligible compute.
  - So this is a costed change.

Side finding (not part of the rule): in the fork's Python bridge, `pylib/rsbridge/lib.rs` passes `show_millis: None` for every review input (lines 386, 1477, 1586 and 1746 on `origin/main`). The engine gives session inputs zeros when `show_millis` is missing (`engine.rs` 3511 and 3577). The session inputs (SM179) therefore appear to be zeros in the app today, and the clock inputs would need the show time too. This is reported to the main session and not changed here.

## Evaluation (as SM189 scored b-ctl)

Each arm is scored on three read-outs, with the scorer run from `wt/sm193-run` and its `SM193_INPUTS`:

- the 732 set at REF (`w8+s8hx8`, dumps with `--dump-scope all`);
- the decisive users (`users-decisive.json`, SM189's copy, sha256 3edad607...) at REF, with dumps;
- the 732 set at T24 (`w8+lr2.16.4q8x8`, the shipped format).

The scorer flags, users, pools and memory cap are SM189's (`sm193_report.py verify` checks the launcher strings against SM189's launcher).

## Rule (pre-registered; `sm193_report.py`)

Each arm is compared with `b-ctl` on the three read-outs. The statistic is the instant LogLoss change in %: 100 x (sum of the arm's log-losses / sum of the control's log-losses - 1). It is taken over the users that both models scored with finite rows and the same number of answers (SM189's statistic). The confidence interval is a paired user bootstrap 95% CI (2,000 draws, `numpy.random.default_rng(0)`). Minimum users: 720 on the 732 set and 743 on the decisive users. Fewer users, or any non-finite row, make the read-out pending.

**An arm is GO when, on all three read-outs (732 set at REF, decisive users at REF, 732 set at T24), the change is at most -bar AND the upper end of its 95% CI is below 0.** The bar is **0.02% for arm X** (free, decision D-1202-01, kept by the seed-noise check (SM191): seed noise 0.0075%) and **0.05% for arm H** (costed). Otherwise the arm is NO GO. Both the point value and the CI are required, because a single-pair CI can exclude 0 at about 0.005%. Requiring T24 is how "holds at the shipped T24 format" is read here.

Also reported, without changing the verdict: whether each arm would pass the other bar (0.02% and 0.05%); the change on answers of cards with 128+ prior answers; instant LogLoss by gap bin (reviews since the card's previous review, from the REF dumps); each model's T24-versus-REF format cost on the 732 set; training reviews/s, minutes and peak memory; GPU minutes.

Read plainly: an input group earns a place only if it beats the control by more than the seed noise allows, everywhere we look, and the stored format does not erase the gain. A free input needs 0.02%. An input that needs new bytes per card needs the costed bar of 0.05%.

## Proofs

CPU (`sm193_check.py cpu` -> `check-cpu-sm193.json`, run before any GPU ticket; the launcher refuses to start unless ALL OK):

- C0: run trees. `sm189-run` is at `37b5561b` without edits. `sm193-run` is one commit on `37b5561b`, touches only the three files and is clean. SM189's b-ctl training is as recorded.
- C1: flags off equals SM189. Loader batches of 3 users (two phase-A users at 3,000 rows, plus the longest gate user at 81,920 rows with the phase-B seed) from `sm193-run` with `SM193_INPUTS` unset are bitwise identical to `sm189-run`'s, every tensor. The trainer's phase lists are identical in both trees and for both arms.
- C1b: flags on. Removing the arm's n inserted columns from `start` gives the flags-off batch bit for bit. Labels, gathers and selects are identical.
- C2: leak-free. For 3 users and 150 random reviews k each, the arm's values of review k are recomputed from reviews 0 .. k only, with review k's own rating and duration replaced by random ones. They must equal the full-history values. The query row and the update row of every review must carry the same values.
- C3: ranges. Every scaled column is finite, with min, max, mean, std and flag shares on 5 users, plus a worked card example.
- C4: model. The widened base has zero weights on the new columns and equals the base elsewhere. The parameter delta is n x `features_fc_dim`. The eval logits at step 0 on an arm batch equal the base's logits in SM189's run tree on the flags-off batch, within 1e-5.
- C5: trainer smoke per arm (CPU, 1 user, 600 rows, both phases). It finishes, records `SM193_INPUTS`, and the new-column weights move from 0.
- C6: control reuse. SM189's b-ctl rows and training are verified (`sm193_report.py verify`). `selftest` reproduces SM189's -0.090% / -0.079% / -0.058%.

GPU smoke (`sm193_gpu_check.py`, one ticket, -> `gpu/check-gpu-sm193.json`):

- G1: each arm's training on the longest gate user (6810) at 81,920 reviews stays within the 0.8 memory cap, and its new weights move.
- G3: SM189's b-ctl is scored from `wt/sm193-run` with the flags off on 3 users of the 732 set at REF. It must equal SM189's rows within 1.5e-6.
- G4: each G1 checkpoint (wider input) is scored with its flag on 1 user. The run must finish with a finite LogLoss and a larger parameter count.

## Budget and ETA

SM189's b-ctl took 44.5 GPU minutes of training and 10.5 + 17.5 + 12.8 minutes of scoring. The new columns add loader work on the CPU workers, so we plan 50-55 minutes per training. Two arms come to about 2 x 100 = 200 minutes, plus the smoke (about 10). That is **about 3.5 GPU hours**. The hard stop is 5 hours (`BUDGET_TOTAL` 300: no ticket starts if the minutes used plus its expected minutes exceed it). The GPU was free at 12:49 (SM192 finished).

## Doubts

- The new weights start at zero and train only in phase B, at the trunk learning rate (1.4e-4, cosine). That is the price of an unchanged recipe. A slow learner could under-use the new inputs, so a NO GO close to the bar is "not shown at this recipe", not "useless". A follow-up could give the new columns their own learning rate (with a matched control).
- obezag measured his gains on his own v1 model, without our session inputs and without our show-time interval inputs. Part of his v2-xa gain is already in our model. His v2-xabdfhijklmn summaries may also overlap with what the card's RWKV state already remembers.
- In the dataset, the note clock is often the card's own interval, because most notes have one card. Only the multi-card notes add information there.
- The day count uses the dataset's `day_offset` (Anki's day with the user's rollover), which the fork also has.
