# Big cool-down without the review type (SM208): design

Written Tue 2026-12-08 about 16:00, before any GPU ticket and before any score of the arm (only the CPU proofs ran). Branch `sm208` (from `origin/main` `a39295bc`), worktree `C:/Users/jonat/workspace/wt/sm208`. Track: small model (the family's Big member).

Run trees (no new run tree, no code change in SM208):
- **Training** runs in SM187's own run tree `C:/Users/jonat/workspace/wt/sm179-run` (branch `sm179-run`, `cd220759`, clean, unedited), where Big two-head with session inputs (SM187) was trained in one go.
- **Scoring** runs in SM206's scorer tree `C:/Users/jonat/workspace/wt/sm206-run` (`b4522fe9`, clean, unedited) = SM187's scorer tree `sm187-run` (`05c20ad5`, the tree of SM187's committed rows) plus the opt-in switch `SM206_ZERO_INPUTS` (unset = `05c20ad5` bit for bit: SM206's proofs Z0-Z3 and its GPU smoke, max difference 0.0).

## Why

Input 22 is the scaled review type of the revlog row (`scale_state(x) = x - 2`: -2 first answer, -1 learning, 0 review, +1 relearning, +2 and up filtered). Small and Tiny never read it (`zero_features: [22]` in the w80 / w64 variants, `RWKV_ZERO_FEATURES`, the fork's `architecture.json`). Big still reads it: Big two-head with session inputs (SM187) and Big Instant-Only with session inputs (SM188) have `zero_features: []`.

The review-type screen (SM206) set input 22 to 0 at evaluation only: Big two-head with session inputs (SM187) got +3.03% worse on instant and +6.90% on curve, Big Instant-Only with session inputs (SM188) +3.28% on instant. That overstates the cost: zero means "ordinary review", and the model never learned to do without the input. The maintainer wants every size to behave the same in every app, so Big should also ignore the review type. **SM208 measures what a cool-down trained without it really costs.**

## Arms (pre-registered)

| arm | what | control |
|---|---|---|
| **z22** (primary) | Big two-head with session inputs (SM187)'s epoch, repeated with input 22 zeroed from the first update: `options.architecture` `"fork"` -> `{"base": "fork", "zero_features": [22]}` (expertium/variants.py; the variant model zeroes column 22 of the model input on every row, `index_fill` before `features2card`). Everything else is SM187's folder byte for byte: the start (the leak-free big model (SM72) with 6 zero session columns, sha256 `90b0fe83...`, byte-copied), users 5000-10000 (5,001 users, 370,292,439 reviews after the 27 label-window trims) in SM187's order (shuffle seed 1), fresh AdamW, warmup 200 updates, 3.5e-4 -> 0 one_minus_sin over the epoch, 2 strided lanes x 8,192-review windows with carried state, show-time intervals, deleted cards neighbour, session inputs, training seed 2025, no teacher, snapshots every 50 users, cap 0.8. | the committed Big two-head with session inputs (SM187) = `sm187-big-ses` (sha256 `88d28830...`) |

Folders (git-ignored, in `wt/sm179-run/artifacts/small-model`): `sm208-big-z22` (the arm), `sm208-big-ctlcheck` (G1), and only if needed `sm208-big-ctl` (matched control arm, G1 failed) and `sm208-big-z22s2` (second seed). Every folder passes `sm208_prepare.py pair` against SM187's folder: only the arm's options change (z22: `architecture`; z22s2: also `training_seed` 2026 and the rows reshuffled with `random.Random(2026)`), plus each folder's own `control_dir` and byte copy of the same start.

**Big Instant-Only (SM188) arm: not run (decided here).** SM188's cool-down is two epochs of 5,001 users (433 + 408 minutes of training, SM205's design) and its first epoch was resumed twice (a CUDA crash near user 203, then a reboot stop; `exact: false`), so the committed SM188 cannot pass a bit-for-bit G1 beyond user 203 and would need its control retrained (about 840 more minutes). The primary arm needs about 620 minutes; an SM188 arm would need about 1,700 more. That is far beyond the cap of about 1,080 (hard 1,200). If SM208 goes GO, the main session decides on a separate SM188 screen.

## Control

**The committed SM187 model is the control** if the control reproduction check **G1** passes:
- **Why it can be reproducible:** SM187's epoch was trained in this very tree, in one go (no `attempts/`, `resume.json` or `protocol.prepared.json`), and its G0 (SM187) reproduced SM91s2's epoch bit for bit to 100 users in this tree. SM203, SM204 and SM205's G1 checks reproduced their sources bit for bit here too.
- **G1:** `sm208-big-ctlcheck` (SM187's folder unchanged: switch off, session inputs, only `control_dir` and the byte copy of the start differ) is trained in `wt/sm179-run` to its 400-user snapshot (1,958 updates, 28,911,819 reviews; about 35 minutes) and compared bit for bit with SM187's own 400-user snapshot (kept): every `master.pth` and `optimizer.pth` tensor, the snapshot counters and done users, and the per-update log (step, user, offset, reviews, seed, loss, gradient norm, labels, learning rate) of all 1,958 updates.
- **If G1 fails** (pre-approved by this design, `CONTROL_ARM=1`): the launcher trains the matched control arm `sm208-big-ctl` (SM187's folder, the whole epoch, in the same tree and run) after the arm and scores it on every cell; the report then uses it as the control, and no second seed runs. This is about 530 more minutes (total about 1,150, under the hard cap of 1,200).
- **G1 is a 400-user proof, not a full-epoch proof.** A bit-for-bit full-length reproduction is not shown; the CPU proof P1 and the 1,958 matched updates are the evidence that the only difference between the arm and SM187 is the zeroed column.

## Evaluation

SM187's scorer path and flags, in `wt/sm206-run`:
- `scripts/small_model_heldout.py --model TAG=fork::<master.pth>` (the `fork::` scorer model reads the session columns since SM187's `3709e917`);
- flags `--inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets 0,1,3,5,9,16,32,128,300,1000` (SM187's, without `--dump`, which writes files only; no AUC here);
- environment `SM179_INPUTS=session`, `PYTORCH_JIT=0`; the arm also gets **`SM206_ZERO_INPUTS=22`** (input 22 zeroed at scoring, as in training and as the app would do); the control gets the switch unset;
- the decisive users with `HELDOUT_EXTRA_LABEL_DB=wt/sm187/work/label-db-decisive-big` (SM187's labels for them);
- memory cap 0.8, then retry passes at 0.92, for memory only. SM187's 7 longest 732-set users never fit Big in memory; they stay out on both sides.

**Sets and formats (four rule cells):**
- the 732 set (`wt/sm72s/.../eval-users-732-fit.json`, 723 fit users, ids < 5000) at **REF** `w8+s8hx8`, **T24** `w8+lr2.16.4q8x8` and **F6** `w8+lr2.16.4q6x8` (F6 = T24 with 6-bit factors, Big's shipped format since the user's 11-24 decision; T24 = the family format);
- the **Big decisive users** (`users-decisive-big.json`, SM187's copy, sha256 `d57b43f1...`: 765 users of the 2,225 pool outside the 732 pool, ids < 5000, never seen by Big) at REF.

**Control rows:** REF on both sets = SM187's committed rows (`origin/sm187`, `gpu/sm187-rows-{732,decisive}.jsonl`, scored in `sm187-run` `05c20ad5`); the GPU smoke checks on 3 users per set that `wt/sm206-run` reproduces them. T24 and F6 of SM187 have no committed rows: they are scored here, switch unset, in the same tree. (With a failed G1, the control arm is scored on all four cells.)

**Data separation:** the arm trains on SM187's 5,001 users (ids 5000-10000), disjoint from the 732 set and the Big decisive users (all ids < 5000). No evaluation, proof or smoke user is a sealed final-test user. 202 of the 5,001 Big training users are sealed final-test users (inherited from the fork's training range 5000-10000, as for every Big model; nothing is evaluated on them). Nothing is tuned on an evaluation set.

## Rule (pre-registered; `sm208_report.py`)

**Statistic** (SM187's, reproduced exactly by the selftest): % = 100 x (sum over users of LogLoss x reviews of the arm / the same for the control - 1), per head (curve, instant), benchmark rows, paired user bootstrap (2,000 draws, numpy `default_rng(0)`, users sorted), 95% percentile CI, on the rule users of each cell (a finite row for both models on both heads, equal benchmark sizes).

**Bar.** Removing the input is a simplification, not an accuracy feature. A cell **passes** when on **both** heads the change is **<= +0.02%** (point estimate) **and** its CI upper bound is **<= +0.05%**.
- **GO** if all four cells pass (732 REF, 732 T24, 732 F6, decisive REF): Big can ignore the review type like Small and Tiny.
- **NO GO** otherwise: Big keeps reading it. The numbers are reported either way.
- **PENDING** (exit 2): a missing cell, fewer than 715 rule users on the 732 set (SM187: 716) or 740 of 765 on the decisive users, or a non-finite row.

**Second seed** (only near the bar; `sm208_report.py near` after the first seed):
- **When:** the tightest margin over all cells and heads, min(+0.02 - change, +0.05 - CI upper), lies in [-0.03, +0.02], i.e. the result is within 0.03% beyond or 0.02% inside the bar.
- **What:** `z22s2` = the arm with `training_seed` 2026 and the rows reshuffled with `random.Random(2026)`; the arm is then the seed mean (per user, the mean of the two seeds' LogLoss x reviews) against the single control, as SM205's rule.
- **Only if** G1 passed and the used minutes + 550 fit `BUDGET_TOTAL` = 1,200; otherwise the launcher logs `SECOND SEED DUE, NOT RUN` and the main session decides.

**Report only:** users better / worse per cell; the format cost T24 / F6 vs REF of the arm and of the control; SM206's evaluation-only zeroing (+3.03% / +6.90%) next to the trained cost; each seed alone (if two); the training speed; G1's details.

## Proofs (CPU, `sm208_check.py cpu` -> `check-cpu-sm208.json`; ALL OK before launch, 397 s)

Real trainer path on the CPU (`sm208_updates.py`: `CatchUp` with each folder's own options, rows, start and learning-rate schedule, fresh AdamW, 2 strided lanes with carried state, session and show-time inputs; users 8632, 5625 and 5984, 3 updates each = 9 updates, 1,024-review windows). The model is a TorchScript module, so what it reads is shown by feeding it by hand.
- **P0 trees and folders:** both trees at their commits and clean; SM187's folder trained in one go, its start and final masters and the decisive-users file have the committed sha256; `pair` ok; SM206's committed scorer proofs ALL OK.
- **P1 switch off = SM187:** OK. The control-check folder equals SM187's folder (pair: no option changed, same row order); SM187's folder and the control-check folder give the same batch (user, offset, reviews, seed, input and label sha256), loss (float hex, first `0x1.b5e82e0000000p-1`), learning rate and gradient sha256 (first `c6c5f479...`) on all 9 updates.
- **P2 switch on = only column 22 zeroed, on every row:** (a) the arm's loss and gradients equal, bit for bit on all 9 updates including the optimizer steps between them, those of SM187's model (architecture "fork") fed the same batches with column 22 set to 0 by hand on every row and every other column unchanged; (b) the arm fed random values in column 22 gives the same losses and gradients bit for bit (the column is not read); (c) the arm's gradient on `features2card.0.weight[:, 22]` is exactly 0 on every update (SM187's is not); (d) the raw batches are SM187's, column 22 is non-zero on 202 to 1,024 rows per update (of 1,120 to 1,981), and the arm's loss differs from SM187's (first update 1.0516 vs 0.8553). OK on all four.
- **P3 everything else unchanged:** the arm folder differs from SM187's in `options.architecture` only; the variant differs from "fork" only in `zero_features` (and its name); same state-dict keys and shapes, same parameter count (2,765,956); no teacher in either (no `distillation` option); the same learning rate and labels on every update; the trainer's description (schedule, state carry, deleted cards) is equal apart from the architecture name.
- **P4 data separation** (above).
- **P5 report selftest:** the report's statistic on committed rows reproduces SM187's result exactly (732 set instant -0.6097% [-0.7386, -0.4958], curve -0.0185%; decisive instant -0.4490% [-0.5169, -0.3829], curve -0.0320%; 716 / 765 users) and SM206's evaluation-only zeroing of SM187 (instant +3.0285% [+2.8558, +3.2106], curve +6.9036%).

## GPU smoke (first tickets)

1. **Trainer smoke** of `sm208-big-z22` (`expertium_decay.py smoke` through `sm72_big_epoch.py`: 2 users x 512 reviews in a scratch copy).
2. **G1** (above; `sm208_check.py ctl` -> `gpu/check-ctl-sm208.json`).
3. **Scorer smoke** (`sm208_gpu_check.py` -> `gpu/check-gpu-sm208.json`): S1 (gate) the switch unset reproduces SM187's committed REF rows on 3 users of the 732 set and 3 decisive users within 2e-5 (SM206 measured 0.0); S2 (gate) `SM206_ZERO_INPUTS=22` reproduces SM206's committed zeroed rows of SM187 on the 3 users within 2e-5; S3 (report only) SM187's T24 and F6 rows on the 3 users are finite.

## Costs (always reported)

- **In the app:** none (Big gets the same input handling as Small and Tiny; no parameter or state change).
- **Training:** reviews/s, minutes and peak memory of the arm vs SM187's epoch (14,855 reviews/s, 415.5 min, peak allocated 11,069 MiB / reserved 13,020 MiB). Expected: the same within noise (one `index_fill` per update).
- **GPU minutes** per ticket and in total.

## Queue, budget, ETA

`launch-sm208-gpu.sh` runs detached (WMI hidden), one queue ticket per step (owner `sm208`, cap 0.8; scorer retry passes at 0.92 for memory only). Before every ticket it checks the STOP file `gpu/STOP`, the quiet windows (`sm135_block.py`) and the budget: used + expected <= `BUDGET_TOTAL` = **1,200 GPU minutes, the hard cap** (target about 1,080). The epoch snapshots every 50 users and resumes after a stop or a reboot; scored users are kept.

| step | expected (min) |
|---|---|
| trainer smoke, G1 (400 users), scorer smoke | 1 + 40 + 6 |
| the arm's epoch (SM187: 415.5 + start-up) | about 425 |
| scoring: arm 732 set REF + T24 + F6 (one run), arm decisive REF, control 732 set T24 + F6 | about 70 + 18 + 50, retries about 10 |
| **first seed total** | **about 620 (10.3 h)** |
| a second seed, only near the bar | + about 520 (total about 1,140) |
| matched control arm, only if G1 fails (instead of a second seed) | + about 530 (total about 1,150) |

Launch about 16:30 Tue 12-08: G1 about 17:15, the epoch ends about 00:30 Wed, **`SM208 scored` and `SM208 DONE` about 03:00 Wed 12-09** without a second seed; with a second seed or a control arm about 12:00 Wed.

Memory: Big training peaks at 11.1 GiB allocated / 13.0 GiB reserved, at the 0.8 cap (the known Big exception); the scorer at 0.8, retries at 0.92. CPU processes (proofs, launcher, report) stay under 3 GB.

## Risks

- **Seed noise of a Big cool-down is not measured.** The bar (+0.02% point, +0.05% upper) is tight next to Big's CI widths (SM187: about +/-0.05% on curve, +/-0.07% on instant on the decisive users). A second seed runs near the bar if the budget allows.
- **Curve head.** SM206 showed the curve head leans on the review type most (+6.9% when zeroed at evaluation); a retrained curve head may keep a small residual cost, which the curve rule catches.
- **Control not retrained** if G1 passes (above).
