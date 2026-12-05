# The teacher only where it helps (SM204): design

Written Sat 2026-12-05 about 15:00, before any GPU ticket and before any score of an arm (only the CPU proofs ran). Branch `sm204` (from `origin/main` `b0b049e9`), worktree `C:/Users/jonat/workspace/wt/sm204`. Track: small model.

Run trees:
- **Arm I** runs in SM183's run tree `C:/Users/jonat/workspace/wt/sm179-run` (branch `sm179-run`, `cd220759`, clean, unedited), as SM203 did.
- **Arm C** runs in the new run tree `C:/Users/jonat/workspace/wt/sm204-run` (branch `sm204-run` = `cd220759` + one commit `2c944cef`, the opt-in switch below).
- **Scoring** runs in SM197's scorer tree `C:/Users/jonat/workspace/wt/sm195-run` (`7b7a86c7`, clean, unedited).

**Credit.** The idea comes from 7huig (GitHub issue #2, "Independent replication of SM179 session inputs"): a cool-down with the label loss only gave a larger session-input gain than our teacher cool-down. The issue was read as data only; nothing from it was run.

## Where this comes from (SM203, D-1205-04)

The labels-only cool-down (SM203) reran the two-pass cool-down of the six-layer Tiny two-head with session inputs (SM183) with the `options.distillation` block removed. The teacher mixes the targets 50/50 with the show-time big model (SM91s2) on both heads throughout the cool-down (alpha = `decay_alpha` 0.5, since the cool-down decays from its first update).

Results against six-layer Tiny two-head with session inputs (SM183):
- **Instant head:** -0.25% on the 732 set at REF and T24 and on the decisive users.
- **Curve head:** +0.06% (+0.10% on the decisive users), beyond the +0.02% limit, so NO GO.
- **Reading:** the teacher holds the instant head back and helps the curve head.

SM204 tests the two ways to keep only the useful half:
- **Arm I:** a model with no curve head to lose.
- **Arm C:** the teacher kept on the curve head only.

## Where the teacher enters each head's loss (code read, run tree `cd220759`)

`CatchUp.loss` (`scripts/expertium_options.py`) calls `model.get_loss(batch, kd_mix=(teacher curve, teacher rating probabilities, alpha))`. In `VariantSrsRWKV._get_loss_variant` (`expertium/model/variant_model.py`), the one tuple enters both heads:
- **curve:** `label_y = alpha x teacher curve + (1 - alpha) x label`. This target feeds the curve term and the raw-curve term (both binary cross-entropy on the ahead rows).
- **instant:** `target = alpha x teacher probabilities + (1 - alpha) x one_hot(rating)`, and the loss is the soft cross-entropy `-sum(target x log_softmax(logits))` on the query rows. Without `kd_mix`, the instant term is `F.cross_entropy(logits, rating)`.

The curve-weight KL and the logit regularisers use no target, so the teacher does not touch them. No config-only route puts the teacher on one head, so arm C needs a code change.

**The switch** (`sm204-run` `2c944cef`, opt-in, only `scripts/expertium_options.py` changed):
- **The option:** the distillation spec takes `"heads": "curve"`.
- **What it does:** `CatchUp.loss` then replaces the teacher's rating probabilities with the one-hot rating label (`curve_only_kd_mix`; the label index is the model's own, `clamp(labels[..., 3] - 1, min=0)`).
- **Effect on the instant target:** it becomes `alpha x one_hot + (1 - alpha) x one_hot = one_hot` exactly. The entries are 0 or 1, so the float sum is exact, and the instant head trains on hard labels.
- **Effect on the curve target:** unchanged, still `alpha x teacher + (1 - alpha) x label`.
- **The model's loss code is not touched,** so its TorchScript graph is unchanged. Arm C differs from SM183's training in exactly one thing: the instant target.
- **Default path:** absent or `"both"` keeps the path as before, with one attribute read. `Teacher.describe()` (and so `result.json`) records `"heads": "curve"` only when set.

## The question

**Arm I.** For the six-layer Tiny Instant-Only with session inputs, does a cool-down with hard labels beat SM183's cool-down with the teacher (SM99)?
- This model trains no curve head (`curve_loss_weight 0.0`: every curve term carries weight 0), so the curve cost that sank SM203 cannot occur.
- A GO could replace the next family's Tiny Instant-Only `sm189tio` (SM183 + SM189 extra pass). Before that, the next family has to decide whether it still adds the extra pass (SM203: the extra pass added nothing after a labels-only cool-down, on the two-head).

**Arm C.** For the six-layer Tiny two-head with session inputs, does keeping the teacher on the curve head only keep SM203's instant gain without its curve cost?
- **Risk:** the two heads share the trunk, and hard instant labels may still move the curve. SM203 cannot tell whether its curve cost came from the curve targets losing the teacher or from the trunk following the instant head.

**Prior.**
- **Arm I:** for (SM203's instant gain was large and consistent on all three sets). The teacher for Instant-Only is a different model (SM99, big Instant-Only), so the size of the gain may differ.
- **Arm C:** open. If the curve cost came from the curve targets, arm C keeps most of the -0.25%. If it came through the trunk, the curve cost stays.

## Arms (pre-registered)

| arm | model | recipe | control (committed) |
|---|---|---|---|
| **I** `io-lo` | six-layer Tiny Instant-Only with session inputs, labels-only cool-down (SM204) | SM183's Instant-Only cool-down (`sm183-io-ses-p1` / `-p2`, teacher SM99) with `options.distillation` removed, in `wt/sm179-run`. Everything else is identical: the same padded start (sha256 `9f850726...`, byte-copied), the same 8,000 final-tier users in the same order (pass 2: `random.Random(2)` of pass 1's rows), seed 2025, 32,768-review windows, strided-lane state carry, show-time inputs, deleted cards neighbour, `curve_loss_weight 0.0`, fresh Muon in pass 1 and its state continued in pass 2, the halves of one 2R one_minus_sin decay (7e-4 to 0) | six-layer Tiny Instant-Only with session inputs (SM183) = `sm183-io-ses-p2` (sha256 `8756f467...`). Rows: 732 set REF by SM183, T24 by SM186, decisive REF by SM197 (`start-sm183-io`, the same checkpoint) |
| **C** `th-kc` | six-layer Tiny two-head with session inputs, teacher on the curve head only (SM204) | SM183's two-head cool-down (`sm183-th-ses-p1` / `-p2`, teacher SM91s2) with `options.distillation.heads = "curve"`, in `wt/sm204-run`. Everything else is identical as in arm I (start sha256 `66037827...`) | six-layer Tiny two-head with session inputs (SM183) = `sm183-th-ses-p2` (sha256 `39e59bb3...`). Rows: REF by SM183 (732 set and decisive users), T24 by SM186 |

Order: I first, then C, so that a problem in C does not block I. Folders (git-ignored):
- **Arm I** (`wt/sm179-run/artifacts/small-model`): `sm204-io-lo-p1`, `sm204-io-lo-p2` (prepared after pass 1) and `sm204-io-ctlcheck` (G1).
- **Arm C** (`wt/sm204-run/artifacts/small-model`): `sm204-th-kc-p1`, `sm204-th-kc-p2` and `sm204-th-ctlcheck` (G1c).

Every folder passes `sm204_prepare.py pair` against SM183's folder of the same chain and pass. Only the arm's change, its own control folder and a byte copy of the same start may differ.

**Controls are not retrained** ("matched recipe, control not retrained in the same run", as SM203):
- **The cool-down trainer is deterministic.** SM203's G1 reproduced SM183's two-head pass 1 bit for bit over 1,189 updates.
- **Arm I: G1.** `sm204-io-ctlcheck` (SM183's Instant-Only pass 1, teacher on) is trained in `wt/sm179-run` to its 400-user snapshot and compared bit for bit with SM183's own snapshot. If G1 passes, the committed SM183 Instant-Only model is what a teacher-on retrain in this run would give.
- **Arm C: G1c.** `sm204-th-ctlcheck` (SM183's two-head pass 1, no `heads` key) is trained the same way in `wt/sm204-run`. This proves on the GPU that the switch's default path reproduces SM183, so the committed SM183 two-head model is arm C's matched control.
- **On a failure:** if G1 fails, the launcher stops and the main session decides. If G1c fails, the launcher stops after arm I, and arm I's result stands.

**Report-only reference for arm I:** the next-family Tiny Instant-Only, six-layer Tiny Instant-Only with session inputs + one extra pass (SM183, SM189) = fork key `sm189tio` = SM189's `sm189-b-ctl` (sha256 `e0816e5a...`, export record in SM200). Rows by SM189 (`b-ctl`, scored in SM189's run tree with the writers off; the GPU smoke checks S3, report only, that SM197's scorer tree reproduces them).

**Second seed** (only near the bar, as SM203; `sm204_report.py near`, after both arms' first seed):
- **When it is due:** for an arm, some read head on some rule set lies within 0.03% of its limit, and no head on any set is a clear fail beyond its band (so a second seed could change the verdict). The bands are: instant in [-0.05%, +0.01%]; for arm C also curve in [-0.01%, +0.05%].
- **What runs:** a second cool-down of that arm with `training_seed` 2026 and the pass-1 rows reshuffled with `random.Random(2026)` (`io-lo-s2`, `th-kc-s2`).
- **How it counts:** the arm is then the seed-mean model (each user's LogLoss x reviews averaged over the arm's seeds), compared with the single committed control.

## Evaluation

SM197's scorer and flags (`wt/sm195-run/scripts/small_model_heldout.py`, one model per ticket):
- flags `--inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets 0,1,3,5,9,16,32,128,300,1000`;
- environment `SM179_INPUTS=session`, `PYTORCH_JIT=0`;
- arch `expertium:w64-c1-d2p1u1`;
- memory cap 0.8, then retry passes at 0.92, for memory only.

- **Sets.** The 732 set (`wt/sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json`, 723 users scored before) and the 765 decisive users (`users-decisive.json`, SM203's copy, sha256 `3edad607...`, 761 scored before).
- **Formats.** REF `w8+s8hx8` on both sets; T24 `w8+lr2.16.4q8x8` (Tiny's shipped state format) on the 732 set.
- **Data separation** (P4): both arms train on exactly the 8,000 final-tier training users of `artifacts/accuracy/tiers.json`. Neither overlaps the 732 set, the decisive users or the 500 sealed final-test users. No proof or smoke user is sealed. Nothing is tuned on an evaluation set.

## Rule (pre-registered; `sm204_report.py`)

**Statistic.** For each head (instant `instant`, curve `ahead`): % = 100 x (sum over users of LogLoss x reviews of the arm / the same for its control - 1).
- It uses the benchmark rows, a paired user bootstrap (2,000 draws, numpy `default_rng(0)`) and a 95% percentile CI.
- It runs on the rule users: a finite row on every head the comparison reads, for every model, with equal benchmark sizes.
- Arm I reads the instant head only (an Instant-Only model); arm C reads both heads.
- Selftest (P5): SM197's committed rows give SM197's -0.135% [-0.171, -0.102] instant and -0.010% curve. SM189's arm B rows give SM189's -0.090% [-0.103, -0.080] on 720 users (instant only).

**Bar.** The change is **free** (same parameters, state and compute in the app; training is no more expensive), so the bar is **0.02%** (D-1202-01; D-1202-07: the seed-noise check (SM191) measured at most 0.0075%).

- **Instant passes on a set and format:** change <= **-0.02%** and CI upper bound < 0.
- **Curve not worse on a set and format (arm C):** change <= **+0.02%** and CI upper bound <= **+0.05%**.
- **Arm I: GO** if the instant passes on all three: the 732 set at REF, the 732 set at T24 and the decisive users at REF. Otherwise **NO GO**.
- **Arm C: GO** if the instant passes AND the curve is not worse on all three. An instant win that costs curve beyond the limit is "NO GO (instant passes, curve worse than the limit)". Otherwise NO GO.
- **PENDING** (exit 2): fewer than 720 rule users on the 732 set or 743 on the decisive users, a non-finite row, or a missing scoring.
- **Report only:**
  - arm I vs the next-family `sm189tio` (instant);
  - arm C vs the labels-only cool-down (SM203) (both heads: did the curve come back, and how much instant was lost?);
  - arm C vs six-layer Tiny two-head with session inputs + one extra pass (SM183, SM197; `sm197tth`);
  - the format cost T24 vs REF for each model;
  - cards with 128+ earlier answers (the prior buckets, if the rows carry them);
  - users better / worse;
  - each seed alone (if two);
  - the update-stream check: each arm's per-update log vs SM183's (same user, offset, reviews, seed, labels and learning rate on every update; other losses);
  - the `result.json` teacher entry: none for arm I, `heads: curve` for arm C.

## Costs (always reported)

- **In the app:** none.
- **Training:** reviews/s, minutes and peak memory of every pass vs SM183's passes:
  - Instant-Only: 149.6 / 149.6 min, 64,833 / 64,853 reviews/s, peak 4,224 MiB;
  - two-head: 149.5 / 150.4 min, 64,866 / 64,479 reviews/s.
  - Expected: arm I about 1% faster (no replay targets read, as in SM203); arm C the same speed (it reads the same targets).
- **GPU minutes** per ticket.

## Proofs (CPU, `sm204_check.py cpu` -> `check-cpu-sm204.json`; ALL OK before launch, 117 s)

Shared setup for P1-P3 (`sm204_updates.py`):
- the real trainer path: `CatchUp` with each folder's options, its loss weights set as `gpu_r01_training.py` sets them, the decaying schedule, session inputs, 256-review windows;
- users 4745 and 2308, 3 updates each, fresh Muon;
- for every update, recomputed on the same batch and weights: the plain loss (`get_loss(batch)`, hard labels), the alpha-0 loss and the teacher-on-both-heads loss.

**P0 trees and folders.** OK.
- `wt/sm179-run` is at `cd220759`, `wt/sm195-run` at `7b7a86c7` and `wt/sm204-run` at `2c944cef`, all clean in `rwkv/`, `scripts/` and `expertium/`.
- `wt/sm204-run` differs from `cd220759` only in `scripts/expertium_options.py`.
- SM183's four passes were not resumed.
- `pair` is ok for `sm204-io-lo-p1`, `sm204-io-ctlcheck`, `sm204-th-kc-p1` and `sm204-th-ctlcheck`.

**P1 the default path is bit-identical.** OK.
- SM183's own options (the control-check folders) were run with the code of `wt/sm179-run` and of `wt/sm204-run`, for both chains.
- All 6 of 6 updates are equal in every compared field: batch (user, offset, reviews, seed, input sha256), loss (float hex), loss terms, plain, alpha-0 and both-heads losses, alpha, and the sha256 of all gradients. The first gradients are `ebc415a9...` for the two-head and `66be81b7...` for Instant-Only, on both trees.
- `Teacher.describe()` is equal on both trees and has no `heads` key.

**P2 arm I (Instant-Only, no teacher).** OK.
- (a) No teacher is loaded. On every update the loss and all terms equal the plain hard-label loss bit for bit (first update: loss 0.855981 = instant term).
- (b) With SM183's options, the teacher (SM99 replay) mixes alpha 0.5 on every update and changes the loss on every update (-0.0028 to +0.046). Alpha 0 gives the plain loss (relative difference 0.0).
- (c) Both arms see the same batches and the same plain loss before any step.
- (d) `curve_loss_weight 0.0`: the loss equals the instant term exactly (largest difference 0.0). The curve terms are computed but carry weight 0.

**P3 arm C (teacher on the curve head only).** OK.
- (a) On every update the teacher (SM91s2 replay) is loaded with `heads: curve` and alpha 0.5. The instant target the trainer builds equals `F.one_hot(clamp(rating - 1, 0), 4)`, and the mix `alpha x it + (1 - alpha) x it` equals it bit for bit (31 to 224 query rows per update).
- (b) The curve, raw-curve and curve-weight KL terms equal those of the teacher-on-both-heads loss bit for bit on every update. They differ from the hard-label curve terms by -0.066 to +0.104, so the teacher still acts on the curve.
- (c) The instant term equals the hard-label instant term bit for bit on all 6 updates (relative difference 0.0 on the CPU). It differs from the teacher-mixed instant term by -0.048 to +0.044.
- (d) The same batches as SM183's options, the same plain loss before any step, and the same curve terms as SM183's trainer on the first update.

First update, user 4745 (weights before any step):

| loss | total | curve | raw curve | instant | curve-weight KL |
|---|---|---|---|---|---|
| arm C trainer | 1.204177 | 0.349147 | 0.349147 | 0.855029 | 0.108898 |
| teacher on both heads (SM183) | 1.207395 | 0.349147 | 0.349147 | 0.858247 | 0.108898 |
| hard labels (no teacher; SM203's arm) | 1.269769 | 0.414739 | 0.414739 | 0.855029 | 0.108898 |

**P4 data separation.** OK (above).

**P5 report selftest.** OK (both reproductions match).

## GPU smoke (first tickets)

1. **Trainer smoke** of `sm204-io-lo-p1` (`expertium_decay.py smoke`: 2 users x 512 reviews in a scratch copy). The same for `sm204-th-kc-p1` before arm C.
2. **G1:** `sm204-io-ctlcheck` trained to its 400-user snapshot and compared with SM183's Instant-Only pass 1 (`sm204_check.py ctl --arm io` -> `gpu/check-ctl-io-sm204.json`). The comparison covers every `master.pth` and `optimizer.pth` tensor, the counters and done users, and the per-update log (user, offset, reviews, seed, loss, gradient norm, labels, learning rate). Failure = STOP. This also checks memory on full 32,768-review windows (SM183: peak 4,224 MiB, cap 0.8 of 16.3 GB).
3. **Scorer smoke** (`sm204_gpu_check.py` -> `gpu/check-gpu-sm204.json`). **S2:** the scorer reproduces the committed rows of both rule controls on 3 users, both heads, within **2e-5 at REF and 2e-4 at T24** (SM202's / SM203's tolerances; SM203 measured 0.0). The five gated checks:
   - SM183 Instant-Only on the 732 set at REF (SM183's rows);
   - SM183 Instant-Only on the 732 set at T24 (SM186's rows);
   - SM183 Instant-Only on the decisive users at REF (SM197's rows);
   - SM183 two-head on the 732 set at REF;
   - SM183 two-head on the 732 set at T24.

   **S3** (report only): `sm189tio` at REF against SM189's rows.
4. Before arm C: **G1c**, as G1 for `sm204-th-ctlcheck` in `wt/sm204-run` (`gpu/check-ctl-th-sm204.json`).

## Queue, budget, ETA

`launch-sm204-gpu.sh` runs detached (WMI hidden), one queue ticket per step (owner `sm204`, cap 0.8; scorer retry passes at 0.92 for memory only).
- **Before every ticket** it checks the STOP file `gpu/STOP`, the quiet windows (`sm135_block.py`) and the budget: used + expected <= `BUDGET_TOTAL` = **1,620 GPU minutes, the hard cap**, which covers a second seed of both arms.
- **Resuming:** cool-down passes snapshot every 400 users and resume after a stop.
- **Log lines:** `SM204 I scored` (arm I's interim read-out), `SM204 DONE` / `SM204 STOP`.

| step | expected (min) |
|---|---|
| arm I: trainer smoke, G1 (400 users), scorer smoke | 2 + 10 + 10 |
| arm I: two cool-down passes | 2 x about 150 (cap 165 each) |
| arm I: scoring (732 REF, decisive REF, 732 T24) | about 40 |
| arm C: trainer smoke, G1c | 2 + 10 |
| arm C: two cool-down passes | 2 x about 150 |
| arm C: scoring | about 40 |
| **first seeds total** | **about 715 (12 h)** |
| a second seed, only near the bar | + about 340 per arm |

The GPU has been free since SM203 ended at 14:08. Launch about 15:15 Sat 12-05:
- `SM204 I scored` about 21:00-22:00 Sat;
- `SM204 DONE` about 03:00-04:00 Sun 12-06 without a second seed;
- about 09:00-10:00 Sun with one second seed, about 15:00-16:00 with two.

## Risks

- **Arm C, the trunk.** If the curve cost of SM203 came through the shared trunk and not through the curve targets, arm C keeps the curve cost. The report-only comparison against the labels-only cool-down (SM203) shows how much curve came back and how much instant was lost.
- **Arm I and the extra pass.** The practical next-family comparison is against `sm189tio` (with the extra pass). It is report-only, since the extra pass is a separate recipe step. A GO on arm I says the labels-only cool-down beats the teacher cool-down; whether the next family still adds the extra pass is the main session's call.
- **Controls not retrained.** Covered by G1 / G1c (bit-for-bit reproduction of the first 400 users). A full-length reproduction is not shown.
- **Cool-down seed noise is not measured.** A second seed runs only near the bar.
- **GPU numerics of the instant term in arm C.** On the GPU the soft cross-entropy (float32 `log_softmax`) and `F.cross_entropy` may differ by rounding. The targets are exactly the hard labels, and the control (SM183) used the same soft formula, so arm C and its control differ only in the instant target.
