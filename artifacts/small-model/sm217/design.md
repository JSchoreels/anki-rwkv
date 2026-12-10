# Recall-weighted loss on both Tiny instant models (SM217): design

Written Thu 2026-12-10 about 20:30, after SM216's read-out and before any GPU ticket of this run (only the CPU proofs
and the CPU pre-check below ran). Branch `sm217` (from `origin/main` `b5055efa`), worktree
`C:/Users/jonat/workspace/wt/sm217`. Track: small model. Follows SM216 (branch `sm216`, `RESULT.md` 3be4b4c6).

**No run-tree change.** Extra passes and scoring run in SM197's run tree `C:/Users/jonat/workspace/wt/sm195-run`
(`7b7a86c7`, clean, unedited), as SM209 and SM216. The Instant-Only arms use SM216's wrapper `sm216_train.py`
byte-identical (sha256 `2c2a3987...`, checked against origin/sm216). The one new piece of code is `sm217_train.py`:
SM209's two-head extra pass (curve weight 2) with SM216's recall-weighted instant term.

## What SM216 left open

SM216 trained the next-family Instant-Only models with `loss = BCE(recall) + K * CE(grade | pass)` (K = 1 is today's
4-class cross-entropy). The instant gain grew monotonically as K fell, roughly linearly (vs the matched control, 732 set
at REF): Tiny K 0.5 -0.023%, K 0.2 -0.038%; Small -0.013% / -0.023%. Tiny K 0.2 (SM216 arm k2) is a GO at the free bar
(-0.0355% vs `sm204tio`), not enough for the stopping rule (0.05%). Two things were not measured:

1. **K below 0.2.** A straight line through SM216's points gives about -0.045% to -0.05% at K = 0 (Tiny, vs `sm204tio`).
2. **The product.** Tiny RWKV-Instant is not the Instant-Only model alone: the fork runs the instant ensemble
   `E = sigmoid(0.66 logit p_IO + 0.34 logit p_TH)` of `sm204tio` and the two-head `sm209tth` (D-1210-03). Only the
   Instant-Only member was changed.

**CPU pre-check (this evening, scratchpad, not committed).** SM216 arm k2 scored on the CPU at T24 with the per-review
dump on SM160's ensemble training users (100 planned; stopped after 32 users / 1.24M reviews because the CPU scorer of
the longest users went above the 6 GB per-process limit), combined with SM214's dumps of `sm204tio` and `sm209tth`:

| comparison (32 users, T24) | change [95% CI] |
|---|---|
| k2 alone vs `sm204tio` alone | -0.062% [-0.083, -0.040] |
| ensemble (k2 + `sm209tth`, w 0.66) vs the shipped ensemble | -0.040% [-0.053, -0.027] |
| the same, both weights refit (0.66 / 0.63) | -0.039% |

**About 65% of the Instant-Only gain survives the ensemble** (the two-head member's unchanged prediction pulls it back).
On the 732 set this predicts about -0.023% for the shipped product with k2 alone. So the obvious follow-up (K 0.1 / 0 on
the Instant-Only only, or a longer pass) can at best reach about -0.03% to -0.035% on the product: under the 0.05% bar
however well it goes. To have a chance at 0.05% on what ships, the two-head member must gain too.

## The question

**Does the recall-weighted loss on both Tiny instant models (the Instant-Only `sm204tio` and the two-head `sm209tth`)
lower the instant LogLoss of the shipped Tiny RWKV-Instant ensemble by at least 0.02% (free change, seed-checked),
ideally 0.05% (stopping rule D-1207-01), without moving the two-head's curve?**

## What the app uses the 4-class prediction for (why there are two grade guards)

`p_rating` (Again, Hard, Good, Easy) is part of the package interface and is used in the fork beyond the recall:
- shown as the button probabilities in the RWKV card diagnostics (`qt/aqt/rwkv_scheduler.py`,
  `_format_button_probabilities`, rescaled to the shown retrievability);
- weights the per-grade answer-time distributions into the expected answer time ("RWKV : Expected Answer Time",
  `AnswerTimePrediction::mixed_median_seconds`, `rslib/src/rwkv/answer_time.rs`) and the "recall within time" curve
  (`answer_time_recall_curve`: Hard, Good and Easy shares); the two-head model's own `button_probabilities` feed its
  answer-time head.

K = 0 gives the grade-given-pass part no gradient at all: the Hard / Good / Easy split then drifts with the trunk. So
besides SM216's guard on the 4-class cross-entropy (no worse than +0.5% vs the shipped model, point) this screen adds a
guard on the **grade-given-pass part alone: no worse than +1.0%** (point, 732 set at REF; SM216 k2 was +0.061%). Both
guards apply to every member (Instant-Only vs `sm204tio`, two-head vs `sm209tth`).

## Arms (pre-registered)

All extra passes: 5,000 gate users in `random.Random(seed)` order, phase A 500 users (head only), phase B 5,000 users,
AdamW, 2,750 steps, hard labels, no teacher, session inputs, max 81,920 reviews per user, `--workers 6
--memory-fraction 0.8`. Only base, K, seed (and kind) change.

| tag | base | recipe | K | seed | role |
|---|---|---|---|---|---|
| tc | `sm204tio` | Instant-Only extra pass (SM216 control, **reused**: rows on origin/sm216) | 1 | 2025 | IO matched control |
| tk2 | `sm204tio` | as tc (SM216 arm k2, **reused**; only its T24 dump is scored here) | 0.2 | 2025 | IO arm |
| **tk0** | `sm204tio` | as tc, `sm216_train.py --kappa 0` | 0 | 2025 | IO arm (pure binary recall loss) |
| **thc** | `sm209tth` | SM209 arm X2's two-head extra pass, curve weight 2, `sm217_train.py --kappa 1` | 1 | 2025 | TH matched control |
| **thk2** | `sm209tth` | as thc, `--kappa 0.2` | 0.2 | 2025 | TH arm |
| **thk0** | `sm209tth` | as thc, `--kappa 0` | 0 | 2025 | TH arm |
| seed b | as the pick's new members | same recipe | same | **2026** | seed check of the pick only |
| sk0 (optional) | `sm205sio` | Small Instant-Only extra pass, `--kappa 0` (SM216's Small command) | 0 | 2025 | runs only if the budget allows |

Curve weight 2 on the two-head arms keeps SM209 arm X2's recipe (the curve-protecting weight that made `sm209tth`).
Matched controls: tc for the Instant-Only arms (SM216, same tree, command, base and seed), thc for the two-head arms
(retrained here).

Order: smoke; tk2 T24 dump; tk0; thc; thk2; thk0; pick; seed b of the pick's new members; sk0 if it fits; read-out.
Folders (not committed): `wt/sm217/work/sm217-train/sm217-<tag>/`, dumps `wt/sm217/work/sm217-dump/e732/`.

**Why not the alternatives.**
- K 0.1 / 0 / a longer pass on the Instant-Only only: capped near -0.035% on the product (pre-check above). tk0 is
  in, as one arm.
- A longer (second) extra pass: SM216's stock extra pass moved nothing (+0.002%), so the pass length itself is not the
  lever; its effect is a guess and it would cost the two-head arms. Not in this screen.
- Small only: Small has no ensemble, but SM216's Small arms are half as large (K 0.2 -0.018%); K 0 extrapolates to about
  -0.03%: no chance at 0.05%. Kept as the optional last arm (free-bar candidate) if the budget allows.
- SM216's morning list (cool-down soups, a curve-head ensemble member, learned stacking, seven new show-time inputs)
  was ruled out on the CPU; nothing new has come in since (watched sources unchanged).

## G1: the matched-control check

- **Instant-Only arms:** SM216's G1 was **bitwise** (SM197's Small Instant-Only extra pass rerun through the same
  wrapper, 10 of 10 logged lines identical; origin/sm216 `gpu/check-ctl-sm216.json`). Same tree, same wrapper
  (byte-identical), so it is reused (proof P0); the matched control tc is SM216's own (same command and seed).
- **Two-head arms:** the new wrapper at K = 1 is SM209's wrapper bit for bit (proof P1a: every saved tensor and logged
  line equal, CPU); the matched control thc is retrained in this run with the arms' exact command and seed.

## Proofs (CPU, `sm217_check.py cpu` -> `check-cpu-sm217.json`; ALL OK before launch, 86 s)

- **P0 trees and inputs.** Both run trees at their commits and clean; sha256 of `sm204tio` (`2e2d8b16...`),
  `sm205sio` (`27311904...`), `sm209tth` (`ec767ed6...`), SM216's tk2 (`224010ca...`) and tc (`b26c561b...`);
  `sm216_train.py` here = origin/sm216's; SM216's G1 verdict bitwise; `wt/sm209`'s `sm209_train.py` = origin/sm209's. OK.
- **P1 the two-head wrapper on the real trainer path** (`sm209tth`, `--loss both`, users 2388 + 4676 x 600 reviews,
  both phases, CPU). (a) `--kappa 1 --curve-weight 2` = `sm209_train.py --curve-weight 2` bit for bit (tensors and 4
  logged lines), 0 patched calls; (b) K 0.2 and (c) K 0: run, finite losses, master differs, kappa recorded, the patched
  cross-entropy ran exactly once per `get_loss` (4 = 2 users x 2 phases). OK.
- **P2 what the patch computes.** (a) Synthetic logits (4,000 rows, incl. extremes) and labels: the patched per-row loss
  = K x CE4 + (1 - K) x the stock `binary_cross_entropy(clamp(1 - P(Again), 1e-5, 1 - 1e-5), y)`, max abs 0.0 at K 0,
  0.2, 0.5, 1. (b) One real batch through the stock `get_loss` of the FP32 `sm209tth` (user 2388, 318 query rows):
  the instant term at K 0 equals the stock binary LogLoss of `p_imm` exactly (0.0), the curve terms are identical at
  every K, the instant term is linear in K (2e-8); the grade-given-pass part is 70% of CE4 for this user. OK.
- **P3 the Instant-Only wrapper at K 0** (`sm204tio`, 2 users x 600): runs, finite, kappa 0.0 recorded, master differs
  from the stock trainer's. OK.
- **P4 report selftest.** From SM214's 732 dumps the ensemble code reproduces SM214's Tiny ensemble (`sm209tth` +
  `sm204tio`, w 0.66, T24) vs `sm204tio` alone: -0.0909% [-0.1004, -0.0813], 723 users; from origin/sm216 rows SM216's
  tk2 vs `sm204tio` (732 REF): -0.0355% [-0.0431, -0.0281], grade given pass +0.061%; curve rows readable. OK.
- **P5 data separation.** The 5,000 gate users overlap neither the 732 set, nor the 765 decisive users (sha256
  `3edad607...`), nor the 500 sealed final-test users; no smoke or proof user is sealed. OK.

## GPU smoke (`sm217_gpu_check.py` -> `gpu/check-gpu-sm217.json`, one ticket)

- **S1:** the K 0 extra pass on the longest gate user (6810), Tiny at 81,920 reviews, cap 0.8: the two-head wrapper from
  `sm209tth` (curve weight 2) and the Instant-Only wrapper from `sm204tio`. Exit 0, finite losses, peak <= 10,400 MiB,
  kappa recorded (two-head: curve weight 2, one patched call per `get_loss`).
- **S2:** the scorer with `--dump`, `sm204tio` and `sm209tth` together at T24 on 3 users of the 732 set: rows equal the
  committed T24 rows (origin/sm204, origin/sm209) within 1.5e-6, and the dumps equal SM214's (same reviews and labels,
  `p_instant` within 1e-6).

## Evaluation

SM197's scorer and flags, unchanged (`wt/sm195-run/scripts/small_model_heldout.py`, one model per ticket): `--inputs
e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets 0,1,3,5,9,16,32,128,300,1000`;
`SM179_INPUTS=session`, `PYTORCH_JIT=0`; memory cap 0.8, retry passes at 0.92 for memory only. Every Tiny model: the
732 set at REF (`w8+s8hx8`), the 765 decisive users at REF, and the 732 set at T24 (`w8+lr2.16.4q8x8`, the shipped Tiny
format) **with the per-review dump**. Shipped rows are the committed ones (origin/sm204 `io-lo`, origin/sm209 `x2`,
origin/sm216 `tc` / `tk2` / `sc`); shipped dumps are SM214's (`wt/sm214/work/ens/dump/e732`), checked by S2.

## Rule (pre-registered; `sm217_report.py`)

**Statistics.** Single model: SM203-SM216's (% of the review-weighted LogLoss sum, paired user bootstrap 2,000 draws,
`default_rng(0)`, 95% percentile CI), instant head or curve head ("ahead"). Ensemble: SM160 / SM214's,
`E = sigmoid(0.66 logit p_IO + 0.34 logit p_TH)` (logits clipped at 1e-7), summed per-review LogLoss vs the shipped
pair `sm204tio + sm209tth` at the same weight, same bootstrap, 732 set at T24, users with a row and a dump for all four
models (at least 715).

**Members.**
- **Instant-Only arm valid** (tk2, tk0): instant gain (<= -0.02%, CI upper < 0) on all three sets vs `sm204tio` AND vs
  the matched control tc; guards vs `sm204tio` (732 REF): 4-class CE <= +0.5%, grade given pass <= +1.0%.
- **Two-head arm valid** (thk2, thk0): curve vs `sm209tth` <= +0.02% (point) and CI upper <= +0.05% on all three sets;
  instant no worse than `sm209tth` (point <= 0) on all three sets; instant better than the matched control thc on the
  732 set at REF (point < 0, CI upper < 0: the loss helps, not the pass); guards vs `sm209tth`.
- `sm204tio` and `sm209tth` are always valid members (shipped).

**Pairs.** Every (IO, TH) with IO in {`sm204tio`, tk2, tk0} and TH in {`sm209tth`, thk2, thk0}, except the shipped
pair. **Pair GO (seed a):** both members valid, and the ensemble vs the shipped ensemble <= -0.02% with CI upper < 0.
**Pick:** the GO pair with the lowest change; ties (same to 0.001%) go to fewer changed models, then the larger K.

**Seed check.** The pick's new members are retrained with seed 2026 (same base, K, recipe) and scored the same way. The
seed-b pair (seed-b members in place of the seed-a ones) must be a GO too (members valid without the control
comparison, ensemble <= -0.02% and CI upper < 0). Verdict: **GO (seed-checked)**, **NO GO (seed b fails)**, **NO GO**
(no seed-a pair), or PENDING (missing rows or dumps, fewer than 720 / 743 / 715 users, dumps off their rows by more than
2e-6, or tk2's T24 rescoring off SM216's rows by more than 1.5e-6).

**Stopping rule D-1207-01:** a seed-checked GO counts as "a go of at least 0.05%" if the mean of its two seeds' ensemble
changes vs the shipped ensemble is -0.05% or better.

**Optional Small arm sk0:** SM216's rule (gains on all three sets vs the matched control sc and vs `sm205sio`) with both
guards; one seed only (a GO there is a candidate that needs a second seed before export).

**Report only:** every member's instant and curve tables vs the shipped model and vs its control (users better / worse,
cards with 128+ earlier answers, 4-class CE, grade given pass); each pair vs its own Instant-Only alone; the oracle
ensemble weight (grid step 0.05) on the 732 set; training reviews/s, minutes, peak memory.

**A GO is a candidate only.** Export (the answer-time head refit of a new two-head, the Tiny ensemble weight refit on
SM160's training users as in D-1208-02 / D-1210-03, fork) is its own step for the main session.

## Costs (always reported)

- **In the app:** none (same models, state, compute and format).
- **Training:** reviews/s, minutes and peak memory of every pass vs its matched control (speed budget: training >=
  0.8x). The loss change is a few elementwise ops on the query rows: SM216's K arms ran at 0.98-1.00x of their
  control. References: SM216 tc 82,507 reviews/s (45.0 min); SM209 X2 two-head about 81,600 reviews/s (45.5 min).
- **Replay:** unchanged (no model-shape or runtime change), so 1.0x.
- **8k 10-epoch ETA:** unchanged (the epoch trainer is not touched).

## Queue, budget, ETA

`launch-sm217-gpu.sh` runs detached (WMI hidden), one queue ticket per step (owner `sm217`, cap 0.8). Before every
ticket: STOP file, quiet windows (`sm135_block.py`), budget: used + expected <= `BUDGET_TOTAL` = **720 GPU minutes,
the hard cap**.

| step | expected GPU minutes |
|---|---|
| GPU smoke (S1 x 2 + S2) | about 5 (cap 20) |
| tk2 T24 dump | about 18 |
| tk0, thc, thk2, thk0: 4 x (pass about 46 + 3 scorings about 55) | about 405 |
| seed b of the pick's new members (0, 1 or 2 models) | 0 to about 200 |
| sk0 (only if used + 150 <= 720) | about 135 |
| **total** | **about 430 (no pick) to 630; with sk0 at most 720** |

Launch about 20:35 Thu 12-10. `SM217 seed a scored` about 03:45 Fri 12-11; `SM217 DONE` about 03:50 (no GO pair),
about 05:30 (one new member to seed-check; sk0 then about 07:45) or about 07:10 Fri (two new members; sk0 skipped).

## Risks

- **The two-head curve may move.** The grade-given-pass part may help the shared trunk learn memory strength; with less
  weight the curve could get worse. Curve weight 2 (SM209's protection) is kept, the curve rule is strict (+0.02%), and
  thk2 is the conservative arm.
- **K 0 may hurt the grade split** (the app shows it and uses it for answer times). The second guard (+1.0% on the
  grade-given-pass part) catches it; the pick prefers the larger K on ties.
- **The ensemble may absorb the gain** (pre-check: 35% lost with one member changed). That is the point of measuring
  the product; the single-model tables are reported too.
- **The extra pass on `sm209tth` repeats seed 2025's user order** (its own extra pass used it). The matched control thc
  has the same order, so the comparison stays clean; seed b uses 2026.
- **The extra-pass trainer is not bit-reproducible on the GPU** (SM202 / SM209 / SM210: first difference at 600-700
  users, 1e-5). The matched controls are retrained (thc) or come from the same tree and wrapper (tc); seed b measures
  the training noise of the pick directly.
