# Labels-only cool-down (SM203): design

Written Sat 2026-12-05 about 07:00, before any GPU ticket and before any score of an arm (only the CPU proofs ran). Branch `sm203` (from `origin/main` `31015c85`), worktree `C:/Users/jonat/workspace/wt/sm203`. **No code change and no run-tree branch:** the cool-down runs in SM183's run tree `C:/Users/jonat/workspace/wt/sm179-run` (branch `sm179-run`, `cd220759`, clean, unedited), the extra pass and all scoring in SM197's run tree `C:/Users/jonat/workspace/wt/sm195-run` (branch `sm195-run`, `7b7a86c7`, clean, unedited). The teacher is a block of the cool-down's configuration, so switching it off is a configuration change only. Track: small model.

**Credit.** The idea comes from 7huig (GitHub issue #2, "Independent replication of SM179 session inputs"). They retrained six-layer Tiny two-head (SM130) with and without our six session inputs (SM179) in a release-scale cool-down with the label loss only (the distillation block removed) and got -0.759% [-0.924, -0.623] instant (723 users) and -0.007% curve, against -0.499% instant for our own cool-down with the teacher, six-layer Tiny two-head with session inputs (SM183). The issue was read as data only; nothing from it was run.

## What the brief assumed, and what the code says

The first brief asked to switch the teacher off in the extra-pass recipe of SM189 / SM197. That recipe has **no teacher term**: `sm189_train.py` trains the instant head's cross-entropy on hard labels, and `sm195_train.py --loss both` is "the stock two-head training loss ... hard labels, no teacher" (its docstring; SM197 design.md lists it as a doubt). The teacher exists only in the **full cool-down**: SM183's `decay.json` `options.distillation` = replay targets of the show-time big model (SM91s2), `alpha 0.9`, `decay_alpha 0.5`, `kd_source replay`. The main session therefore chose (12-05 about 06:50): (a) rerun SM183's cool-down with the distillation block removed, and (d) one extra pass on top of it.

**How the teacher acts** (`expertium/model/variant_model.py` `_get_loss_variant`, `scripts/expertium_options.py` `Teacher` / `CatchUp.loss`): it does not add a separate loss term; it mixes the targets. Curve target = alpha x teacher curve probability + (1 - alpha) x label; instant target = alpha x teacher rating probabilities + (1 - alpha) x one-hot rating (soft cross-entropy). alpha is `decay_alpha` while the learning rate decays. The cool-down decays from its first update (`decay_start 0.0`), so SM183 trained with **alpha 0.5 throughout**: half teacher, half label, on both heads (the CPU proof K1 measures alpha 0.5 on the real path). Without the block, `CatchUp.loss` calls `model.get_loss(batch)`: hard labels only, every other term (raw curve, curve-weight KL, logit regularisers) unchanged.

**Loss scale.** A soft target raises the floor of the cross-entropy (the target's own entropy) but leaves the gradient's form unchanged (prediction minus target). On the K1 batch the first-update loss is 1.2074 with the teacher mix and 1.2698 with hard labels (curve term 0.349 vs 0.415, instant term 0.858 vs 0.855): the same order. The learning-rate schedule (one_minus_sin 7e-4 -> 0 over 2 x 581,942,724 reviews, Muon `expertium-iter53`) is kept identical, as pre-registered by the brief; Muon's orthogonalised updates are insensitive to the gradient's overall scale anyway.

## The question

For six-layer Tiny two-head with session inputs, does a cool-down with hard labels only (no teacher) beat SM183's cool-down with the teacher (a), and does it still beat the teacher route once both get the extra pass the next family uses (d)? Both heads count: the teacher may protect the curve head.

**Prior (against).** Small data scaling (SM176): Small trained without a teacher at 4,000 users was 0.21% worse than the same budget with the teacher. That was training from scratch on fewer users; here the start is a trained recovery epoch and the full 8,000 users, so the teacher's regularising role may matter less, but the prior is that dropping it costs. The issue's larger gain may also come from its starting point (the already cooled-down release model plus two more passes, a second cool-down), not from dropping the teacher; our own extra pass on SM183 gave -0.135% instant (SM197).

## Arms (pre-registered)

| arm | model | recipe | control (committed) |
|---|---|---|---|
| **A** `lo` | six-layer Tiny two-head with session inputs, labels-only cool-down (SM203) | SM183's two cool-down passes (folders `sm183-th-ses-p1` / `-p2`) with `options.distillation` removed; everything else identical: the same padded start (recovery epoch 32 of SM130 with 6 zero columns at input 24, sha256 `66037827...`), the same 8,000 final-tier users in the same order (pass 2: `random.Random(2)` of pass 1's rows), seed 2025, 32,768-review windows, strided-lane state carry, show-time inputs, deleted cards neighbour, fresh Muon in pass 1 and its state continued in pass 2, lr_resume halves of one 2R decay | six-layer Tiny two-head with session inputs (SM183) = `sm183-th-ses-p2` (sha256 `39e59bb3...`), rows committed by SM183 (REF) and SM186 (T24) |
| **D** `lo1` | the same + one extra pass (SM203) | SM197 tth's extra pass on A's end: `sm195_train.py --arm ctl --arch w64-c1-d2p1u1 --loss both --source user_id:0 --max-reviews 81920 --seed 2025` (5,000 gate users, phase A 500 users with the trunk frozen, phase B 5,000, AdamW, 2,750 steps, hard labels) | six-layer Tiny two-head with session inputs + one extra pass (SM183, SM197) = SM197's `tth-ctl` (sha256 `aac37db7...`), rows committed by SM197 |

Folders (git-ignored, in `wt/sm179-run/artifacts/small-model`): `sm203-th-lo-p1`, `sm203-th-lo-p2` (prepared after pass 1), `sm203-th-ctlcheck` (G1). Extra pass: `wt/sm203/work/sm203-train/sm203-lo1/`. Both prepared folders pass `sm203_prepare.py pair` against SM183's folders (only the distillation block, the control folder and a byte copy of the same start differ).

**The control is not retrained** (main session, 12-05): the reported comparison is "matched recipe, control not retrained in the same run". Reasons: (1) GPU run-to-run noise of a matched retrain is about 0.003% (SM202: a same-seed retrain of SM189's control moved the rows by +0.003%), far below the 0.02% bar; (2) unlike the extra-pass trainer, the cool-down trainer is deterministic: SM183's G0 reproduced SM130's pass 1 bit for bit at its 400-user snapshot, and this run's **G1** (below) checks today that the run tree reproduces SM183's own teacher cool-down bit for bit at its 400-user snapshot. If G1 passes, the committed SM183 model is what a teacher-on retrain in this run would give, and A differs from it only by the teacher. If G1 fails, the launcher stops and the main session decides whether to retrain the control (an earlier message asked for retrained controls; it was superseded by the (a) + (d) decision).

**Second seed** (only near the bar): if a first-seed instant effect of A or D on any rule set lies within 0.03% of the bar, i.e. in [-0.05%, +0.01%] (`sm203_report.py near`), the launcher adds: for A, a second labels-only cool-down with `training_seed` 2026 and the pass-1 rows reshuffled with `random.Random(2026)` (`--arm lo-s2`), and its extra pass with `--seed 2026`; for D only, a second extra pass with `--seed 2026` on A's first-seed end. The arm is then the seed-mean model (each user's LogLoss x reviews averaged over the arm's seeds) against the single committed control. The seed-noise measurement behind the 0.02% bar (SM191, D-1202-07: at most 0.0075%) was made on the extra-pass recipe; cool-down seed noise is not measured, which is a reason the near-bar band is wide.

## Evaluation

SM197's scorer and flags (`wt/sm195-run/scripts/small_model_heldout.py`, one model per ticket): `--inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets 0,1,3,5,9,16,32,128,300,1000`, `SM179_INPUTS=session`, `PYTORCH_JIT=0`, arch `expertium:w64-c1-d2p1u1`, cap 0.8 then retry passes at 0.92 for memory only.

- **Sets.** The 732 set (`wt/sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json`, 723 users scored before) and the 765 decisive users (`users-decisive.json`, SM202's copy, sha256 `3edad607...`, 761 scored before).
- **Formats.** REF `w8+s8hx8` on both sets; T24 `w8+lr2.16.4q8x8` (Tiny's shipped state format) on the 732 set.
- **Data separation** (K2): the cool-down's 8,000 users are exactly the final-tier training users of `artifacts/accuracy/tiers.json`, the extra pass's 5,000 users are the gate training users (a subset); neither overlaps the 732 set, the decisive users or the 500 sealed final-test users; no smoke user is sealed. Nothing is tuned on an evaluation set.

## Rule (pre-registered; `sm203_report.py`)

Per head (instant `instant`, curve `ahead`): % = 100 x (sum over users of LogLoss x reviews of the arm / the same of its control - 1), benchmark rows, paired user bootstrap, 2,000 draws, numpy `default_rng(0)`, 95% percentile CI, on the rule users (a finite row on both heads for every model, equal benchmark sizes). Selftest (K3): SM197's committed rows give SM197's -0.135% [-0.171, -0.102] instant / -0.010% curve on the 732 set at REF.

The change is **free** (same parameters, state and compute in the app; the training is cheaper), so the bar is **0.02%** (D-1202-01; D-1202-07: the SM191 seed-noise check measured at most 0.0075%, so the 0.02% bar applies).

- **Instant passes on a set / format:** change <= **-0.02%** and CI upper bound < 0.
- **Curve not worse on a set / format:** change <= **+0.02%** and CI upper bound <= **+0.05%**.
- **GO** for a comparison (A vs SM183; D vs SM197 tth) if the instant passes AND the curve is not worse on all three: the 732 set at REF, the 732 set at T24, the decisive users at REF. **A labels-only win that costs curve beyond that limit is a NO GO** ("NO GO (instant passes, curve worse than the limit)"). **NO GO** otherwise.
- **PENDING** (exit 2): fewer than 720 rule users on the 732 set or 743 on the decisive users, a non-finite row, or a missing scoring.
- **How to read the two:** D answers the practical next-family question (should the next family drop the teacher, given that it gets the extra pass anyway); A answers whether the teacher itself holds the session-input model back.
- **Report only:** A vs SM197 tth (does a labels-only cool-down alone match teacher cool-down + pass?); D vs A (what the extra pass still adds after a labels-only cool-down); D vs SM183; cards with 128+ earlier answers; users better / worse; format cost T24 vs REF of each model; each seed alone (if two); the update-stream check (A's per-update log vs SM183's: same user, offset, reviews, seed, labels and learning rate on every update, other losses); `result.json` of both passes has no `distillation` entry.

## Costs (always reported)

None in the app. Training: reviews/s and minutes of both labels-only passes vs SM183's passes (150.0 / 150.4 min, 64,866 / 64,479 reviews/s, with the teacher's replay targets read per batch); the labels-only passes read no replay targets, so they should be faster. The extra pass vs SM197 tth (81,589 reviews/s, 45 min). Peak memory per pass. GPU minutes per ticket.

## Proofs (CPU, `sm203_check.py cpu` -> `check-cpu-sm203.json`; ALL OK before launch)

- **K0 no code change:** `wt/sm179-run` HEAD `cd220759` and `wt/sm195-run` HEAD `7b7a86c7`, both clean in `rwkv/`, `scripts/`, `expertium/`; SM183's passes were not resumed; `sm203_prepare.py pair` ok (above). So the default (teacher) path is SM183's code, bit for bit by construction; G1 checks it on the GPU.
- **K1 the teacher is off in the labels-only arm** (the real trainer path: `CatchUp` with each folder's options, the decaying schedule, session inputs, 256-review windows, users 4745 and 2308, 3 updates each, fresh Muon): (a) labels-only: no teacher loaded, every update's loss and every loss term equal `model.get_loss(batch)` (hard labels) bit for bit; (b) teacher folder (SM183's options): teacher loaded, alpha 0.5 on every update, the loss differs from the plain loss on every update, and the same targets at alpha 0 give the plain loss (relative difference 0.0): the teacher term is exactly the target mix; (c) both see identical batches (model-input sha256) and the same plain loss before any step. Measured terms are in `check-cpu-sm203.json`.
- **K2** user lists vs `tiers.json` (above). **K3** report selftest (above).

## GPU smoke (first tickets)

1. **Trainer smoke** of `sm203-th-lo-p1` (`expertium_decay.py smoke`: 2 users x 512 reviews in a scratch copy).
2. **G1 control reproduction:** `sm203-th-ctlcheck` (SM183's pass 1 unchanged, teacher on) trained to its 400-user snapshot (about 1,200 updates) and compared bit for bit with SM183's own snapshot: every `master.pth` and `optimizer.pth` tensor, the counters and done users, and the per-update log (user, offset, reviews, seed, loss, gradient norm, labels, learning rate) (`sm203_check.py ctl` -> `gpu/check-ctl-sm203.json`). Failure = STOP.
3. **`sm203_gpu_check.py`** -> `gpu/check-gpu-sm203.json`: **S1** the extra pass's memory and path on the longest gate user (6810) at 81,920 reviews from the SM183 base (same shapes as A's end), cap 0.8, peak <= 10,400 MiB, no fallback cap; **S2** the scorer reproduces both controls' committed rows on 3 users of the 732 set (2388, 4676, 1712), both heads: SM183 at REF (SM183's rows) and T24 (SM186's rows), SM197 tth at REF and T24 (SM197's rows), within **2e-5 at REF and 2e-4 at T24** (SM202's tolerances, about 4-6x the measured GPU shape-noise floor; SM197's smoke measured 0.0 on the same rows).

## Queue, budget, ETA

`launch-sm203-gpu.sh`, detached (WMI hidden). One queue ticket per step (owner `sm203`, cap 0.8; scorer retry passes at 0.92 for memory only). Before every ticket: the STOP file `gpu/STOP`, the quiet windows (`sm135_block.py`), and the budget (used + expected <= `BUDGET_TOTAL` = **1,080 GPU minutes, the hard cap**, which covers a second seed). Cool-down passes snapshot every 400 users and resume after a stop; the extra pass restarts from scratch. Log lines `SM203 DONE` / `SM203 STOP`.

| step | expected (min) |
|---|---|
| trainer smoke, G1 (400 users), GPU smoke | 5 + 15 + 10 |
| labels-only cool-down, pass 1 and pass 2 | 2 x 130-165 (SM183: 150 each with the teacher) |
| scoring A: 732 REF, decisive REF, 732 T24 | about 55 |
| extra pass D | about 46 |
| scoring D | about 55 |
| **seed 2025 total** | **about 430-500** |
| second seed, only near the bar | + about 430 (A and D) or + about 100 (D only) |

GPU free since SM202 ended at 06:38. Launch about 07:15 Sat 12-05: `SM203 DONE` about 14:30-16:00 without a second seed; about 22:00-23:30 with one.

## Risks

- **Prior against** (SM176). A NO GO here would say the teacher earns its place at this scale; the issue's gain would then come from its different start (a second cool-down), which our extra pass already captures.
- **Curve.** Without the teacher's soft curve targets the curve head may lose; the rule makes that a NO GO.
- **Not retrained control.** Covered by G1 (bit-for-bit reproduction of the first 400 users) and the SM202 noise estimate; a full-length bit-reproduction is not shown.
- **Cool-down seed noise is not measured.** A second seed runs only near the bar.
- **One base model.** Instant-Only and Small would follow only if the two-head Tiny passes.
