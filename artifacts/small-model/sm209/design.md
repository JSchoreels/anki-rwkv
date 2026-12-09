# Curve-weighted extra pass on the session-teacher Tiny (SM209): design

Written Wed 2026-12-09 about 08:30, before any GPU ticket and before any score of an arm (only the CPU proofs ran). Branch `sm209` (from `origin/main` `0e0f16d1`), worktree `C:/Users/jonat/workspace/wt/sm209`. Track: small model.

**No run-tree change.** The extra passes and all scoring run in SM197's run tree `C:/Users/jonat/workspace/wt/sm195-run` (`7b7a86c7`, clean, unedited). The bases sit in SM183's / SM207's run tree `C:/Users/jonat/workspace/wt/sm179-run` (`cd220759`, clean; nothing runs there). The one new piece of code is `sm209_train.py` in this branch: it imports the run tree's `scripts/sm195_train.py` unchanged and, only when `--curve-weight W` is not 1, sets the existing `curve_loss_weight` attribute (SM57's option in `expertium/model/variant_model.py`) of the model after the trainer builds it.

## Why this screen (picked 12-09 under the stopping rule D-1207-01)

Week 50 has no go of at least 0.05% yet. The best open lead is the six-layer Tiny two-head with session inputs cooled down with the session-aware teacher, Big with session inputs (SM207 arm T). Against the next-family Tiny two-head (SM183 + SM197's extra pass, `sm197tth`) it is already better on instant by 0.08% (732 set at REF) to 0.10% (decisive users), with two seeds, but it lost the curve head's limit by a hair: +0.0225% [-0.0033, +0.0531] on the 732 set and +0.0222% [+0.0024, +0.0462] on the decisive users (limit +0.02%, CI upper +0.05%). Two things were never done to it:

1. **The extra pass the next family uses.** SM207 compared arm T (two cool-down passes) with the next family's model, which has one more pass (SM197: -0.135% instant, -0.010% curve on SM183). Arm X1 gives arm T the same extra pass, so the comparison is matched pass for pass.
2. **More weight on the curve during that pass.** SM50 found neither head under-trained when the trunk is frozen, so the remaining gap is in the shared trunk; how the trunk splits its capacity between the heads matters (an Instant-Only model, curve weight 0, is 0.29% better on instant than the two-head, SM183). The curve loss weight (`curve_loss_weight`, SM57) has never been raised above 1 for a two-head. Arm X2 doubles it during the extra pass: the instant head has about 0.08-0.10% of margin to give back, the curve head needs only about 0.003-0.03%.

**Why not the obvious alternatives.**
- A partial teacher weight in the cool-down: the curve is best near today's 0.5 (SM59: 0.9 and 1.0 were worse on both heads; SM203: 0 costs +0.06% curve), and a lower weight costs curve, which is the head that fails.
- The teacher on the curve head only: already no go (SM204 arm C, curve +0.05%).
- A new teacher export or a new cool-down: 300-500 GPU minutes per arm before any extra pass; this screen reuses SM207's finished checkpoints (two seeds each) and costs about 46 minutes of training per model.
- Ideas outside the teacher line (IDEA_SCOUTING / ACCURACY_IDEAS): the open ones are speed tracks or capacity changes with no 0.05% prior, or need multi-day trainings (the six-layer Tiny with a shared writer was stopped on speed, D-1205-01).

## Arms (pre-registered)

Every arm is SM197 tth's extra pass: `sm195_train.py --arm ctl --arch w64-c1-d2p1u1 --loss both --source user_id:0 --max-reviews 81920 --seed 2025 --workers 6 --memory-fraction 0.8` (5,000 gate users in `random.Random(2025)` order; phase A 500 users with the trunk frozen, phase B 5,000 users; AdamW, 2,750 steps, hard labels, no teacher), with session inputs. Only the base and the curve weight change.

| arm | base (sha256) | curve weight | trainer | what it answers |
|---|---|---|---|---|
| **c1** (G1, the control) | six-layer Tiny two-head with session inputs (SM183), `sm183-th-ses-p2` (`39e59bb3...`) | 1 | the run tree's `sm195_train.py` itself, SM197's command | reproduces the next-family `sm197tth` (`aac37db7...`) |
| **X2** `x2`, `x2-s2` | SM207 arm T, seed 2025 `sm207-th-t187-p2` (`b3146611...`) and seed 2026 `sm207-th-t187-s2-p2` (`052c00dc...`) | **2** | `sm209_train.py --curve-weight 2` | the candidate: session teacher + extra pass + curve weight |
| **X1** `x1`, `x1-s2` | the same two SM207 arm T seeds | 1 | `sm209_train.py --curve-weight 1` (= the stock path bit for bit, K1a) | session teacher + extra pass, matched to the next family pass for pass |
| **C2** `c2` | SM183 (as c1) | **2** | `sm209_train.py --curve-weight 2` | the curve weight alone on the next family's own path |

- **Order:** smoke, G1 (c1), X2 (both seeds), X1 (both seeds), C2.
- **Seeds:** the X arms are the seed mean over SM207's two cool-down seeds (each user's LogLoss x reviews averaged), with the same extra-pass seed 2025. C2 is one seed; the extra-pass seed noise is at most 0.0075% (SM191, measured on this recipe), so the 0.02% bar applies without a second seed. No second seed is planned.
- **Folders** (git-ignored): `C:/Users/jonat/workspace/wt/sm209/work/sm209-train/sm209-{c1,x2,x2-s2,x1,x1-s2,c2}/`.

## G1: the matched control

`c1` reruns SM197 tth's extra pass with SM197's trainer, tree, base, seed and command, before any changed arm. `sm209_check.py ctl` compares it with SM197's own run (`gpu/train-sm197-tth-ctl.out` in `wt/sm197`, 55 logged lines; master sha256 `aac37db7...`) -> `gpu/check-ctl-sm209.json`:
- **bitwise:** the master's sha256 equals `sm197tth`'s and every logged line (phase, users, steps, loss, curve, learning rate) is identical. The committed `sm197tth` rows are then the rule control.
- **near:** the extra-pass trainer is not guaranteed bit-reproducible on the GPU (SM202 measured a same-seed retrain at +0.003% on the rows). If the master differs but the run is complete (5,500 users), every logged line has the same phase, users, steps and learning rate, and the phase-A losses are within 1e-3 of SM197's, then `c1` is scored and becomes the rule control (a retrained matched control); `c1` vs `sm197tth` is reported.
- **fail:** anything else. The launcher stops (`SM209 STOP`).

## Proofs (CPU, `sm209_check.py cpu` -> `check-cpu-sm209.json`; ALL OK before launch, 40 s)

- **K0 trees and inputs.** `wt/sm195-run` `7b7a86c7` and `wt/sm179-run` `cd220759` are clean; the sha256 of the three bases, of `sm197tth`, and of SM207's two row files are as above; SM197's log has its 55 lines. OK.
- **K1 the wrapper on the real trainer path** (SM207 arm T base, `--loss both`, users 2388 and 4676 x 600 reviews, both phases, CPU). OK.
  - (a) `--curve-weight 1` = the run tree's `sm195_train.py` bit for bit: every saved tensor and all 4 logged lines equal.
  - (b) `--curve-weight 2` runs, every logged loss is finite, the master differs from (a), and `result.json` records `curve_loss_weight` 2.0.
- **K2 what the weight does** (user 2388, 600 reviews, the trainer's own `load_user`, FP32 master, eval). The loss at weights 0 / 1 / 2 is 0.45950 / 0.71217 / 0.96483: linear in the weight (relative error 1.7e-7). The instant term (0.45950) and the curve term (0.25266) are the same at every weight. So only the curve terms' share of the training loss changes: 35% at weight 1, 52% at weight 2. OK.
- **K3 report selftest.** From SM207's rows and SM197's committed rows, the report reproduces SM207's arm T vs `sm197tth`: -0.0823% [-0.1114, -0.0570] instant and +0.0225% [-0.0033, +0.0531] curve (732 set, REF), decisive curve +0.0222% [+0.0024, +0.0462]. It also reproduces SM197's -0.135% [-0.171, -0.102] instant / -0.010% curve. Under this rule that model reads "NO GO (instant gains, curve worse than the limit)". OK.
- **K4 data separation.** The extra pass's 5,000 gate users are a subset of the final-tier training users and overlap neither the 732 set, nor the 765 decisive users (sha256 `3edad607...`), nor the 500 sealed final-test users. No proof or smoke user is sealed. OK.

## GPU smoke (`sm209_gpu_check.py` -> `gpu/check-gpu-sm209.json`, one ticket)

- **S1:** the curve-weight-2 extra pass on the longest gate user (6810) at 81,920 reviews, from the SM207 arm T base, cap 0.8. It must give a finite loss, a peak of at most 10,400 MiB, and record weight 2.0.
- **S2:** the scorer reproduces committed rows on 3 users of the 732 set, both heads, within 2e-5 at REF and 2e-4 at T24. The rows checked: `sm197tth` at REF and T24 (SM197's rows), and SM207 arm T seed 2025 at REF (SM207's rows).

## Evaluation

SM197's scorer and flags, unchanged (`wt/sm195-run/scripts/small_model_heldout.py`, one model per ticket):
- flags `--inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets 0,1,3,5,9,16,32,128,300,1000`;
- environment `SM179_INPUTS=session`, `PYTORCH_JIT=0`;
- arch `expertium:w64-c1-d2p1u1`;
- memory cap 0.8, then retry passes at 0.92, for memory only.

Sets: the 732 set (723 users) at REF `w8+s8hx8` and at T24 `w8+lr2.16.4q8x8` (Tiny's shipped state format), and the 765 decisive users at REF.

## Rule (pre-registered; `sm209_report.py`)

**Statistic** (SM203 / SM207's, unchanged). For each head (instant `instant`, curve `ahead`): % = 100 x (sum over users of LogLoss x reviews of the arm / the same of the control - 1). It uses the benchmark rows, a paired user bootstrap (2,000 draws, numpy `default_rng(0)`) and a 95% percentile CI, on the rule users (a finite row on both heads for every model, equal benchmark sizes). Each arm is compared with the rule control CTL: `sm197tth` (committed rows) if G1 is bitwise, otherwise the retrained `c1`.

**Bar.** Every arm is a **free** change: the same parameters, state and compute in the app, and the extra pass costs the same as the next family's. The SM187 replay targets already exist (SM207). So the bar is **0.02%** (D-1202-01 / D-1202-07).

- **A head gains on a set:** change <= **-0.02%** and CI upper bound < 0.
- **A head is no worse on a set:** change <= **+0.02%** and CI upper bound <= **+0.05%**.
- **GO** for an arm if one head gains on all three sets (the 732 set at REF, the 732 set at T24, the decisive users at REF) and the other head is no worse on all three. A gain that costs the other head beyond its limit is a NO GO, labelled with the failing head. **PENDING** (exit 2): fewer than 720 rule users on the 732 set or 743 on the decisive users, a non-finite row, or a missing scoring.
- **Stopping rule D-1207-01:** a GO counts as a "go of at least 0.05%" if its gaining head changes by -0.05% or more on the 732 set at REF. The report writes this flag next to each GO.
- **Which model the next family would take** if several arms GO: the one with the lowest sum (instant + curve change) on the 732 set at REF; a tie goes to X1 (the simpler recipe). A GO is a candidate only; the export (fork, answer-time head refit, ensemble weight) needs its own step.

**Report only:**
- X1 and X2 vs SM207 arm T (what the extra pass adds after the session-teacher cool-down);
- X2 vs X1 (the curve weight on the session-teacher path);
- X1, X2, C2 vs SM183;
- `c1` vs `sm197tth` (if `c1` was scored);
- X1, X2, C2 vs `sm197tth` (when CTL is `c1`);
- each X seed alone;
- the format cost T24 vs REF;
- cards with 128+ earlier answers;
- users better / worse;
- training speed.

**Not measured here.** The Tiny instant ensemble (two-head instant head + `sm204tio`, weight 0.70) is not rescored. If an arm GOes on instant, the ensemble weight is refit at export, as in D-1208-02.

## Costs (always reported)

- **In the app:** none.
- **Training:** reviews/s, minutes and peak memory of every extra pass against SM197 tth's (81,589 reviews/s, 45.5 min, peak 8,066 MiB). The same speed is expected: the curve weight is one scalar in the loss. Speed budget: training >= 0.8x.
- **8k 10-epoch ETA:** unchanged (the epoch trainer and its recipe are not touched; Tiny 25.1 h with deterministic mode on).
- **GPU minutes** per ticket.

## Queue, budget, ETA

`launch-sm209-gpu.sh` runs detached (WMI hidden), one queue ticket per step (owner `sm209`, cap 0.8). Before every ticket it checks the STOP file, the quiet windows (`sm135_block.py`) and the budget: used + expected <= `BUDGET_TOTAL` = **720 GPU minutes, the hard cap**.

| step | expected GPU minutes |
|---|---|
| GPU smoke (S1 + S2) | about 10 (cap 15) |
| G1: c1 extra pass | about 46 (cap 60) |
| c1 scoring (only if G1 is "near") | about 55 |
| X2: two extra passes + scoring | 2 x (46 + 55) |
| X1: two extra passes + scoring | 2 x (46 + 55) |
| C2: one extra pass + scoring | 46 + 55 |
| **total** | **about 560 (G1 bitwise) to 615 (G1 near)** |

GPU idle since about 07:28 Wed 12-09. Launch about 09:00: `SM209 X2 scored` about 13:00-13:30, `SM209 DONE` about 18:30-19:30 Wed 12-09.

## Risks

- **The curve weight may not move the curve in a short pass.** X1 still tells whether the session-teacher route plus the extra pass closes the curve gap on its own. C2 tells whether the weight moves the curve at all on the known path.
- **The instant head may give back more than its margin.** Then X2 reads "NO GO (curve gains, instant worse than the limit)" or plain NO GO. That is still the first measurement of curve weighting on a two-head.
- **The G1 control may not reproduce bit for bit** (a GPU-nondeterministic trainer). Covered by "near" (a retrained, scored matched control) and its logged-line check.
- **SM207's rows are not committed.** The report reads them from `wt/sm207` with their sha256 pinned. The read-out should commit them to `sm209` if they are used.
