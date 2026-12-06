# A teacher with session inputs (SM207): design

Written Sun 2026-12-06 about 12:10, before any GPU ticket and before any score of an arm (only the CPU proofs ran). Branch `sm207` (from `origin/main` `86ce0311`), worktree `C:/Users/jonat/workspace/wt/sm207`. Track: small model.

Run trees (all unedited, so no run branch is needed):
- **Cool-downs:** SM183's run tree `C:/Users/jonat/workspace/wt/sm179-run` (`cd220759`, clean), as SM203 and SM204 arm I.
- **Replay targets:** `C:/Users/jonat/workspace/wt/sm187-run` (`05c20ad5`, clean). This is the tree that scored Big with session inputs (SM187) and Big Instant-Only with session inputs (SM188), and its `scripts/sm11_replay_export.py` is the same blob as at `b081a802`, the commit that built the old targets (SM118).
- **Scoring:** SM197's scorer tree `C:/Users/jonat/workspace/wt/sm195-run` (`7b7a86c7`, clean), as SM204.

## Where this comes from (SM203, SM204)

Our Small and Tiny cool-downs mix the targets 50/50 with a Big teacher (replay targets, `decay_alpha` 0.5). The teachers are:
- the show-time big model (SM91s2) for the two-head models (`artifacts/cache/kd-replay/sm91s2-big-showtime-final8k-neighbour-e2s`);
- the Big Instant-Only model (SM99) for the Instant-Only models (`.../sm99-big-inst-final8k-neighbour-e2s`).

Neither teacher has the session inputs. What removing it did:
- **Labels-only cool-down of the six-layer Tiny two-head with session inputs (SM203):** instant -0.25% on all three sets, but curve +0.06% (+0.10% on the decisive users). NO GO.
- **SM204 arm C, the teacher on the curve head only:** instant -0.28%, curve +0.0518% [+0.0271, +0.0821] (732 set at REF, two seeds). NO GO.
- **SM204 arm I, the labels-only cool-down of the six-layer Tiny Instant-Only with session inputs:** instant -0.1985% [-0.2544, -0.1477] (732 set at REF), -0.1972% (T24), -0.1922% (decisive users). GO. It replaces the next-family Tiny Instant-Only.

**Hypothesis.** The teacher is session-blind, so its rating probabilities pull the student's instant head toward session-blind predictions. That costs instant LogLoss, while its curve targets still help the curve head. A teacher that reads the same session inputs should keep the curve help without the instant cost:
- Big with session inputs (SM187, two-head) for the two-head student;
- Big Instant-Only with session inputs (SM188) for the Instant-Only student.

Both are in the fork's next family (`qt/aqt/rwkv_inference/sm187|sm188`). Their checkpoints have the export's sha256:
- SM187: `wt/sm179-run/artifacts/small-model/sm187-big-ses/expertium/big-showtime/master.pth`, sha256 `88d28830...`;
- SM188: `.../sm188-big-ses-e2/expertium/big-inst/master.pth`, sha256 `2f8d94ea...`.

## Arms (pre-registered)

| arm | model | recipe | rule control (committed) |
|---|---|---|---|
| **T** `th-t187` | six-layer Tiny two-head with session inputs, cooled down with the teacher Big with session inputs (SM187) | SM183's two-head cool-down (`sm183-th-ses-p1` / `-p2`). Only `options.distillation.teacher` (SM91s2 -> SM187) and `.replay` (the new SM187 targets) change; alpha 0.9 / `decay_alpha` 0.5 / `kd_source` replay are unchanged. Also unchanged: the padded start (sha256 `66037827...`, byte-copied), the 8,000 final-tier users in the same order (pass 2: `random.Random(2)` of pass 1's rows), seed 2025, 32,768-review windows, strided-lane carry, show-time inputs, deleted cards neighbour, fresh Muon in pass 1 and its state continued in pass 2, and the halves of one 2R one_minus_sin decay (7e-4 to 0) | six-layer Tiny two-head with session inputs (SM183) = `sm183-th-ses-p2` (sha256 `39e59bb3...`); rows REF by SM183 (732 set, decisive users), T24 by SM186 |
| **I2** `io-t188` | six-layer Tiny Instant-Only with session inputs, cooled down with the teacher Big Instant-Only with session inputs (SM188) | SM183's Instant-Only cool-down (`sm183-io-ses-p1` / `-p2`) with the teacher SM99 -> SM188 and its new targets; everything else identical (start sha256 `9f850726...`, `curve_loss_weight` 0.0) | six-layer Tiny Instant-Only with session inputs, labels-only cool-down (SM204 arm I) = `sm204-io-lo-p2` (sha256 `2e2d8b16...`), the model that replaces the next-family Tiny Instant-Only; rows by SM204 (all three sets) |

- **Order:** T first, then I2 (main session, 12-06).
- **Folders** (`wt/sm179-run/artifacts/small-model`, git-ignored): `sm207-th-t187-p1/-p2` and `sm207-io-t188-p1/-p2`.
- **Pair check:** every folder passes `sm207_prepare.py pair` against SM183's folder of the same chain and pass. Only `distillation.teacher`, `distillation.replay`, the control dir and a byte copy of the same start may differ, plus the seed and row order of a second seed.

**Why not SM188's rating targets inside arm T.** A two-head arm with SM187's curve targets and SM188's instant targets would need a code change: the replay trainer reads one target folder for both columns. It would also need one more two-pass cool-down (about 300 GPU minutes). Arm I2 already tests SM188 where it is the natural teacher (Instant-Only to Instant-Only, as SM99 was), and a third cool-down plus second seeds would not fit the cap.

**Controls are not retrained** ("matched recipe, control not retrained in the same run", as SM203 and SM204). The evidence that the run tree reproduces them is reused, not rerun:
- **Two-head:** SM203's G1 reproduced SM183's two-head pass 1 bit for bit over 1,189 updates in `wt/sm179-run` `cd220759`. SM204's G1c reproduced it again (in `wt/sm204-run`, whose default path is `cd220759` bit for bit).
- **Instant-Only:** SM204's G1 reproduced SM183's Instant-Only pass 1 to its 400-user snapshot in `wt/sm179-run` `cd220759` (`origin/sm204` `gpu/check-ctl-io-sm204.json`).
- **Arm I2's control (SM204 arm I)** was itself trained in `wt/sm179-run` `cd220759`, so it is the same recipe in the same tree without the teacher.
- **The launcher refuses** a tree that is not at its commit or has source edits. The report's update-stream check compares every update of each arm with SM183's (user, offset, reviews, seed, labels, learning rate).

**Second seed** (only near the bar, as SM204; `sm207_report.py near`, after both arms' first seed):
- **When it is due:** for an arm, some read head on some rule set lies within 0.03% of its limit (instant in [-0.05%, +0.01%]; for T also curve in [-0.01%, +0.05%]), and no head on any set is a clear fail beyond its band.
- **What runs:** `training_seed` 2026 and the pass-1 rows reshuffled with `random.Random(2026)`.
- **How it counts:** the arm is then the seed-mean model.

## The replay targets (built like the old ones, plus the session inputs)

- **Same tool, users and layout.** `scripts/sm11_replay_export.py export --run wt/sm55/artifacts/small-model/sm55-final8k-run.json --teacher <Big> --inputs e2s-query --device cuda`, with `RWKV_DELETED_CARDS=neighbour` and memory fraction 0.8, exactly as SM118 built the SM91s2 targets. It covers the same 8,000 users (= the cool-down's final-tier users), the same layout (float16 `[reviews, 5]`: curve logit + 4 rating probabilities, row = review_th - 1, NaN where no label), float32 weights and state, and passes of at most 600,000 reviews with 300,000 burn-in.
- **The one difference:** `SM179_INPUTS=session` in the export's environment. With it, `get_rwkv_data` adds the six session columns and the model is built 98 wide, exactly as when SM187 and SM188 were scored (`wt/sm187-run`, `fork::`, `SM179_INPUTS=session`).
- **New folders:** `artifacts/cache/kd-replay/sm187-big-ses-showtime-final8k-neighbour-e2s` and `.../sm188-big-inst-ses-final8k-neighbour-e2s`.
- **Manifests:** they equal the old manifests except the teacher path and sha256. The manifest format has no key for the session inputs, so a sidecar `sm207-export.json` records them. A session teacher cannot be loaded without them (E4), so the teacher's sha256 in the manifest already implies them.
- **Training reads them unchanged:** the replay trainer (`ReplayTargets`) checks the manifest's teacher sha256 against the folder's teacher checkpoint, the dataset and deleted cards, and never loads the teacher model.
- **After each export (CPU, launcher):**
  - `status` complete;
  - `verify --sample 8` (CPU float32 recompute of 8 users, the tool's own tolerances);
  - `sm207_check.py targets`: all 8,000 users against the old targets, with the same shape and NaN pattern, every target finite, this teacher's sha256 in every file, and the mean change vs the old targets reported.

## Proofs (CPU, `sm207_check.py cpu` -> `check-cpu-sm207.json`; ALL OK before launch, 183 s)

- **P0 trees and folders.** OK.
  - `wt/sm179-run` `cd220759`, `wt/sm195-run` `7b7a86c7` and `wt/sm187-run` `05c20ad5` are clean.
  - The replay tool blob equals `b081a802`'s.
  - SM183's four passes were not resumed.
  - The teachers' sha256 equal the fork next-family exports.
  - The staging folders (`wt/sm207/work/sm207-staging`) pass `pair`.
- **E1 the tool and tree reproduce the old targets.** OK. With `SM179_INPUTS` unset, `verify` of users 543 and 3610 of the SM91s2 targets (a mirror of their files) gives curve / rating gaps 1.0055e-4 / 2.4503e-4 and 9.6083e-5 / 2.4563e-4. Those are bit for bit the values in the stored `verify.json` of that cache.
- **E2 the teacher sees the inputs exactly as at scoring.** OK. With `SM179_INPUTS=session`, the replay tool's batch (`load_frame` + `prepare_pass`) equals the scorer's batch for SM187 / SM188 (`sm31_inputs.samples` + `prepare`, `RWKV_DELETED_CARDS` unset, `--deleted-cards neighbour`) in every tensor, bit for bit.
  - It held on 15 training users (636-4,274 reviews; the neighbour transform changes 961-20,943 frame cells per user).
  - The session columns are inputs 24-29 and are non-zero; the input width is 98.
  - (A first version of this check built both batches in one process and found the query rows' show-time intervals different. The cause was the check itself: the replay tool installs its `add_queries` show-time patch for the rest of the process, and the scorer's own patch then stacked on top of it. Built in the right order, the batches are equal. Neither the export nor the scorer runs both in one process.)
- **E3 the tool exports session-teacher targets.** OK. SM187 and SM188 targets were exported on the CPU for users 4745 and 2308:
  - the manifest differs from the old one only in `teacher` and `teacher_sha256`;
  - the NaN pattern equals the old targets', and every value is finite;
  - the targets differ from the old ones (mean absolute change 0.018-0.033);
  - `verify` passes.
- **E4 no session inputs, no load.** OK. Without `SM179_INPUTS`, loading SM187 or SM188 fails (first Linear `[512, 98]` vs 92).
- **U1 arm T on the real trainer path** (`wt/sm179-run`, 3 updates each of users 4745 and 2308, the staging folder reading E3's SM187 targets). OK.
  - The teacher is SM187 (sha256), alpha 0.5 on every update.
  - The batches are the same as with SM183's own options (staging `th-ctl`, SM91s2's targets), and so is the plain loss before any step.
  - The teacher targets differ on every update.
  - The trainer's loss equals the teacher mix written out bit for bit, and alpha 0 gives the plain loss exactly.
  - First update: total 1.201991 (SM183's teacher 1.207395, hard labels 1.269769); curve term 0.344628 (0.349147, 0.414739); instant term 0.857362 (0.858247, 0.855029).
- **U2 arm I2, the same for the Instant-Only chain** (SM188 vs SM183's SM99 targets). OK. The loss equals the instant term (`curve_loss_weight` 0.0). First update: 0.852165 (SM99 teacher 0.853172, hard labels 0.855981).
- **P4 data separation.** OK.
  - The replay run's 8,000 users = the final-tier training users = both cool-downs' users.
  - Neither overlaps the 732 set, the decisive users (765, sha256 `3edad607...`) or the 500 sealed final-test users.
  - No proof or smoke user is sealed.
- **P5 report selftest.** OK. The committed rows give SM197's -0.135% [-0.171, -0.102] instant / -0.010% curve and SM204's arm I -0.1985% [-0.2544, -0.1477] and arm C curve +0.0518% [+0.0271, +0.0821].

## GPU smoke

1. **Trainer smoke** of `sm207-th-t187-p1`, then of `sm207-io-t188-p1` (`expertium_decay.py smoke`: 2 users x 512 reviews in a scratch copy, reading the real new targets).
2. **Scorer smoke** (`sm207_gpu_check.py` -> `gpu/check-gpu-sm207.json`). `wt/sm195-run` must reproduce the committed rows of both rule controls on 3 users, both heads, within 2e-5 at REF and 2e-4 at T24 (SM204's tolerances). The five gated checks:
   - SM183 two-head on the 732 set at REF;
   - SM183 two-head on the 732 set at T24;
   - SM204 arm I on the 732 set at REF;
   - SM204 arm I on the 732 set at T24;
   - SM204 arm I on the decisive users at REF.

## Evaluation

SM197's / SM204's scorer and flags, unchanged (`wt/sm195-run/scripts/small_model_heldout.py`, one model per ticket):
- flags `--inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets 0,1,3,5,9,16,32,128,300,1000`;
- environment `SM179_INPUTS=session`, `PYTORCH_JIT=0`;
- arch `expertium:w64-c1-d2p1u1`;
- memory cap 0.8, then retry passes at 0.92, for memory only.

**Sets and formats:**
- the 732 set (723 users) at REF `w8+s8hx8` and at T24 `w8+lr2.16.4q8x8` (Tiny's shipped state format);
- the 765 decisive users (`users-decisive.json`, SM203's copy) at REF.

## Rule (pre-registered; `sm207_report.py`)

**Statistic** (SM204's, unchanged). For each head (instant `instant`, curve `ahead`): % = 100 x (sum over users of LogLoss x reviews of the arm / the same for its control - 1). It uses the benchmark rows, a paired user bootstrap (2,000 draws, numpy `default_rng(0)`) and a 95% percentile CI, on the rule users (finite rows on every read head for every model, equal benchmark sizes).

**Bar.** The change is **free**: same parameters, state and compute in the app, and training at the same speed. The one-off target export is about 215 GPU minutes per teacher. So the bar is **0.02%** (DECISIONS.md D-1202-01 / D-1202-07: free changes go at >= 0.02% with the CI below 0, after the seed-noise check (SM191: at most 0.0075%)).

- **Instant passes on a set and format:** change <= **-0.02%** and CI upper bound < 0.
- **Curve not worse on a set and format (arm T):** change <= **+0.02%** and CI upper bound <= **+0.05%**.
- **Arm T: GO** if the instant passes AND the curve is not worse on all three: the 732 set at REF, the 732 set at T24 and the decisive users at REF. An instant win with the curve beyond the limit is "NO GO (instant passes, curve worse than the limit)". Otherwise NO GO.
- **Arm I2: GO** if the instant passes on all three, against SM204 arm I (the labels-only cool-down). Otherwise NO GO.
- **PENDING** (exit 2): fewer than 720 rule users on the 732 set or 743 on the decisive users, a non-finite row, or a missing scoring.
- **Report only:**
  - arm T vs the next-family Tiny two-head (SM183 + SM197 extra pass, `sm197tth`);
  - arm T vs the labels-only cool-down (SM203) and vs SM204 arm C (two seeds), both heads;
  - arm I2 vs the committed six-layer Tiny Instant-Only with session inputs (SM183, teacher SM99) and vs `sm189tio`;
  - the format cost T24 vs REF;
  - cards with 128+ earlier answers;
  - users better / worse;
  - each seed alone;
  - the update-stream check;
  - the teacher entry in `result.json` (SM187's / SM188's sha256 and the new target folder).

## Costs (always reported)

- **In the app:** none.
- **Training:** reviews/s, minutes and peak memory of each pass vs SM183's passes (two-head 64,866 / 64,479 reviews/s, 149.5 / 150.4 min; Instant-Only 64,833 / 64,853, 149.6 / 149.6 min). The same speed is expected: the same reads of replay targets.
- **Targets:** export minutes and reviews/s per teacher (SM91s2's: 213 min, 45,576 reviews/s).
- **GPU minutes** per ticket.
- **Disk:** about 5.83 GB per target folder (the old one: 5,826,756,420 bytes), so about 11.7 GB for both, on C: (about 1 TB free). The target folders are git-ignored and never committed.

## Queue, budget, ETA

`launch-sm207-gpu.sh` runs detached (WMI hidden), one queue ticket per step (owner `sm207`, cap 0.8).
- **The gate.** It waits until the SM205 log has `SM205 DONE|STOP`, the SM206 log has `SM206 DONE|STOP`, and `sm207_wait.py idle` (the factory idle check without the waiting SM206 / SM207 launchers) says IDLE.
- **Before every ticket** it checks the STOP file, the quiet windows and the budget: used + expected <= `BUDGET_TOTAL` = **1,980 GPU minutes**. SM206 has 120, so the two screens together are capped at **2,100**. The main session raised the cap from about 1,500 to about 2,100 when it added arm I2: the first seeds fit in 1,500, but the second seeds do not.

| step | expected GPU minutes |
|---|---|
| SM187 targets (8,000 users, 581.9M reviews) | about 215 (planned 243 at 40,000 reviews/s) |
| target checks (CPU) | 0 GPU (about 15 min CPU) |
| arm T: trainer smoke, scorer smoke | about 1 + 2 (caps 8 + 15) |
| arm T: two cool-down passes | 2 x about 150 (cap 165 each) |
| arm T: scoring (732 REF, decisive REF, 732 T24) | about 40 |
| SM188 targets | about 215 |
| arm I2: trainer smoke, two passes, scoring | about 1 + 300 + 40 |
| **first seeds total** | **about 1,120-1,200** |
| a second seed, only near the bar | + about 340 per arm (budget-checked at 385) |

ETA, with SM205 ending about 20:30-21:00 and SM206 taking about 45 min, so SM207 starts about 21:45-22:15 Sun 12-06:
- SM187 targets about 01:30 Mon;
- `SM207 T scored` about 07:30-08:30 Mon 12-07;
- SM188 targets about 12:00;
- `SM207 DONE` about 17:30-18:30 Mon without a second seed, about 00:00-01:00 Tue with one, about 06:00-07:00 Tue with two.

## Risks

- **The teacher trained on the student's users.** Both Big models trained on the 8,000 cool-down users, as SM91s2 and SM99 did, so this is unchanged.
- **SM187's own curve.** Big with session inputs (SM187) is not worse than SM91s2 on the curve (-0.018% [-0.066, +0.029] on the 732 set), so its curve targets should help at least as much as SM91s2's.
- **The session-aware teacher may not be enough.** If the instant cost of a teacher comes from the soft targets themselves, not from their session blindness, arm T keeps SM183's instant and arm I2 loses to the labels-only cool-down. Arm I2's comparison against SM204 arm I tests exactly that.
- **Controls not retrained.** Covered by the reused G1 / G1c evidence and the update-stream check.
