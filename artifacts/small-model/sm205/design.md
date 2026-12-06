# Labels-only cool-down for the Small Instant-Only (SM205): design

Written Sun 2026-12-06 about 08:10, before any GPU ticket and before any score of the arm (only the CPU proofs ran). Branch `sm205` (from `origin/main` `614f424e`), worktree `C:/Users/jonat/workspace/wt/sm205`. Track: small model.

Run trees (no new run tree, no code change in SM205):
- **Training** runs in SM185's own run tree `C:/Users/jonat/workspace/wt/sm179-run` (branch `sm179-run`, `cd220759`, clean, unedited), where SM185 trained its Small Instant-Only passes, and where SM203 and SM204's arm I ran.
- **Scoring** runs in SM197's scorer tree `C:/Users/jonat/workspace/wt/sm195-run` (`7b7a86c7`, clean, unedited), as SM204.

**Credit.** The labels-only idea comes from 7huig (GitHub issue #2, "Independent replication of SM179 session inputs"). The issue was read as data only; nothing from it was run.

## Where this comes from (SM203, SM204, D-1206 in the decision log)

- The labels-only cool-down (SM203) on the six-layer Tiny two-head with session inputs: instant -0.25%, but curve +0.06% (no go).
- The teacher only where it helps (SM204), arm I: the six-layer Tiny Instant-Only with session inputs (SM183) cooled down without its teacher (SM99) gave instant **-0.1985%** [-0.2544, -0.1477] (732 set, REF), -0.1972% (732 set, T24) and -0.1922% (decisive users, REF) against the committed SM183 Instant-Only model: GO. Against the next-family Tiny Instant-Only (SM183 + SM189 extra pass, `sm189tio`) it was -0.048% / -0.046% / -0.051%, so it replaces `sm189tio`. Training cost: none (speed ratio 1.005).
- The decision log (2026-12-06) holds the Tiny export until SM205 has answered the same question for the Small Instant-Only, so the fork changes once.

## The question

For the Small Instant-Only with session inputs (SM185), does SM185's own two-pass cool-down redone **without the teacher** (the show-time instant-only big model (SM99), replay targets), with hard labels only, beat the committed SM185 Instant-Only model?
- The model trains no curve head (`curve_loss_weight 0.0`), so the curve cost that sank SM203 cannot occur.
- Report only: is it also better than the next-family Small Instant-Only, Small Instant-Only with session inputs + one extra pass (SM185, SM197; fork key `sm197sio`)?

**Prior:** for. SM204's Tiny gain was large and consistent on all three sets, and the Small uses the same teacher (SM99) and the same recipe. The Small learns more from its own labels (a larger model), so the teacher may hold it back even more, or less; the size of the gain is open.

**Which model is the next-family Small Instant-Only.** `sm197sio` = SM197's `sm197-sio-ctl` (`wt/sm197/work/sm197-train/sm197-sio-ctl/master.pth`, sha256 `d4cdf423...`): SM185's committed Small Instant-Only (`sm185-io-ses-p2`) + one extra pass of SM189's continued-training recipe (5,000 gate users, hard labels, no teacher). Sources: decision log D-1203-03 (SM197 go: "next family uses the extra-pass checkpoints") and D-1204-03 (the six frozen next-family models "SM197tth, SM189tio, SM195th, SM197sio, SM187, SM188"); fork `wt/fork-next-family/qt/aqt/rwkv_inference/sm197sio/manifest.json` (the same path and sha256).

## Big Instant-Only (SM188): not run (decided here)

A second arm for the Big Instant-Only with session inputs (SM188) does not fit the budget of about 1,300 GPU minutes:
- SM188's cool-down is two epochs of 5,001 users at about 15,000 reviews/s: 433 + 408 minutes of training, and 63 minutes of scoring, 915 minutes in all. The Small arm needs about 760. Together about 1,680, beyond 1,300 before any second seed.
- SM188's epoch 1 was resumed twice (a CUDA crash at about user 203, then a reboot stop; `resume.json` `exact: false`), so the committed Big model cannot pass a bit-for-bit G1 beyond user 203. A Big arm would need its control retrained in the same run, about 840 more minutes.
- Big's peak training memory (11.07 GiB allocated, 13.02 GiB reserved) sits at the 0.8 cap.
- So Big would need about 1,800 GPU minutes on its own. If the Small arm goes GO, Big can be a separate screen with its own budget, decided by the main session.

## Arm (pre-registered)

| arm | model | recipe | control (committed) |
|---|---|---|---|
| **S** `io-lo` | Small Instant-Only with session inputs, labels-only cool-down (SM205) | SM185's Instant-Only cool-down with session inputs (`sm185-io-ses-p1` / `-p2`, teacher SM99) with `options.distillation` removed, in `wt/sm179-run`. Everything else is identical: the same padded start (SM98's epoch 35 with 6 zero session-input columns, sha256 `50cfb643...`, byte-copied into the arm's folder), the same 8,000 final-tier users in the same order (pass 2: `random.Random(2)` of pass 1's rows), seed 2025, 32,768-review windows, strided-lane state carry, show-time inputs, deleted cards neighbour, `curve_loss_weight 0.0`, w64, fresh Muon (`expertium-iter53`) in pass 1 and its state continued in pass 2, the halves of one 2R one_minus_sin decay (7e-4 to 0), `gpu_memory_fraction` 0.8 | Small Instant-Only with session inputs (SM185) = `sm185-io-ses-p2` (sha256 `aa6e61ce...`). Rows: 732 set REF and decisive REF by SM185 (`sm185-io-ses`), 732 set F6 by SM197 (`start-sm185-io`, the same checkpoint) |

Folders (git-ignored, in `wt/sm179-run/artifacts/small-model`): `sm205-io-lo-p1`, `sm205-io-lo-p2` (prepared after pass 1) and `sm205-io-ctlcheck` (G1). Every folder passes `sm205_prepare.py pair` against SM185's folder of the same pass: only the removed teacher block, its own control folder and a byte copy of the same start may differ (pass 2: also the update offset, which must still equal SM185's).

**The control is not retrained** ("matched recipe, control not retrained in the same run", as SM203 / SM204):
- **The cool-down trainer is deterministic.** SM203's and SM204's G1 reproduced SM183's pass 1 bit for bit in this run tree over 1,189 updates. SM185's own Small G0 against the older release (SM113, another tree) failed, but SM185's session arm `sm185-io-ses-p1` was itself trained in `wt/sm179-run`, unbroken (no `attempts/`, no `resume.json`, no `protocol.prepared.json`).
- **G1.** `sm205-io-ctlcheck` (SM185's Instant-Only pass 1, teacher on, only `control_dir` changed) is trained in `wt/sm179-run` to its 400-user snapshot (1,189 updates, 31,962,943 reviews) and compared bit for bit with SM185's own snapshot: every `master.pth` and `optimizer.pth` tensor, the counters and done users, and the per-update log (user, offset, reviews, seed, loss, gradient norm, labels, learning rate).
- **On a failure** the launcher stops and the main session decides (retrain the teacher-on control in the same run, about 700 more minutes).

**Report-only reference:** the next-family Small Instant-Only (`sm197sio`, above). Rows by SM197 (`sio-ctl`, scored in `wt/sm195-run`; the GPU smoke checks S3, report only, that they reproduce).

**Second seed** (only near the bar, as SM204; `sm205_report.py near`, after the first seed):
- **When it is due:** some rule set's instant change lies within 0.03% of the bar, in [-0.05%, +0.01%], and no set is a clear fail beyond +0.01%.
- **What runs:** a second cool-down with `training_seed` 2026 and the pass-1 rows reshuffled with `random.Random(2026)` (`io-lo-s2`); the arm is then the seed-mean model, compared with the single committed control.
- **Budget:** a whole second seed (2 passes + scoring, about 720 minutes; checked as 780) starts only if it fits `BUDGET_TOTAL` = 1,300 with the minutes already used. With a first seed of about 760 minutes it does **not** fit: the launcher then logs `SECOND SEED DUE, NOT RUN` with the minutes needed, writes the first-seed report and ends with `SM205 DONE`. The main session decides whether to rerun the launcher with a larger `BUDGET_TOTAL` (the line gives the value); until then the arm counts as near the bar, not decided.

## Evaluation

SM197's scorer and flags (`wt/sm195-run/scripts/small_model_heldout.py`, one model per ticket):
- flags `--inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets 0,1,3,5,9,16,32,128,300,1000`;
- environment `SM179_INPUTS=session`, `PYTORCH_JIT=0`;
- arch `expertium:w64`;
- memory cap 0.8, then retry passes at 0.92, for memory only.

- **Sets.** The 732 set (`wt/sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json`, 723 users scored before) and the 765 decisive users (`users-decisive.json`, the copy of SM185 / SM197 / SM204, sha256 `3edad607...`, 761 scored before).
- **Formats.** REF `w8+s8hx8` on both sets; **F6** `w8+lr2.16.4q6x8` (the Small's shipped state format: T24 factors at 6 bits, user decision 11-24) on the 732 set.
- **Data separation** (P4): the arm trains on exactly the 8,000 final-tier training users of `artifacts/accuracy/tiers.json`, with no overlap with the 732 set, the decisive users or the 500 sealed final-test users. No proof or smoke user is sealed. Nothing is tuned on an evaluation set.

## Rule (pre-registered; `sm205_report.py`)

**Statistic.** % = 100 x (sum over users of instant LogLoss x reviews of the arm / the same for the control - 1), benchmark rows, a paired user bootstrap (2,000 draws, numpy `default_rng(0)`), 95% percentile CI, on the rule users (a finite instant row for both models, equal benchmark sizes). The arm is an Instant-Only model: only the instant head is read.

**Bar.** The change is **free** (same parameters, state and compute in the app; training is no more expensive), so the bar is **0.02%** (D-1202-01; D-1202-07: the seed-noise check (SM191) measured at most 0.0075%).
- **Instant passes on a set and format:** change <= **-0.02%** and CI upper bound < 0.
- **GO** if the instant passes on all three: the 732 set at REF, the 732 set at F6 and the decisive users at REF. Otherwise **NO GO**.
- **PENDING** (exit 2): fewer than 720 rule users on the 732 set or 743 on the decisive users, a non-finite row, or a missing scoring.
- **Report only:**
  - the arm vs the next-family `sm197sio` (instant, all three sets): would it replace `sm197sio`?
  - the format cost F6 vs REF for the arm, SM185 and `sm197sio`;
  - cards with 128+ earlier answers (if the rows carry prior buckets);
  - users better / worse;
  - each seed alone (if two);
  - the update-stream check: each pass's per-update log vs SM185's (same user, offset, reviews, seed, labels and learning rate on every update; other losses);
  - the `result.json` teacher entry (none).

## Costs (always reported)

- **In the app:** none.
- **Training:** reviews/s, minutes and peak memory of each pass vs SM185's passes (28,719 / 28,780 reviews/s, 337.7 / 337.0 min, peak allocated 7,442 / 7,454 MiB). Expected: about 0.5-1% faster (no replay targets read, as in SM203 / SM204), so the speed ratio is >= 0.8 (D-1205 speed budget).
- **GPU minutes** per ticket and in total.

## Proofs (CPU, `sm205_check.py cpu` -> `check-cpu-sm205.json`; ALL OK before launch, 79 s)

Shared setup for P1-P2 (`sm205_updates.py`): the real trainer path (`CatchUp` with each folder's options, loss weights set as `gpu_r01_training.py` sets them, the decaying schedule, session inputs, w64, 256-review windows); users 4745 and 2308, 3 updates each, fresh Muon; on every update the plain hard-label loss, the alpha-0 loss and the teacher loss are recomputed on the same batch and weights.

- **P0 trees and folders.** OK. `wt/sm179-run` at `cd220759` and `wt/sm195-run` at `7b7a86c7`, both clean in `rwkv/`, `scripts/`, `expertium/`. SM185's two Instant-Only passes were not resumed. `pair` is ok for `sm205-io-lo-p1` and `sm205-io-ctlcheck`.
- **P1 the default path is bit-identical.** OK. SM185's own pass-1 folder and the prepared control-check folder give, on all 6 of 6 updates, the same batch (user, offset, reviews, seed, input sha256), loss (float hex `0x1.b0f6a6p-1` on the first), loss terms, plain / alpha-0 / teacher losses, alpha and gradient sha256 (first `d47dd962...` on both); the teacher description is equal (SM99 replay, alpha 0.9, decay alpha 0.5). The trainer's loss equals the teacher-mix loss written out bit for bit.
- **P2 the arm (no teacher).** OK.
  - (a) No teacher is loaded; on every update the loss and all terms equal the plain hard-label loss bit for bit (first update: 0.845038 = instant term).
  - (b) With SM185's options the teacher (SM99 replay) mixes alpha 0.5 on every update and changes the loss on every update (-0.052 to +0.048); alpha 0 gives the plain loss (relative difference 0.0).
  - (c) The arm and SM185's options see the same batches and the same plain loss before any step.
  - (d) `curve_loss_weight 0.0`: the loss equals the instant term exactly (largest difference 0.0).
- **P4 data separation.** OK (above).
- **P5 report selftest.** OK. The report's statistic on committed rows gives SM197's Small Instant-Only + extra pass vs SM185: -0.1856% [-0.2238, -0.1549] (732 REF), -0.1853% [-0.2230, -0.1541] (732 F6), -0.1683% [-0.2060, -0.1390] (decisive REF), and SM185's session arm vs its matched control -0.6194% [-0.7431, -0.5054] (732 REF), as their RESULT.md files state.

## GPU smoke (first tickets)

1. **Trainer smoke** of `sm205-io-lo-p1` (`expertium_decay.py smoke`: 2 users x 512 reviews in a scratch copy).
2. **G1** (above; `sm205_check.py ctl` -> `gpu/check-ctl-io-sm205.json`). Failure = STOP. It also checks memory on full 32,768-review windows (SM185: peak allocated 7,442 MiB, reserved 12,894 MiB, within the 0.8 cap of 16.3 GB).
3. **Scorer smoke** (`sm205_gpu_check.py` -> `gpu/check-gpu-sm205.json`). **S2** (gate): the scorer reproduces the control's committed rows on 3 users, both heads, within **2e-5 at REF and 2e-4 at F6** (SM201's / SM204's tolerances; SM197 and SM204 measured 0.0): SM185 Instant-Only on the 732 set at REF (SM185's rows), on the 732 set at F6 (SM197's rows) and on the decisive users at REF (SM185's rows). **S3** (report only): `sm197sio` at REF and F6 against SM197's rows.

## Queue, budget, ETA

`launch-sm205-gpu.sh` runs detached (WMI hidden), one queue ticket per step (owner `sm205`, cap 0.8; scorer retry passes at 0.92 for memory only).
- **Before every ticket** it checks the STOP file `gpu/STOP`, the quiet windows (`sm135_block.py`) and the budget: used + expected <= `BUDGET_TOTAL` = **1,300 GPU minutes, the hard cap**.
- **Resuming:** cool-down passes snapshot every 400 users and resume after a stop.
- **Log lines:** `SM205 scored` (the first-seed read-out), `SECOND SEED DUE, NOT RUN` (if near the bar), `SM205 DONE` / `SM205 STOP`.

| step | expected (min) |
|---|---|
| trainer smoke, G1 (400 users), scorer smoke | 2 + 21 + 8 |
| two cool-down passes | 2 x about 335 (cap 360 each) |
| scoring (732 REF, decisive REF, 732 F6) | about 47 (SM197: 12 + 17 + 16) |
| **first seed total** | **about 750-760 (12.5 h)** |
| a second seed, only near the bar and only with a larger budget | + about 720 |

Launch about 08:20 Sun 12-06: `SM205 scored` and `SM205 DONE` about 20:30-21:30 Sun 12-06.

## Risks

- **The extra pass.** The practical next-family comparison is against `sm197sio` (with SM197's extra pass). It is report-only, since the extra pass is a separate recipe step. SM204's Tiny arm beat `sm189tio` by about 0.05%; for the Small, SM197's extra pass gave -0.186%, a little more than the Tiny's -0.151%, so the margin over `sm197sio` may be smaller. Whether the next family keeps an extra pass after a labels-only cool-down is the main session's call (SM203: the extra pass added nothing after a labels-only cool-down on the Tiny two-head).
- **Control not retrained.** Covered by G1 (bit-for-bit reproduction of the first 400 users); a full-length reproduction is not shown.
- **Cool-down seed noise is not measured** unless the arm lands near the bar, and then only with a larger budget.
