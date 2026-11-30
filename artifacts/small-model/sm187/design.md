# Big cool-down with session inputs (SM187): design

Written Mon 2026-11-30, before any GPU ticket (only the CPU proofs ran first). Branch `sm187` (from `origin/sm185`, `9753daa5`), worktree `C:/Users/jonat/workspace/wt/sm187`. Training tree: `C:/Users/jonat/workspace/wt/sm179-run`, branch `sm179-run` = `cd220759` (the session-input feature code of SM179), reused unedited and clean as SM179, SM181, SM183 and SM185 did. Scorer tree: `C:/Users/jonat/workspace/wt/sm187-run`, branch `sm187-run` = `3709e917` (the SM186 scorer tree `2bf73744` plus one change, below). Neither tree is edited while this runs. Track: small model (the family's Big member).

## Question

Six causal session inputs gave large instant gains when they were added during the exact release cool-down of the smaller models: six-layer Tiny two-head -0.50% and Tiny Instant-Only -0.59% (SM183), Small two-head -0.55% and Small Instant-Only -0.62% (SM185), and the gains survive the shipped card-state formats (SM186). Small two-head with session inputs now beats the Big model at int8 on the instant head. **Question: does adding the session inputs to the last training step of Big two-head give a comparable instant gain?** Big two-head is the show-time big model (SM91s2); its last training step is one added labels-only epoch, without a teacher, from the leak-free big model (SM72). This run repeats exactly that epoch with the six session inputs. Scope: Big two-head only; the Big Instant-Only model (SM99) can follow if this is a go.

| plain name (ID) | what it is here |
|---|---|
| the show-time big model (SM91s2) | Big two-head of the family release (`wt/sm91s2/artifacts/small-model/sm91s2-big-showtime/expertium/big-showtime/master.pth`, sha256 `67ee8e9b...`); the control if G0 passes |
| the leak-free big model (SM72) | the start of SM91s2's epoch (`wt/sm72/.../sm72-big-leakfree-1ep/expertium/big-leakfree-1ep/master.pth`, sha256 `ac7f0d8a...`) |
| the Small cool-down with session inputs (SM185) | the design copied here (scripts, G0, scoring, rules) |
| the session inputs screen (SM179) | the feature code (`SM179_INPUTS=session`, 6 columns at input 24, zero-initialised weights) |
| the low-rank int8 states run (SM148) | its REF rows of SM91s2 on the 732 set are the integrity reference |

## The inputs (unchanged from SM179)

`sm179_gap`, `sm179_n10`, `sm179_n60`, `sm179_sess_min`, `sm179_sess_pos`, `sm179_sess_again`: reviews in the last 10 and 60 minutes, minutes since the session start (30-minute gap rule), position in the session, the session's recent Again share, and the gap since the previous review. All causal, standardised with SM179's means and standard deviations, inserted at input index 24.

## Recipe reproduced (only the start and the input width change)

SM91s2's epoch (`wt/sm91s2/.../sm91s2/DESIGN.md`): `scripts/sm72_big_epoch.py` -> `scripts/expertium_decay.py run` -> `gpu_r01_training.run_case`; the fork architecture (2,762,884 parameters, stream-major, the variant class "fork"), users 5000-10000 (5,001 users, 370,292,439 reviews after the 27 label-window trims), shuffle seed 1, whole histories, fresh AdamW (upstream groups), warmup 200 updates, peak 3.5e-4 -> 0 one_minus_sin over the epoch, 2 strided lanes x 8,192-review windows with carried state (table 768 MiB), show-time intervals, `RWKV_DELETED_CARDS=neighbour`, training seed 2025, snapshots every 50 users, GPU memory fraction 0.8 (the recipe's; Big training peaked at 11.1 GB allocated / 13.0 GB reserved, the known exception to the 0.8 rule of thumb). No teacher. SM91s2 trained in one go (542 min, 11,387 reviews/s, 25,038 updates).

`sm187_prepare.py p1` copies SM91s2's `decay.json` and `protocol.json` (same users, rows, trims, order, schedule, options, seed) into the training tree and changes only the start: the leak-free big model (SM72)'s master with 6 zero columns inserted at index 24 of `features2card.0.weight` (512 x 92 -> 512 x 98; every other weight bit for bit; fresh AdamW as in the source). `sm187_prepare.py pair` proves every folder equals the source except the start and the control directory. Prepared and checked: `sm187-big-ses`, `sm187-big-ctlcheck` (pair: ok).

**Arm:** `sm187-big-ses` (Big two-head, session inputs), the whole epoch.

## Scorer change (the only code change)

Big is scored through the `fork::` path of `scripts/small_model_heldout.py` (like every Big row of the family: SM148, SM164, SM186), which builds `rwkv/model/srs_model.py`'s `SrsRWKV` with 92 inputs hard-coded. The trainer's class (`expertium/model/variant_model.py`, architecture "fork") already takes `92 + DIMS` since SM179. Branch `sm187-run` (from `sm186-run`) changes that one line the same way (`card_features_dim = 92 + rwkv.extra_inputs.DIMS`): flag unset = 92, the model as before; flag set = 98. Proof K3 below.

## Control

**The show-time big model (SM91s2) is the control** if the reproduction check G0 passes: it is exactly this epoch without the session inputs. G0 trains SM91s2's own epoch folder (copied unchanged, `sm187-big-ctlcheck`, flag unset) in the training tree up to its 100-user snapshot (SM91s2's: 438 updates and 6,420,984 reviews, past the 200-update warmup; about 9.5 min of training) and compares it with SM91s2's epoch at the same snapshot bit for bit: every `master.pth` tensor, every `optimizer.pth` state tensor, the snapshot counters and finished users, and the per-update log (step, user, offset, reviews, seed, loss, gradient norm, labels, learning rate) of every update. With the same data order, seeds and code this shows that the training tree reproduces SM91s2's training, so the only difference between the arm and SM91s2 is the session inputs.

**If G0 fails** (pre-approved for this experiment by the main session in the brief): the launcher trains the matched control arm `sm187-big-ctl` after the session arm, in the same training tree, from the same start (the leak-free big model (SM72)), with the same data order, seed and schedule, differing only in the session-input flag (unset), and the report uses it as the control. This adds about 9.6 GPU hours (budget below). SM185's Instant-Only chain needed this (its G0 failed because its source was trained in an older tree); SM91s2 was trained in `wt/sm91s2`, whose trainer differs from the training tree only by flags that default off (SM137 lane masks, SM57 curve loss weight 1.0, SM113 segment resume), so G0 is expected to pass, and proof K2a checks it on CPU.

## Evaluation sets (one change against SM185)

- **732 set:** `--pool 732 --users-file wt/sm72s/.../eval-users-732-fit.json` (723 fit users; ids < 5000, never seen by the Big models). Earlier Big REF rows cover 718 of them (SM148: 5 users did not fit at 0.92).
- **Big decisive users (replaces SM185's 765 decisive users):** SM185's decisive users are the 765 users with id >= 5000 of the 1,500 pool, and every one of them is a training user of the Big models (ids 5000-10000; `scripts/eval_pools.py`: "valid for small-vs-small comparisons only"). Scoring Big on them would measure its fit on its own training histories. They are replaced by `users-decisive-big.json`: the first 765 users, in the scorer's order of `--pool 2225` (round-robin over history-length deciles, so the prefix is stratified), of the 2,225 pool minus the whole 732 pool. All have ids < 5000 (never seen by the Big models), none is in the 732 set, 44.2M reviews (the 732 set: 42.8M). They are training users of the small models, which does not matter for a Big-versus-Big comparison. This is an Agent decision taken at design time (reported to the main session for the decision log).

## Proofs (CPU, before the GPU; `sm187_check.py cpu` -> `check-cpu-sm187.json`)

- **K1** the show-time data of every user read with the flag on: the 5,001 training users, the 732 set and the Big decisive users pass `rwkv/extra_inputs.py`'s own alignment (shared unique parquet row index, rating and duration equal row by row), all session values finite; answer-time inversions reported.
- **K2** the real trainer path on CPU (SM91s2's epoch options, 1,024-review windows x 2 strided lanes as SM91s2's proof T3m, users 8632, 5625, 5984, up to 3 updates each, fresh AdamW): (a) SM91s2's start, flag off: training tree = `wt/sm91s2` (the tree that trained SM91s2) bit for bit (loss, model input, every gradient); (b) the padded start with the flag on: first-update loss equal to the flag-off loss within 1e-6 relative, input width 98, extra columns and their gradients non-zero, finite.
- **K3** the scorer, `fork::`, REF label, show-time inputs, users 2388 and 4676: (a) flag unset, `wt/sm187-run` = `wt/sm186-run` on SM91s2 (rows and per-review predictions identical); (b) flag on, SM91s2 with 6 zero columns: predictions within 1e-5 of (a), equal benchmark sizes, LogLoss within 2e-6; (c) flag on with random values in the 6 columns: finite rows whose predictions differ from (b) (the session columns reach the `fork::` model).
- **G0** on the GPU, above (`sm187_check.py ctl` -> `check-ctl-sm187.json`).
- Trainer smoke of the session arm (2 users x 512 reviews, scratch copy), the first ticket.
- Report selftest (`sm187_report.py selftest`): SM185's committed two-head rows relabelled through this report's statistic reproduce `sm185-result.json`'s four two-head LogLoss changes exactly.

## Scoring

The scorer tree's `scripts/small_model_heldout.py`, one ticket per model so that each process has its own `SM179_INPUTS` (control unset, arm `session`): `--model TAG=fork::<master.pth>`, label REF `w8+s8hx8` only (int8 weights, int8 card / note state, int8 shift vectors; the "Big at int8" of the family budgets), show-time inputs (`--inputs e2s-query`), `--split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets 0,1,3,5,9,16,32,128,300,1000 --dump`, `PYTORCH_JIT=0`, cap 0.8, then retry passes at cap 0.92 for missing users while a pass makes progress (memory only). Order: control then arm on the 732 set, then both on the Big decisive users (`--pool 2225 --users-file users-decisive-big.json`). The control is rescored in the scorer tree rather than reusing SM148's rows, so both sides come from the same scorer; SM148's rows are the integrity check. Dumps (per review `y`, `p_ahead`, `p_instant`): `wt/sm187/work/sm187-dump/{732,decisive}/`, never committed.

## Rules (pre-registered; `sm187_report.py`, SM185's rule)

Statistic as SM179 / SM181 / SM183 / SM185: % = 100 x (sum over users of LogLoss x reviews of the arm / the same of the control - 1), per head, paired user bootstrap, 2,000 draws, numpy `default_rng(0)`, 95% CI, on the rule users of the set (a finite row for both models, equal benchmark sizes).

- **Passes on a set:** instant change <= -0.05% with the CI upper bound below 0, and the curve point estimate <= +0.05% (not worse by more than 0.05%).
- **Verdict:** GO if it passes on the 732 set and on the Big decisive users; PARTIAL if on one of them (the main session decides); NO GO if on neither.
- **Pending** (exit 2): fewer than 715 rule users on the 732 set (Big REF covers 718 of 723) or 740 of 765 on the Big decisive users, a non-finite row, or an integrity check fails (732 set: the control's benchmark sizes equal SM148's REF rows of SM91s2, at least 600 common users, and the LogLoss difference to them is reported; the Big decisive users have no earlier Big rows, so only the rule's arm-control size equality applies there).
- **Reported, no verdict:** both heads with CI on both sets; the change per answer-count bucket; overall and within-user AUC per head (from the dumps, arm minus control, paired bootstrap); training reviews/s, minutes and GPU memory vs SM91s2's epoch; the gain vs Small two-head (SM185: -0.549% / -0.535% instant) and Tiny two-head (SM183: -0.499% / -0.474%).

## Budget and ETA

| step | GPU (estimate) |
|---|---|
| smoke + G0 (100 users of the epoch, plus start-up) | 0.4 h |
| session arm, one epoch (SM91s2: 542 min training at 11,387 reviews/s, plus start-up) | 9.6 h |
| scoring: 2 models x 2 sets, about 55-70 min each with retries (SM91s2's 732-set scoring: about 50 min + retries) | 4.3 h |
| **total if G0 passes** | **about 14.3 h** |
| matched control arm if G0 fails (one more epoch) | + 9.6 h, **about 24 h in all** |

Both paths are under the 30 GPU-hour cap of the brief. The launcher's guard: the control arm starts only if the GPU minutes used so far + 600 fit in `BUDGET_TOTAL` = 1,800 minutes. Every training folder resumes from its last snapshot (every 50 users) after a stop or a restart; finished scoring users are kept.

Launch Mon 11-30 about 11:45 (queue empty, no quiet window): G0 result about 12:15, the epoch ends about 21:50, **`SM187 DONE` about 02:15 Tue 12-01** if G0 passes; with the control arm about 07:30 Tue for its epoch and `SM187 DONE` about 12:00 Tue 12-01; later if other tickets interleave (the queue serialises them).

Memory: GPU cap 0.8 of 16.3 GB for the training (the recipe; 6 more input columns add well under 1 MB of activations per update) and for the first scorer pass, 0.92 for scorer retries. CPU: the launcher, the proofs (K2 at 1,024-review windows) and the report stay far under 6 GB.

## Follow-up (not part of this run)

If GO: the Big Instant-Only model (SM99) with the same treatment (its last step is also one added epoch), the Big models at the shipped formats (T24 and 6-bit factors, SM186's check), and the fork's feature builder for the six columns with test vectors. If NO GO for Big while Small and Tiny went: the family release ships session inputs only for Small and Tiny, and the Big-vs-Small budgets of SM186 are re-read with that.
