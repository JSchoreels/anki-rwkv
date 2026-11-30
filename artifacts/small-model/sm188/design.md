# Big Instant-Only cool-down with session inputs (SM188): design

Written Mon 2026-11-30 about 20:45, before any GPU ticket (only the CPU proofs run first). Branch `sm188` (from `sm187` at `2c15a517`, the decisive-set fix of SM187), worktree `C:/Users/jonat/workspace/wt/sm188`. Training tree: `C:/Users/jonat/workspace/wt/sm179-run`, branch `sm179-run` = `cd220759` (the session-input feature code of SM179), reused unedited and clean as SM179, SM181, SM183, SM185 and SM187 did. Scorer tree: `C:/Users/jonat/workspace/wt/sm187-run`, branch `sm187-run` = `05c20ad5` (SM187's scorer tree with the extra label DB of the decisive-set fix). Neither tree is edited while this runs. Track: small model (the family's Big member).

## Question

Adding the six causal session inputs to the last training step gave an instant gain to every family member tried so far: six-layer Tiny two-head -0.50% and Tiny Instant-Only -0.59% (SM183), Small two-head -0.55% and Small Instant-Only -0.62% (SM185), and Big two-head -0.61% on the 732 set (SM187, 732 set GO; its decisive set is being rescored after the label fix). **Question: does repeating the training of Big Instant-Only with the session inputs give a comparable instant gain?** Big Instant-Only is the show-time instant-only big model (SM99): the show-time big model (SM91s2) plus two instant-only big-model epochs on show-time inputs (curve loss weight 0). This run repeats exactly those two epochs with the six session inputs. Scope: Big Instant-Only only.

| plain name (ID) | what it is here |
|---|---|
| the show-time instant-only big model (SM99) | Big Instant-Only of the family release (`wt/sm99/artifacts/small-model/sm99-big-inst-e2/expertium/big-inst/master.pth`, sha256 `c49e45d6...`); the control if G0 passes |
| the show-time big model (SM91s2) | the start of SM99's epoch 1 (`wt/sm91s2/.../big-showtime/master.pth`, sha256 `67ee8e9b...`) |
| Big cool-down with session inputs (SM187) | the design copied here (scripts, G0, scoring, evaluation sets, rules), and the decisive-set label fix |
| Small cool-down with session inputs (SM185) | the Instant-Only rule (curve head not trained: reported only) and the report selftest rows |
| the session inputs screen (SM179) | the feature code (`SM179_INPUTS=session`, 6 columns at input 24, zero-initialised weights) |
| the best-rescore run (SM139) | its REF rows of SM99 on the 732 set (all 723 users) are the integrity reference |

## The inputs (unchanged from SM179)

`sm179_gap`, `sm179_n10`, `sm179_n60`, `sm179_sess_min`, `sm179_sess_pos`, `sm179_sess_again`: reviews in the last 10 and 60 minutes, minutes since the session start (30-minute gap rule), position in the session, the session's recent Again share, and the gap since the previous review. All causal, standardised with SM179's means and standard deviations, inserted at input index 24.

## Recipe reproduced (only the start and the input width change)

SM99's two epochs (`wt/sm99/artifacts/small-model/sm99/DESIGN.md`): each is the big model's own epoch recipe (`scripts/sm72_big_epoch.py` -> `scripts/expertium_decay.py run` -> `gpu_r01_training.run_case`): the fork architecture, users 5000-10000 (5,001 users, 370,292,439 reviews after the 27 label-window trims), whole histories, fresh AdamW (upstream groups) per epoch, warmup 200 updates, peak 3.5e-4 -> 0 one_minus_sin over the epoch, 2 strided lanes x 8,192-review windows with carried state (table 768 MiB), show-time intervals, `RWKV_DELETED_CARDS=neighbour`, training seed 2025, **curve loss weight 0** (every curve term of the loss scaled by 0, so the curve head is not trained), snapshots every 50 users, GPU memory fraction 0.8 (Big training peaks at about 11.1 GB allocated / 13.0 GB reserved, the known exception to the 0.8 rule of thumb). Epoch 1: shuffle seed 2, from SM91s2. Epoch 2: shuffle seed 3, from epoch 1's master. No teacher.

`sm188_prepare.py p1` copies SM99's `decay.json` and `protocol.json` per epoch into the training tree (epoch 2: its prepared protocol `protocol.prepared.json`, because SM99's epoch 2 was resumed once at user 1,930; the prepared one is the epoch as planned) and changes only the start:
- epoch 1, session arm `sm188-big-ses-e1`: SM91s2's master with 6 zero columns inserted at index 24 of `features2card.0.weight` (512 x 92 -> 512 x 98; every other weight bit for bit);
- epoch 2, session arm `sm188-big-ses-e2`: the arm's own epoch-1 master (prepared by the launcher after epoch 1 finishes); `decay.json`'s informational `source_case` / `source_sha256` name that file.

`sm188_prepare.py pair` proves every folder equals its source except the start and the control directory (and, in epoch 2, the two informational start fields). Prepared and checked now: `sm188-big-ses-e1`, `sm188-big-ctlcheck` (pair: ok).

## Control

**The show-time instant-only big model (SM99) is the control** if the reproduction check G0 passes. G0 trains SM99's own epoch-1 folder (copied unchanged, `sm188-big-ctlcheck`, flag unset) in the training tree up to its 100-user snapshot and compares it with SM99's epoch 1 at the same snapshot bit for bit: every `master.pth` tensor, every `optimizer.pth` state tensor, the snapshot counters and finished users, and the per-update log (step, user, offset, reviews, seed, loss, gradient norm, labels, learning rate) of every update (`sm188_check.py ctl` -> `check-ctl-sm188.json`). SM99's epoch 1 was trained in one go in `wt/sm99`, so its 100-user snapshot is the reference. Epoch 2 runs the same code on the same tree; its resume at user 1,930 in SM99 is bit-for-bit neutral in this trainer (the resumable decay check (SM69) passed bit for bit), so G0 on epoch 1 covers the chain. With the same data order, seeds and code, a pass shows that the only difference between the arm and SM99 is the session inputs. G0 is expected to pass: SM187's G0 passed with the same training tree against SM91s2's tree, and proof K2a below compares the training tree with `wt/sm99` on CPU with SM99's options.

**If G0 fails** (pre-approved by the main session in the brief): the launcher trains the matched control arm `sm188-big-ctl-e1` then `-e2` after the session arm, in the same training tree, from SM91s2 unchanged, with the same data order, seeds and schedule, differing only in the session-input flag (unset), and the report uses it as the control. This adds about 15 GPU hours; the launcher starts it only if the GPU minutes used so far plus 2 x 450 fit in the 30-hour budget, otherwise it stops with `SM188 STOP` and the main session decides.

## Evaluation sets (SM187's)

- **732 set:** `--pool 732 --users-file wt/sm72s/.../eval-users-732-fit.json` (723 fit users; ids < 5000, never seen by the Big models). Users that run out of GPU memory with the per-review dump are rescored once without `--dump` / `--prior-buckets` (the benchmark numbers do not depend on them; the longest already-scored user is rescored too and must match exactly), as SM187's fix.
- **Big decisive users** `users-decisive-big.json` (copied from SM187): the first 765 users, in the scorer's order of `--pool 2225`, of the 2,225 pool minus the whole 732 pool; all ids < 5000, none in the 732 set. They are training users of the 8k split, so their benchmark labels are not in the 8k run's label DB; SM187 built them with the same builder into `wt/sm187/work/label-db-decisive-big` (`sm187_labels.py`: 8 validation users reproduced exactly; verify: all 765 present, identical to the compression track's `label-db-b` on the users both hold), and the scorer reads that DB through `HELDOUT_EXTRA_LABEL_DB` only for users the run's DB lacks.

## Rules (pre-registered; `sm188_report.py`, SM185's Instant-Only rule)

Statistic as SM179 / SM181 / SM183 / SM185 / SM187: % = 100 x (sum over users of LogLoss x reviews of the arm / the same of the control - 1), per head, paired user bootstrap, 2,000 draws, numpy `default_rng(0)`, 95% CI, on the rule users of the set (a finite row for both models, equal benchmark sizes).

- **Passes on a set:** the instant change is at most -0.05% and its CI upper bound is below 0. The curve head of an Instant-Only model is not trained, so the curve change is reported only (SM185's rule for Small Instant-Only).
- **Verdict:** GO if it passes on the 732 set and on the Big decisive users; PARTIAL if on one of them (the main session decides); NO GO if on neither.
- **Pending** (exit 2): fewer than 715 rule users on the 732 set or 740 of 765 on the Big decisive users, a non-finite row, or an integrity check fails (732 set: the control's benchmark sizes equal the best-rescore run (SM139)'s REF rows of SM99, at least 600 common users, and the LogLoss difference to them is reported; the decisive users have no earlier Big Instant-Only rows, so only the rule's size equality applies there).
- **Reported, no verdict:** both heads with CI on both sets; the change per answer-count bucket; overall and within-user AUC per head (from the dumps, arm minus control, paired bootstrap); training reviews/s, minutes and GPU memory of both epochs vs SM99's (epoch 1: 545 min at 11,334 reviews/s; epoch 2 resumed); the gain next to Big two-head (SM187) and Small Instant-Only (SM185: -0.619% / -0.595% instant).
- Report selftest (`sm188_report.py selftest`): SM185's committed Instant-Only rows relabelled through this report's statistic reproduce SM185's Instant-Only changes, rule users and pass flags exactly (passed at design time).

## Proofs (CPU, before the GPU; `sm188_check.py cpu` -> `check-cpu-sm188.json`)

- **K1** the show-time data with the flag on for the 5,001 training users, the 732 set and the Big decisive users: `rwkv/extra_inputs.py`'s own alignment succeeds, the session values are finite.
- **K2** the real trainer path on CPU with SM99 epoch 1's options (curve loss weight 0; 1,024-review windows x 2 strided lanes, users 8632, 5625, 5984, up to 3 updates each, fresh AdamW): (a) SM91s2's start, flag off: training tree = `wt/sm99` (the tree that trained SM99) bit for bit (loss, model input, every gradient); (b) the padded start with the flag on: first-update loss equal to the flag-off loss within 1e-6 relative, input width 98, extra columns and their gradients non-zero, finite; (c) the same non-empty set of parameters gets a zero gradient in all three runs (curve loss weight 0 acts the same).
- **K3** the scorer, `fork::`, REF label, show-time inputs, users 2388 and 4676, on SM99: (a) flag unset, `wt/sm187-run` (`05c20ad5`) = `wt/sm186-run` (rows and per-review predictions identical), also with `HELDOUT_EXTRA_LABEL_DB` set; (b) flag on, SM99 with 6 zero columns: predictions within 1e-5 of (a); (c) random values in the 6 columns change the predictions.
- **G0** on the GPU, above. Trainer smoke of `sm188-big-ses-e1` (2 users x 512 reviews, scratch copy) is the first ticket.

## Scoring

As SM187: the scorer tree's `scripts/small_model_heldout.py`, one ticket per model (control unset, arm `session`): `--model TAG=fork::<master.pth>`, label REF `w8+s8hx8` only, show-time inputs (`--inputs e2s-query`), `--split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets 0,1,3,5,9,16,32,128,300,1000 --dump`, `PYTORCH_JIT=0`, cap 0.8, then retry passes at cap 0.92 while a pass makes progress, then the no-dump pass for users that still ran out of memory. Order: control then arm on the 732 set, then both on the Big decisive users (`--pool 2225 --users-file users-decisive-big.json`, `HELDOUT_EXTRA_LABEL_DB`). The control is rescored in the scorer tree rather than reusing SM139's rows. Dumps: `wt/sm188/work/sm188-dump/{732,decisive}/`, never committed.

## Budget and ETA

| step | GPU (estimate) |
|---|---|
| smoke + G0 (100 users of epoch 1, plus start-up) | 0.3 h |
| session arm, two epochs (SM187's session epoch in this tree: 415.5 min at 14,855 reviews/s; SM99's epochs ran at 11.3k reviews/s in `wt/sm99`) | about 14 h |
| scoring: 2 models x 2 sets with retries and no-dump passes (SM187: about 13 min per model on the 732 set) | about 1.2 h |
| **total if G0 passes** | **about 15.5 h** |
| only if G0 fails: matched control arm, two epochs | +14 h (about 29.5 h in all; the launcher checks the 30-hour budget first) |

Order: the launcher waits for SM187's launcher to end (`wt/sm187/.../gpu/launcher-end`), so SM187's decisive-set scoring tickets (about 45 minutes from about 21:00) run first. ETA with G0 passing: start about 21:50 Mon 11-30, epoch 1 ends about 05:00 Tue, epoch 2 about 12:10 Tue, **`SM188 DONE` about 13:30 Tue 12-01** (later if other tickets interleave or the epochs run slower). If G0 fails: about 03:30 Wed 12-02.

## Decisions taken at design time (for the decision log)

- Both epochs are repeated from SM91s2 with the inputs, rather than adding instant-only epochs on top of Big two-head with session inputs (SM187): only this keeps the arm identical to SM99 except for the inputs, so SM99 can be the control.
- G0 on epoch 1 only (epoch 2 is the same code, tree and recipe from a different start).
- The integrity reference for the 732 set is the best-rescore run (SM139)'s REF rows of SM99 (same flags; 718 of 718 common users already have equal benchmark sizes with SM187's control rows).
