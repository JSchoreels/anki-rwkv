# One extra training pass on Big with session inputs (SM198): design

Written Thu 2026-12-03 about 10:30, before any GPU ticket and before any score of a pass model (only the CPU proofs ran). Branch `sm198` (from `origin/main` `71d2a3b0`), worktree `C:/Users/jonat/workspace/wt/sm198`. Training tree: `C:/Users/jonat/workspace/wt/sm179-run`, branch `sm179-run` = `cd220759`, the tree and trainer that trained both starting models, reused unedited and clean (no `wt/sm198-run`: no code change is needed). Scorer tree: `C:/Users/jonat/workspace/wt/sm187-run`, branch `sm187-run` = `05c20ad5`, the tree that scored both starting models, reused unedited. Track: small model (the family's Big member).

## Why

The extra-pass screen (SM197) found that one extra continued-training pass (the recipe of the write-back test's control, SM189: the models' own training users, hard labels, no teacher) makes every Small and Tiny model with session inputs better on the instant head by 0.12% to 0.19% on both the 732 set and the decisive users, with the curve unchanged, and does nothing for the release six-layer Tiny Instant-Only without session inputs (SM130). The likely reading is that the session-input models are under-trained after one cool-down: their six session-input weights started at zero. The Big models with session inputs were trained the same way (zero-start session columns, one cool-down of one or two epochs), so they likely benefit too.

| plain name (ID) | what it is here |
|---|---|
| Big Instant-Only with session inputs (SM188) | the best instant model (instant LogLoss 0.27127 on the 732 set); `wt/sm179-run/artifacts/small-model/sm188-big-ses-e2/expertium/big-inst/master.pth`, sha256 `2f8d94ea...`; start of arm **io** (decides first) |
| Big two-head with session inputs (SM187) | the best curve model; `wt/sm179-run/artifacts/small-model/sm187-big-ses/expertium/big-showtime/master.pth`, sha256 `88d28830...`; start of arm **th** (if the budget allows) |
| the extra-pass screen (SM197) | the finding, the statistic and the rule copied here |
| the write-back test (SM189) and its Small repeat (SM195) | the continued-training recipe adapted here |
| the low-rank run (SM152) | its committed F6 rows of the show-time big models are the F6 integrity reference |

## Recipe adaptation (Big's own pipeline)

The pass runs Big's own epoch pipeline, the one that trained both starting models: `scripts/sm72_big_epoch.py` -> `scripts/expertium_decay.py run` -> `gpu_r01_training.run_case` in the run tree, the fork architecture (2,762,884 parameters + the 6 session columns), 2 strided lanes x 8,192-review windows with carried state, show-time intervals, deleted cards "neighbour", training seed 2025, fresh AdamW (upstream groups), warmup 200 updates, one_minus_sin decay to 0, snapshots every 50 users, GPU memory fraction 0.8, `SM179_INPUTS=session`. Instant-Only keeps its curve loss weight 0 (the curve head is not trained); two-head trains both heads. Hard labels, no teacher (as both starting models and SM189's recipe). `sm198_prepare.py` copies the starting model's own last epoch folder (`sm188-big-ses-e2`, `sm187-big-ses`) and changes only:

| field | the starting model's epoch | the pass | why |
|---|---|---|---|
| users | Big's training users, ids 5000-10000 (5,001), shuffle seed 3 (SM188) / 1 (SM187) | the same 5,001 users, `random.Random(4)` order (the next unused seed of the Big chain, through sm72's own shuffle) | SM189's recipe re-trains on the models' own training users (5,000 gate users, all Small training users); Big trained on ids 5000-10000 |
| reviews per user | whole histories (370,292,439 reviews after the 27 label-window trims) | each user's **first 40,960 reviews** (2,133 users capped): **136,797,335 reviews**, 10,819 updates | the cap of the Small finding (SM195 / SM197, 40,960); SM197's Small pass trained 150.5M reviews, of which about 137M in the all-users phase. A 49,152 cap would give 153M; 40,960 keeps the recipe's own number |
| peak learning rate | 3.5e-4 | **7e-5** (= 0.2 x 3.5e-4) | SM189's trunk lr 1.4e-4 is 0.2 x Small's cool-down peak 7e-4 (SM118). Big's updates hold at most 16,384 reviews (SM189: one step per 2 users, about 55,000), so the pass has about 3.9 times more updates than SM189's 2,750; at 7e-5 the summed step size is about 2x SM189's, at 1.4e-4 it would be about 4x |
| start | the epoch's start | the starting model's master.pth | |

Not reproduced from SM189, and why: phase A (500 users with the trunk frozen, head lr 2.5e-4) does not exist in Big's pipeline (no parameter freezing); in SM189 it serves the writers' new parameters, and the control arm that gave the finding is the same recipe with phase A as a short head warm-up; here the 200-update warmup plays that role. SM189's optimizer details (betas 0.9 / 0.99, weight decay 1e-4, separate head lr, cosine shape, BF16 compute, one user = one batch from a zero state) are replaced by Big's own (its upstream AdamW groups, one_minus_sin, carried-state windows), so that the pass is "one more short epoch of Big's own training" on the recipe's data plan. The label windows were re-checked on the capped rows (no unlabelled update; `label-windows.json` in each folder).

Prepared and checked (`sm198_prepare.py pair`: ok): `sm198-big-io-pass`, `sm198-big-th-pass` (5,001 users, 136,797,335 reviews each) and the probe folders `sm198-big-io-probe`, `sm198-big-th-probe` (the first 40 users, 1,064,791 reviews; GPU smoke only).

## Users and held-out sets

- Training: ids 5000-10000 only (Big's own training users).
- **732 set:** `wt/sm72s/.../eval-users-732-fit.json` (723 fit users, ids < 5000, never seen by the Big models). The 7 longest users (296, 481, 510, 2073, 2267, 3735, 4852) do not fit in GPU memory with Big: SM187 and SM188 count 716 rule users.
- **Big decisive users:** `users-decisive-big.json` (copy of SM187 / SM188, sha256 `d57b43f1...`): the first 765 users of the 2,225 pool outside the 732 pool, ids < 5000, never seen by the Big models; their labels come from SM187's checked label DB (`wt/sm187/work/label-db-decisive-big`, `HELDOUT_EXTRA_LABEL_DB`). The decisive users of the Small / Tiny experiments are Big training users and are not used.
- Proof C3: the pass users share no user with either set, and the two sets are disjoint.

## Shipped format

Big ships at **F6** `w8+lr2.16.4q6x8` (T24 with 6-bit factors; user decision 11-24 for Big and Small). REF is `w8+s8hx8` (int8 weights, int8 card / note rows with float16 scales, int8 shift vectors).

## Comparisons

| arm | set / format | pass model rows | starting model rows |
|---|---|---|---|
| io, th | 732 set, REF | scored here (`io-pass`, `th-pass`) | SM188's / SM187's committed rows (`sm188-big-ses`, `sm187-big-ses`) |
| io, th | Big decisive users, REF | scored here | SM188's / SM187's committed rows |
| io, th | 732 set, F6 | scored here | scored here (`start-sm188`, `start-sm187`; never scored at F6 before) |

Scorer: the scorer tree's `scripts/small_model_heldout.py`, one ticket per model and set, `--model TAG=fork::<master.pth>`, `--inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets 0,1,3,5,9,16,32,128,300,1000`, `SM179_INPUTS=session`, `PYTORCH_JIT=0`, cap 0.8, then retry passes at 0.92 for memory only while a pass makes progress. No per-review dump (the starts' committed rows had one; SM187 / SM188 showed the benchmark rows do not depend on it). Rows: `gpu/sm198-rows-732.jsonl`, `gpu/sm198-rows-decisive.jsonl`.

## Rule (pre-registered; `sm198_report.py`)

Statistic as SM197: per head, % = 100 x (sum over users of LogLoss x reviews of the model after the pass / the same of its starting model - 1), benchmark rows, paired user bootstrap with 2,000 draws (`numpy.random.default_rng(0)`), 95% CI, on the rule users (a finite row for both models on both heads, equal benchmark sizes). Heads: instant (`instant`) and curve (`ahead`). Negative = the pass is better. Selftest: SM197's Small Instant-Only pair through this report reproduces `sm197-result.json` exactly (passed at design time); SM187's and SM188's own read-outs reproduce through it (-0.785% / -0.606% and -0.610% instant).

The extra pass is free in the app (same parameters, state and compute per review) but costs about 3 GPU hours per Big model per release, so the bar is **0.05%**.

- **Instant passes on a set (REF):** change at most -0.05% with the CI upper bound below 0.
- **Kept at the shipped format:** the same on the 732 set at F6.
- **Curve (two-head):** "curve not worse" if the CI upper bound is at most +0.05% on both REF sets; otherwise "curve worse". For the Instant-Only model the curve head is not trained; its change is reported only.
- **Verdict per arm:** GO if the instant change passes on both REF sets, is kept at F6, and (two-head) the curve is not worse; PARTIAL if it passes on one REF set, or on both but is not kept at F6 ("PARTIAL (not kept)"), or passes everything but the curve is worse ("PARTIAL (curve worse)"); NO GO otherwise.
- **Pending** (exit 2): fewer than 715 rule users on the 732 set at REF, 740 on the decisive users, or 710 on the 732 set at F6; a non-finite row; a missing scoring of the Instant-Only arm.
- **Report only:** training reviews/s, minutes, updates, peak memory and the trainer implementation hash per pass; GPU minutes per ticket.

## Proofs (CPU, done before this design was committed; `sm198_check.py cpu` -> `check-cpu-sm198.json`, all ok)

- **C1 trainer identity:** the run tree is at `cd220759` with no source edits, and its source fingerprint computed now (experiment_provenance's manifest hash, read-only) equals the fingerprint recorded in the result.json of both starting models (`80b9adf3...`), whose trainer implementation hash is `4654d729...`; the scorer tree is at `05c20ad5`, clean. So the trainer is the original one; only the data plan, the peak learning rate and the start differ (C2).
- **C2 data plan:** `sm198_prepare.py pair` (each folder = its source folder except the declared fields; rows = the planned order and caps; label windows checked on the capped rows).
- **C3 held-out sets:** above.
- **C4 the starting checkpoints reproduce their committed rows:** the scorer tree on the CPU, REF, session flag, users 2388 and 4676: Big Instant-Only with session inputs (SM188) and Big two-head with session inputs (SM187) give equal benchmark sizes and LogLoss within 2e-6 of their committed GPU rows on both heads (rule: 1e-5).

## GPU smoke (first ticket, `sm198_gpu_check.py` -> `gpu/check-gpu-sm198.json`)

- **S1** trainer smoke of both pass folders (2 users x 512 reviews, scratch copy): exit 0.
- **S2** memory and speed probe: both probe folders (the first 40 users of the pass, 1,064,791 reviews) trained to completion through the real entry at cap 0.8: complete, every update loss finite, trainer implementation hash `4654d729...` and source fingerprint `80b9adf3...`, first-update learning rate 7e-5 / 200, peak allocated at most 13,000 MiB. A capped prefix holds no more cards than the whole history, and the windows are those of SM187 / SM188 (peak 11,069 MiB allocated, 13,020 reserved over the full epochs).
- **S3** the scorer tree on the GPU reproduces committed rows, 3 users of the 732 set (2388, 4676, 1712), both heads: SM188 and SM187 at REF with the session flag = their committed rows (within 1.5e-6); the show-time instant-only big model (SM99) and the show-time big model (SM91s2) at F6, flag unset = the low-rank run's (SM152) committed F6 rows ("exact" within 1.5e-6, else the discrete-codec rule of AGENT.md). Any failure stops the launcher before training.

## Budget and ETA

| step | GPU (estimate) |
|---|---|
| smoke | 15-25 min |
| train `sm198-big-io-pass` (10,819 updates, 136.8M reviews; SM188's epoch: 0.98 s per update, 15,135 reviews/s) | 150-180 min |
| scoring io: pass 732 REF, decisive REF, 732 F6; start 732 F6 (REF about 15 min per set, F6 about 26 min per model, plus retries) | 90-100 min |
| train `sm198-big-th-pass` | 150-180 min |
| scoring th (same four) | 90-100 min |
| **total** | **about 8.5-9.5 h**; `BUDGET_TOTAL` 720 GPU minutes (the 12 h hard stop): no ticket starts if its expected minutes would cross it; the two-head arm starts only if the minutes used + 300 fit |

Launch about 10:35 Thu 12-03 (queue empty, no quiet window). io read-out about 15:00-15:45; **`SM198 DONE` about 19:30-21:00 Thu 12-03**. Trainings resume from their last snapshot (every 50 users) after a stop or a restart; scored users are kept. If only the Instant-Only arm fits, the report says "NOT RUN" for the two-head arm and the launcher still ends with `SM198 DONE`.

## Doubts

- The learning rate is adapted, not copied: Big's pipeline differs from SM189's trainer in batch size, optimizer groups and schedule shape, so "the same pass" is approximate. 7e-5 is a reasoned choice (0.2 x the model's own peak, as on Small), not tuned; a NO GO would not rule out a pass at another learning rate.
- No phase A (frozen-trunk head warm-up).
- The two-head pass trains the curve head on hard labels without the teacher; Big two-head (SM187) was itself trained without a teacher, so this matches its own recipe.
- One seed. SM197's effects were about four times the CI half-width.
- The F6 rows of the starting models are scored here for the first time; S3 ties this scorer's F6 path to SM152's committed rows.
