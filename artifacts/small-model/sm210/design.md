# Small two-head with the session-aware teacher, then the curve-weighted extra pass (SM210): design

Written Wed 2026-12-09 about 16:30, before any GPU ticket and before any score of the arm (only the CPU proofs ran). Branch `sm210` (from `origin/main` `55dffc6d`), worktree `C:/Users/jonat/workspace/wt/sm210`. Track: small model.

**No run-tree change.** The cool-down runs in SM185's / SM207's run tree `C:/Users/jonat/workspace/wt/sm179-run` (`cd220759`, clean, unedited). The extra pass and all scoring run in SM195's / SM197's / SM209's run tree `C:/Users/jonat/workspace/wt/sm195-run` (`7b7a86c7`, clean, unedited). The new code in this branch only wraps them:
- `sm210_prepare.py` builds the cool-down folders from SM185's folders (SM207's `sm207_prepare.py` for Small);
- `sm210_run.py` is SM207's trainer entry (guards, then the run tree's `scripts/expertium_decay.py` unchanged);
- `sm210_train.py` is SM209's wrapper of the run tree's `scripts/sm195_train.py` (curve weight), plus an early stop used only by G1.

## Why this screen (D-1209-03)

SM209 was a go for Tiny: the six-layer Tiny two-head cooled down with the session-aware teacher, Big with session inputs (SM187) (SM207 arm T), then given the next family's extra training pass (SM197's recipe) with the curve loss weighted twice (SM209 arm X2), gains 0.09% instant against the next-family Tiny two-head (`sm197tth`), curve unchanged, and counts for the stopping rule D-1207-01. The decision log (D-1209-03, "Next") asks for the same recipe on Small, so that Tiny and Small are exported together and the fork changes once.

## The arm (pre-registered; one arm, one seed)

**Small two-head with the session-aware teacher plus the extra pass at curve weight 2 (SM210 arm X2)**, in two steps:

1. **The cool-down (SM207 arm T, built on SM185's Small two-head recipe).** `sm210_prepare.py p1 --arm th-t187` copies SM185's pass-1 folder `sm185-th-ses-p1` and changes only `options.distillation.teacher` (the show-time big model (SM91s2) -> Big with session inputs (SM187), sha256 `88d28830...`) and `.replay` (SM207's SM187 targets `artifacts/cache/kd-replay/sm187-big-ses-showtime-final8k-neighbour-e2s`, manifest sha256 `0897ddcc...`). Everything else is SM185's:
   - the padded start (Small two-head (SM118)'s start SM92 epoch 26 with 6 zero session columns, sha256 `22c64f0d...`, byte-copied);
   - the 8,000 final-tier users in the same order (pass 2: `random.Random(2)` of pass 1's rows);
   - seed 2025, 32,768-review windows, strided-lane carry, show-time and session inputs, deleted cards neighbour;
   - a fresh Muon in pass 1, its state continued in pass 2, the halves of one 2R one_minus_sin decay (7e-4 to 0);
   - alpha 0.9, `decay_alpha` 0.5, `kd_source` replay.
   - Proven on the CPU (K1): the arm's options equal SM207 arm T's pass-1 options except `architecture` (Small w64 instead of the six-layer Tiny), and its rows (users, ranges, order) are SM207 arm T's exactly. So this is SM207 arm T on Small, and SM207's two finished passes already read the SM187 target of every row this arm reads.
   - Folders `wt/sm179-run/artifacts/small-model/sm210-th-t187-p1` / `-p2` (git-ignored). Pass 2 is prepared from pass 1's end by SM207's `p2` code; `pair` checks every folder against SM185's folder of the same pass.
2. **The extra pass at curve weight 2 (SM209 arm X2's setting).** SM195 th-ctl's command (= the next-family Small two-head, SM197's key `sth`), unchanged except the base and the weight: `sm210_train.py --curve-weight 2 --arch w64 --loss both --source user_id:2 --arm ctl --max-reviews 40960 --workers 6 --memory-fraction 0.8` (seed 2025 default; 5,000 gate users in `random.Random(2025)` order; phase A 500 users with the trunk frozen, phase B 5,000 users; AdamW, 2,750 steps, hard labels, no teacher), session inputs, base = the cool-down's pass-2 end. Folder `wt/sm210/work/sm210-train/sm210-x2/` (git-ignored).

**One seed, not two.** SM209 had two seeds because SM207 had already trained two arm T cool-downs. Here every seed needs its own Small cool-down (about 677 GPU minutes: SM185's passes took 337.6 + 338.6 minutes), so a second seed (about 677 + 68 + 50 more) cannot fit in the 14-hour cap. The rule is SM209's otherwise. For scale: in SM209 the two cool-down seeds of X2 differed by about 0.008% on instant and 0.011% on the curve (732 set, REF), and each seed passed alone.

**What is not run, for the budget:** X1 (curve weight 1) and C2 (SM185 + the weight alone). SM209 measured both on Tiny; its pre-registered pick was X2.

**No cheaper equivalent exists.** No Small arm of SM207 (or any other screen) used the SM187 teacher: SM207 trained only six-layer Tiny folders (`sm207-th-t187*`, `sm207-io-t188*`). The SM187 replay targets do exist (SM207, checked on all 8,000 users), so no export is needed.

## G1: the matched control (a partial rerun)

The rule control is the next-family Small two-head: Small two-head with session inputs (SM185) plus SM197's extra pass = SM195's `th-ctl` (master sha256 `73eebab2...`, trained in `wt/sm195-run` `7b7a86c7`, not dirty), with its committed rows (`origin/sm195`: 723 users on the 732 set at REF and F6, 761 decisive users at REF).

G1 reruns SM195 th-ctl's exact command (same tree, base `sm185-th-ses-p2` sha256 `9504350c...`, seed, arguments) on its first 1,000 users: phase A (500 users) and 500 users of phase B, 10 logged lines. The trainer runs unchanged over the full 5,500-user schedule (same learning rates) and is stopped by the wrapper right after its logged line at 1,000 users (`--stop-after-users 1000`, about 13 minutes instead of 68; CPU proof K2c). The wrapper at weight 1 is the stock trainer bit for bit (K2a). `sm210_check.py ctl` -> `gpu/check-ctl-sm210.json`:
- **bitwise:** all 10 logged lines equal SM195's (phase, users, steps, loss, curve, learning rate).
- **near:** the same phase, users, steps and learning rates on all 10 lines; phase-A losses within 1e-3 and phase-B losses within 5e-3 of SM195's (the trainer is not guaranteed bit-reproducible on the GPU: SM209's full Tiny rerun first differed at 600 users by 1e-5 and scored within 0.0003% of the original).
- **fail:** anything else. The launcher stops (`SM210 STOP`).
- **The control rows are SM195 th-ctl's committed rows in both bitwise and near.** A partial rerun gives no model to score. A full "near" rerun and its scoring would cost about 115 more GPU minutes and does not fit. The evidence that a same-seed retrain of this pass moves the rows by far less than the 0.02% bar: SM209's c1 vs `sm197tth`, +0.0001% instant / +0.0003% curve; SM202, +0.003%.

The cool-down itself has no G1, as in SM207: its tree reproduced SM185's Small two-head pass 1 bit for bit before (SM185's G0, 400 users vs SM118 in `wt/sm179-run` `cd220759`; D-1209-02 again on 400 users), and only the teacher changes.

## Proofs (CPU, `sm210_check.py cpu` -> `check-cpu-sm210.json`; ALL OK before launch, 147 s)

- **K0 trees and inputs.** OK.
  - `wt/sm179-run` `cd220759` and `wt/sm195-run` `7b7a86c7` are clean.
  - The sha256 of SM185's padded start, SM185's pass-2 end, SM195 th-ctl's master, the teacher SM187 and the SM187 replay manifest are as above.
  - SM207's target check passed (`targets-t187-ok`, status complete, 8,000 user files). SM185's two passes were not resumed. SM195 th-ctl's log has its 55 lines.
- **K1 the cool-down folders.** OK. The staging folders `th-t187` and `th-ctl` pass `pair`: only the teacher and the replay folder differ from SM185's pass 1. The arm's options equal SM207 arm T's except `architecture`, its distillation block is SM207 arm T's, its rows are SM207 arm T's, and both SM207 arm T passes are complete.
- **U1 the arm on the real trainer path** (`wt/sm179-run`, Small w64, 3 updates each of users 4745 and 2308, the real SM187 targets; SM207's U1). OK.
  - The teacher is SM187 (sha256, manifest `0897ddcc...`) with alpha 0.5 on every update.
  - The batches and the plain loss are the same as with SM185's own options (staging `th-ctl`, SM91s2's targets).
  - The teacher targets differ on every update.
  - The trainer's loss equals the teacher mix written out bit for bit, and alpha 0 gives the plain loss exactly. Input width 98.
  - First update: total 1.196547 (SM185's teacher 1.202894, hard labels 1.270359); curve term 0.342003 (0.346810, 0.413550); instant term 0.854543 (0.856084, 0.856808).
- **K2 the wrapper on the real extra-pass path** (SM185 p2 base, SM195 th-ctl's arguments, users 2388 and 4676 x 600 reviews, both phases, CPU). OK.
  - (a) `--curve-weight 1` = the run tree's `sm195_train.py` bit for bit: every saved tensor and all 4 logged lines equal.
  - (b) `--curve-weight 2` runs, every logged loss is finite, the master differs from (a), and `result.json` records 2.0.
  - (c) `--stop-after-users 1` gives exactly the stock run's first logged line, writes `partial.json` (status partial) and saves no master.
- **K3 what the weight does on Small** (user 2388, 600 reviews, the trainer's own `load_user`, FP32 master). The loss at weights 0 / 1 / 2 is 0.44458 / 0.70765 / 0.97071: linear in the weight (relative error 0.0). The instant term (0.44458) and the curve term (0.26306) are the same at every weight. So only the curve terms' share of the training loss changes: 37% at weight 1, 54% at weight 2. OK.
- **K4 report selftest.** From the committed rows, the report reproduces SM197's numbers for the next-family Small two-head vs SM185: -0.1671% [-0.2064, -0.1329] instant and -0.0183% [-0.0597, +0.0299] curve (732 set, REF), decisive instant -0.1555% [-0.1971, -0.1232], 732 F6 instant -0.1645%. Under this rule that model reads "GO (instant)". The verdict function gives SM209's answers on six synthetic cases. OK.
- **K5 data separation.** The 5,000 gate users of the extra pass and the 8,000 cool-down users are final-tier training users. They overlap neither the 732 set, nor the 765 decisive users (sha256 `3edad607...`), nor the 500 sealed final-test users. No proof or smoke user is sealed. OK.

## GPU smoke (`sm210_run.py smoke`, then `sm210_gpu_check.py` -> `gpu/check-gpu-sm210.json`)

- **Trainer smoke** of `sm210-th-t187-p1` (`expertium_decay.py smoke`: 2 users x 512 reviews in a scratch copy, reading the real SM187 targets), as SM207.
- **S1:** the curve-weight-2 extra pass on the longest gate user (6810) at 40,960 reviews, from the SM185 pass-2 base (same architecture as the arm's base), cap 0.8. It must give finite losses, a peak of at most 10,400 MiB, and record weight 2.0.
- **S2:** the scorer reproduces committed rows on 3 users of the 732 set, both heads, within 2e-5 at REF and 2e-4 at F6: SM195 th-ctl at REF and F6 (SM195's rows), and SM185 at REF (SM185's rows).

## Evaluation

SM195's / SM197's scorer and flags, unchanged (`wt/sm195-run/scripts/small_model_heldout.py`, one model per ticket):
- flags `--inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets 0,1,3,5,9,16,32,128,300,1000`;
- environment `SM179_INPUTS=session`, `PYTORCH_JIT=0`;
- arch `expertium:w64`;
- memory cap 0.8, then retry passes at 0.92, for memory only.

**Sets:** the 732 set (723 users) at REF `w8+s8hx8` and at **F6** `w8+lr2.16.4q6x8`, and the 765 decisive users at REF. F6 replaces SM209's T24 because F6 is Small's shipped state format (T24 + int6 factors, user decision 11-24), as in SM197's rule for Small; T24 is Tiny's.

## Rule (pre-registered; `sm210_report.py`, SM209's rule)

**Statistic** (SM203 / SM207 / SM209's, unchanged). For each head (instant `instant`, curve `ahead`): % = 100 x (sum over users of LogLoss x reviews of the arm / the same of the control - 1). It uses the benchmark rows, a paired user bootstrap (2,000 draws, numpy `default_rng(0)`) and a 95% percentile CI, on the rule users (a finite row on both heads for both models, equal benchmark sizes). The control CTL is the next-family Small two-head (SM195 th-ctl, committed rows).

**Bar.** A **free** change: the same parameters, state and compute in the app; the extra pass costs the same as the next family's, the SM187 targets exist, and the cool-down costs the same as SM185's. So the bar is **0.02%** (D-1202-01 / D-1202-07).

- **A head gains on a set:** change <= **-0.02%** and CI upper bound < 0.
- **A head is no worse on a set:** change <= **+0.02%** and CI upper bound <= **+0.05%**.
- **GO** if one head gains on all three sets (the 732 set at REF, the 732 set at F6, the decisive users at REF) and the other head is no worse on all three. A gain that costs the other head beyond its limit is a NO GO, labelled with the failing head. **PENDING** (exit 2): fewer than 720 rule users on the 732 set or 743 on the decisive users, a non-finite row, or a missing scoring.
- **Stopping rule D-1207-01:** a GO counts as a "go of at least 0.05%" if its gaining head changes by -0.05% or more on the 732 set at REF. The report writes this flag.
- A GO is a candidate only: it would replace `sth` as the next family's Small two-head; the export (fork, answer-time head refit) needs its own step, together with Tiny's SM209 arm X2.

**Report only:** X2 vs Small two-head with session inputs (SM185); `sth` vs SM185 (the selftest); the format cost F6 vs REF; cards with 128+ answers (if the rows carry it); users better / worse; training speed and memory of both cool-down passes (vs SM185's: 28,777 / 28,684 reviews/s, 337 / 338 min, 7,442 / 7,454 MiB) and of the extra pass (vs SM195 th-ctl: 36,894 reviews/s, 68.0 min, 8,119 MiB). Not measured: X2 before the extra pass (the cool-down alone is not scored, for the budget).

## Costs (always reported)

- **In the app:** none.
- **Training:** reviews/s, minutes and peak memory of each pass against SM185's / SM195 th-ctl's (see above). The same speed is expected: the same replay reads, and the curve weight is one scalar in the loss. Speed budget: training >= 0.8x.
- **8k 10-epoch ETA:** unchanged (the epoch trainer and its recipe are not touched; Small 57.4 h with deterministic mode on). F22 (deterministic off) is not used: every pass runs the exact path.
- **GPU minutes** per ticket.

## Queue, budget, ETA

`launch-sm210-gpu.sh` runs detached (WMI hidden), one queue ticket per step (owner `sm210`, cap 0.8). Before every ticket it checks the STOP file, the quiet windows (`sm135_block.py`) and the budget: used + expected <= `BUDGET_TOTAL` = **840 GPU minutes (14 hours), the hard cap**. A running cool-down pass is snapshot-stopped before a quiet window and resumed after it.

| step | expected GPU minutes (ticket cap) |
|---|---|
| trainer smoke + GPU smoke (S1 + S2) | about 5 (8 + 15) |
| G1: SM195 th-ctl's first 1,000 users | about 13 (25) |
| cool-down pass 1 | about 338 (360) |
| cool-down pass 2 | about 339 (360) |
| X2: extra pass at curve weight 2 | about 68 (80) |
| X2 scoring: 732 REF, decisive REF, 732 F6 (+ retry passes) | about 13 + 18 + 16 (16 / 22 / 20; retries 5) |
| **total** | **about 810** |

GPU idle since 16:04 Wed 12-09. Launch about 16:45: G1 about 17:05, `SM210 cool-down done` about 04:30 Thu 12-10, **`SM210 DONE` about 06:00-07:00 Thu 12-10**, later if a quiet window or other tickets interleave.

## Risks

- **One seed.** A single cool-down seed: a result near the bar cannot be checked by a seed mean. SM209's two Tiny seeds each passed alone; the X2 seed gap there was about 0.01%.
- **The curve may not follow on Small.** Small's curve head is stronger than Tiny's (0.302 vs 0.303 LogLoss on the 732 set); a session-aware teacher may help instant less on Small. Then X2 reads NO GO, labelled with the failing head.
- **The budget is tight** (about 810 of 840). The retry scoring passes are budgeted at 5 minutes each. If a pass is slower than expected and a ticket would cross the cap, the launcher stops with `SM210 STOP` before that ticket; finished steps are kept and a relaunch with a higher `BUDGET_TOTAL` (main session's OK) resumes.
- **G1 is partial.** It shows the tree and command follow SM195's run over the first 1,000 users; the rest of SM195's run is not retrained. The control rows are SM195's committed rows.
