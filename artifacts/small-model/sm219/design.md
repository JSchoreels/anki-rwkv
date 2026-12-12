# Tiny recall-weighted export prep (SM219): design

Pre-registered Sat 2026-12-12 ~04:15, before any GPU ticket of SM219 (only the CPU proofs below ran). Branch `sm219`
(from `origin/main` `8d5df8ad`), worktree `C:/Users/jonat/workspace/wt/sm219`. Run tree: branch `sm219-run` (from
`origin/sm214-run` `e84daa46`, one commit `250aadd2`), worktree `C:/Users/jonat/workspace/wt/sm219-run`. Track: small
model. Procedure: SM214's (branch `sm214`, design.md, launcher, verdict; = D-1208-02 / D-1210-03).

## Why

SM217 (origin/sm217 `d58f58a0`, RESULT.md) ended **GO (seed-checked)** at the free-change bar: SM216's recall-weighted
instant loss `BCE(recall) + K x CE(grade | pass)` on both members of the shipped Tiny RWKV-Instant ensemble lowers the
ensemble's instant LogLoss vs the shipped pair (`sm204tio` + `sm209tth` at 0.66, T24, 732 set): seed 2025 pair (tk0 +
thk2) -0.0339% [-0.0402, -0.0279], seed 2026 pair (tk0b + thk2b) -0.0356% [-0.0424, -0.0290]. Under the stopping
rule's 0.05%. Before the fork can get the pair, the same three things SM214 did for `sm209tth` (and SM200LO for
`sm204tio`) are needed, now for **both** members (each fork key carries its own answer-time head):
1. an answer-time head per new trunk (SM200 recipe), with the SM200 gate and the rolling recalibration go check;
2. the Tiny instant-ensemble weight for the new pair, fitted on SM160's training users (the best weight moved from 0.65
   to 0.70 in SM217's 0.05-step sweep, so 0.66 is not assumed);
3. a check that the K 0 / K 0.2 grade split still serves the app (button probabilities, answer-time weighting).

## The chosen checkpoints (seed)

SM217's rule picks a seed-a pair and seed-checks it; it does not say which seed is exported. **Main-session decision
12-12: export seed 2026** (tk0b + thk2b): it was not selected among the nine seed-a pairs (no winner's curse), its gain
is slightly larger (-0.0356% vs -0.0339%) and its grade drift is smaller (Instant-Only grade given pass +0.4155% vs
+0.4482%; two-head +0.0550% vs +0.0588%). Its two-head curve on the decisive set is +0.0014% [-0.0097, +0.0125]
(seed 2025: -0.0074%), inside SM217's curve rule; the curve rule is kept here as an export gate (C1) on fresh rows of
the exported trunk. (CPU side check, report only: the cross-seed pair tk0b + thk2 gives -0.0356% [-0.0421, -0.0292], the
same as the seed-2026 pair, so the seed-2025 two-head would buy curve, not instant.)

| fork key | SM217 tag | what | master (read only, sha256 pinned) |
|---|---|---|---|
| **`sm217tth`** (replaces `sm209tth`) | thk2b | `sm209tth` + SM209 X2's two-head extra pass, K 0.2, curve weight 2, seed 2026 | `wt/sm217/work/sm217-train/sm217-thk2b/master.pth` `33f946e2...c4d6` |
| **`sm217tio`** (replaces `sm204tio`) | tk0b | `sm204tio` + SM216's Instant-Only extra pass, K 0, seed 2026 | `wt/sm217/work/sm217-train/sm217-tk0b/master.pth` `fb453127...8beb` |

Both 185,825 parameters, `w64-c1-d2p1u1`, session inputs, trained in `wt/sm195-run` `7b7a86c7` (clean). Keys follow
`sm<experiment that produced the checkpoint><size t><role>`. The masters live in a git-ignored work folder: do not
delete `wt/sm217/work/` before the export is done. The Small Instant-Only K 0 (SM217 arm sk0) is not part of SM219
(main session: it needs its own second seed first).

## Trees

The head scripts exist only on the run-tree lineage (`wt/sm195-run` `7b7a86c7` + the sm140 head scripts -> `sm200` ->
`export-instant-lo` -> `sm214-run`). `sm219-run` is cut from `origin/sm214-run` with one commit: the `sm217tth` and
`sm217tio` entries in `scripts/sm117_head.py` (session inputs, sha256 pinned, `existing: None`, labels `thk2b` /
`tk0b`, tuple `SM219`) and their head folders in `scripts/sm120_fast.py` (`wt/sm219-run/artifacts/small-model/sm219-<key>-head`).
No recipe or rule code changed. Branch `sm219` holds this design, the launcher, the GPU smoke R script, the ensemble
script, the verdict script, the handoff and (after the read-out) the results.

## What runs (SM214's steps for two keys; nothing new in the recipe)

- **R. GPU smoke** (`sm219_gpu_check.py`, first ticket): the run tree's scorer reproduces SM217's committed REF rows of
  thk2b and tk0b (`d58f58a0` `gpu/sm217-rows-732.jsonl`) on users 2388, 4676, 1712, instant and curve within 1.5e-6.
- **W. Ensemble weight fit** (before any 732 ensemble row): SM160's 100 training users (`ens/users-wfit.json`, a copy of
  SM214's), both new pinned masters, T24, per-review dump, one GPU ticket (SM214 ran this on the CPU while it waited for
  SM213; the GPU is idle now and SM217's CPU pre-check hit the 6 GB per-process limit on the longest users); then
  `ens_report.py fit` on the CPU (grid 0.00..1.00 step 0.01, logit average; SM160's `fit_cmd`, unedited).
- **A. Answer-time head per key** (SM200 design "Part A rules"): MLP inputs (346) -> 128 -> 4 grades x 16 log-time bins
  on the frozen trunk with the explicit-only ablation; 1,991 training users of SM117's plan, first 400,000 reviews each,
  one pass, AdamW lr 2e-3, 2% warm-up, cosine, batch 8,192, seed 0, buffer 1M rows; show-time inputs, same-day reviews
  included, `SM179_INPUTS=session`, `PYTORCH_JIT=0`. Steps: smoke, head training, bitwise grade check (5 users, two
  scorer processes), time scoring on the 732 set (723 users, 722 in the gate pool), `decide`, `report`.
- **B. Rolling recalibration per key** (SM200 "Part B rules" = SM140 / SM128 / SM125): SM120 scoring, per-review dump
  (dump smoke vs the SM120 sums within 1e-5), CPU rolling Platt scaling in the background (1 thread), G1-G4 over 21 cells.
- **M. Member re-check of the exported trunks** (new vs SM214; asked by the main session for the curve): the trunks the
  head training writes back (`sm219-<key>-head/master.pth`, the files the export packages) scored with SM217's scorer
  flags (`--inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets
  0,1,3,5,9,16,32,128,300,1000`): both keys at 732 T24 with the per-review dump (the ensemble's 732 data), the two-head
  also at 732 REF and on SM217's 765 decisive users at REF. Rows `gpu/sm219-rows-{732,decisive}.jsonl`.
- **E. Ensemble report** (`ens/ens_report.py report`): SM160's evaluation on the 732 set (723 users) at the fitted
  weight; the comparison with the shipped ensemble from SM214's 732 dumps of `sm204tio` / `sm209tth`.

**Training mode.** No cool-down or extra-pass trainer runs, so F22 (D-1209-04) does not apply; the head trainer and all
scorers run as in SM200 / SM200LO / SM214 (deterministic).

## Proofs (CPU, done before launch; copies in this folder)

- **Head CPU proof** (`check-cpu-sm219.{json,out}`, run in `wt/sm219-run` with `SM179_INPUTS=session PYTORCH_JIT=0`):
  `sm117_head.py check --models sm217tth,sm217tio`, SM200's C0-C10: **18 checks PASS (77 s)** (frozen trunk written back
  bitwise, capture path bitwise, train path = score path, scorer grade bitwise, show-time audit, labels, loss = metric,
  session inputs fed). The SM125 CPU proofs (`sm125/check-cpu.json`) are inherited.
- **Verdict selftest** (`sm219_verdict.py --selftest`, `selftest-verdict.out`): (a) the H2 / H3 pairing on the replaced
  heads' own rows reproduces their gates (sm209tth: 722 users, given-grade 1.90964, grade-weighted 1.93292;
  sm204tio: 1.90392 / 1.92739); (b) the member code (C1, Q1, M1) on SM217's committed thk2b / tk0b rows returns SM217's
  numbers exactly (curve vs sm209tth -0.0226% [-0.0413, -0.0056] / -0.0239% / +0.0014% [-0.0097, +0.0125]; guards
  sm217tth CE4 +0.0209%, grade given pass +0.055%; sm217tio +0.1737% / +0.4155%), M1 max 0.0. OK.
- **Ensemble selftest** (`ens_report.py selftest`, `selftest-ens.out`): on SM217's own 732 T24 dumps the E3 code gives
  tk0b + thk2b at 0.66 vs the shipped ensemble -0.0356% [-0.0424, -0.0290] on 723 users (= SM217), the shipped pair vs
  `sm204tio` alone -0.0909% (= SM214), the reproduction check 0.0 on 723 users per tag; the full `report` path on those
  stand-ins (weight set to 0.66) gives D vs tk0b alone -0.0785% (= SM217), rows_ok, coverage_ok, oracle 0.68. OK.
- **Data separation:** the 100 fit users are in no training tier, not in the 732 set, not in the final test (`heldout`).

## Pass criteria (pre-registered; `sm219_verdict.py`, run by the launcher before `SM219 DONE`)

For each new key (`sm217tth` vs the replaced `sm209tth`; `sm217tio` vs the replaced `sm204tio`):
- **H1 SM200 gate:** grade unchanged bitwise (5 users, rows and dumps) AND the head beats both answer-time baselines (the
  card's last time, the user's running median) on time LogLoss and mean |ln error|, each paired CI below 0.
- **H2 at least as good as the replaced head, given the true grade:** pooled answer-time LogLoss (`cond`, all rows, 722
  gate users, paired per user on the same review set) of the new head vs SM214's `sm209tth` head (1.90964) / SM200LO's
  `sm204tio` head (1.90392). **pass** <= 0; **near** 0 < change <= +0.10% (main session decides); **fail** above. Paired
  95% CI (2,000 user bootstraps, seed 0) and mean |ln error| reported.
- **H3 the same for the grade-weighted answer time** (`marg` = sum over grades of the model's own P(grade) x the head's
  time distribution for that grade, the gate's "grade mixed" figure; replaced heads 1.93292 / 1.92739). This is how the
  app weights the per-grade answer times by the button probabilities (`AnswerTimePrediction::mixed_median_seconds`, the
  recall-within-time curve), so it is where a degraded grade split would show. Same tiers as H2.
- **R1 recalibration go** (G1-G4, SM200's rule); the replaced key's recalibration is reported next to it.

Members (fresh rows of the exported trunks):
- **M1 reproduction:** thk2b at 732 REF, 732 T24, decisive REF and tk0b at 732 T24 equal SM217's committed rows, instant
  and curve LogLoss within 1.5e-6, at least 720 / 743 users. (The matched reproduction: SM214 had smoke R and the 732
  repro; SM219 adds every set the screen judged the two-head on.)
- **C1 two-head curve gate** (SM217's rule, kept by the main session): `sm217tth` curve vs `sm209tth` point <= +0.02%
  and CI upper <= +0.05% on 732 REF, 732 T24 and decisive REF.
- **Q1 grade guards** (SM217's, restated): 4-class CE <= +0.5% and grade-given-pass part <= +1.0% vs the shipped model
  of the same kind (732 REF, point). sm217tth from its fresh rows; sm217tio from SM217's committed REF rows (the same
  trunk, by M1 at T24 and the bitwise grade check). Expected: sm217tth +0.021% / +0.055%; sm217tio +0.174% / +0.416%
  (accepted by the main session 12-12).

Ensemble (T24, the shipped Tiny format):
- **E1 valid:** rows_ok (dumps vs rows within 2e-6), coverage_ok (>= 715 users, no non-finite), the 732 T24 rows
  reproduce SM217's thk2b / tk0b T24 rows within 1.5e-6, no fit user in any training tier.
- **E2 SM160 go** (decides that an ensemble ships): D(w_fit) <= -0.05% and CI upper < 0 vs `sm217tio` alone.
- **E3 the product gains:** the new pair at w_fit vs the shipped ensemble (`sm204tio` + `sm209tth` at 0.66), per-review
  sums on the users where all four dumps exist with identical review sets: <= -0.02% and CI upper < 0 (SM217's bar).
  Reported: the new pair at 0.66 and 0.70, the oracle w (step 0.01), the new two-head alone vs `sm209tth` alone.

**Verdict:** READY iff every criterion passes; NEAR iff only H2 / H3 are near; otherwise NOT READY (the export waits;
the main session decides). The fork weight is w_fit when READY or NEAR.

## Does the Instant-Only at K 0 still give usable grade probabilities?

What SM217 measured (732 REF, vs the shipped model of the same kind; guards 4-class CE <= +0.5%, grade given pass <=
+1.0%): `sm217tio` (tk0b) 4-class CE +0.1737% [+0.1601, +0.1873], grade given pass +0.4155% [+0.3854, +0.4458];
`sm217tth` (thk2b) +0.0209% / +0.0550%. K 0 gives the Hard / Good / Easy split no gradient in the extra pass, so it
drifts with the trunk: about 0.4% worse as a LogLoss of the split, inside the guard, and only one 2,750-step pass from
a model trained on the full 4-class loss. The button probabilities in card diagnostics are rescaled to the shown
retrievability, so they move only by this split. SM219 adds the direct app-side measure: H3 (the grade-weighted answer
time with each model's own P(grade)), for both keys, against the heads they replace. If H3 is near or fails while H2
passes, the grade split is what hurts the answer times and the main session decides.

## Launch, budget, outputs

`launch-sm219-gpu.sh`, detached (WMI, ShowWindow=0). Every GPU step is one `scripts/r01_queue.py` ticket (owner
`sm219`, claim gpu, cap 0.8; 0.92 only for retry passes on missing users). Before every ticket: STOP file, quiet.json
windows (`sm135_block.py`), GPU budget **used + expected <= 380 min** (hard cap; plan about 245: per key smoke 1, head
training ~38, grade 1, time scoring ~15, SM120 ~15, dump ~12; weight-fit data ~8; member re-check ~60; smokes ~3).
Order: smoke R; W; A + B for `sm217tth`, then `sm217tio` (recalibrations in the background on the CPU, 1 thread each,
< 6 GB); M; E; recalibration finish; reports; final check; verdict. Log
`artifacts/small-model/sm219/gpu/launch-sm219-gpu.log`, last line `SM219 DONE` or `SM219 STOP`.

Outputs: run tree (`wt/sm219-run/artifacts/small-model/`): heads `sm219-<key>-head/` (`head.pth`, `ablation-head.pth`,
`master.pth`, `train.json`), gates `sm219/<key>-gate.json`, `sm219/sm219-result.{md,json}`, recalibration
`sm219-recal/sm219-recal-result.{md,json}` and `rows/`, SM120 rows `sm120/gpu/sm120-<key>-rows.jsonl`. Branch tree
(`wt/sm219/artifacts/small-model/sm219/`): `gpu/` logs, time rows `gpu/sm219-<key>-rows.jsonl`, grade checks, member
rows `gpu/sm219-rows-{732,decisive}.jsonl`, `gpu/wfit-T24.json`, `gpu/ens-result.json`, `sm219-verdict.{md,json}`.
Dumps in `wt/sm219/work/ens/` (never committed).

## Deviation after launch (Sat 12-12, about 08:00; launcher only, criteria unchanged)

The launcher's member re-check on the decisive set waited for a hard **765 of 765** users. The first launch stopped at
07:50 with **761 of 765** after 3 passes (cap 0.8, 0.92, 0.92). Checked against SM217's committed decisive rows
(`d58f58a0`): the 4 missing users are exactly the 4 users SM217 lacks for all 7 of its decisive labels (thk2b among
them), every one of the 12 error rows (4 users x 3 passes) is a CUDA out-of-memory error, and the other 761 users
reproduce SM217's thk2b REF rows exactly (instant and curve LogLoss max |d| 0.0; the 732 T24 / REF rows of thk2b and
tk0b too, 723 users, max |d| 0.0). SM216 and SM217 RESULT.md report the same 4 long users out of GPU memory for every
Tiny model. A 765 target could therefore never be met on this GPU.

Change: the decisive target is now **every user SM217 scored for the label, counted on matched users**
(`count_sm217` in the launcher reads SM217's committed rows at `d58f58a0`; today 761 of 761). The 732 set keeps 723.
Nothing else changes: the verdict's M1 was already on matched users with at least 720 / 743 (`MIN_USERS`), C1 and Q1
as pre-registered, the same tolerance 1.5e-6, budget and order. No GPU ticket re-runs (finished steps are kept).

## Costs

- **In the app:** none (same architecture, state format T24, compute; one more pair of package folders).
- **Training (SM217):** tk0b 81,972 reviews/s (SM216's control tc 82,507: 0.99x), thk2b 78,937 (thc 80,791: 0.98x).
- **Replay:** unchanged (1.0x). **8k 10-epoch ETA:** unchanged (no epoch-trainer change).

## Export (a later step, only if READY or the main session accepts NEAR)

HANDOFF.md "Export": package both models (Tiny format `t24`) and their heads (SM214's packaging scripts with the two
keys), the fork change set replacing `sm209tth` and `sm204tio` in the next-family Tiny mapping (old keys stay bundled),
the new ensemble weight for (`Sm217Tth`, `Sm217Tio`), synthetic fixtures only, fork tests, then fork main. No release
build, tag, GitHub release or Hugging Face upload without the user's OK.
