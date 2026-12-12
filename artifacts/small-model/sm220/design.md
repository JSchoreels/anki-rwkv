# Small recall-weighted seed check (SM220): design

Written Sat 2026-12-12 about 08:50, before any GPU ticket of this run (only the CPU proofs below ran). Branch `sm220`
(from `origin/main` `da0d18e8`), worktree `C:/Users/jonat/workspace/wt/sm220`. Track: small model. Follows SM217
(branch `sm217`, `RESULT.md` d58f58a0), whose optional Small arm is the only thing re-run here.

**No run-tree change, no new training code.** The extra pass and the scorer run in SM197's run tree
`C:/Users/jonat/workspace/wt/sm195-run` (`7b7a86c7`, clean, unedited), as SM209, SM216 and SM217. The wrapper is SM216's
`sm216_train.py`, byte-identical (sha256 `2c2a3987...`, equal to origin/sm216's and origin/sm217's). The only new
files are this run's check, smoke, report and launcher scripts.

## What SM217 left open

SM217's optional Small arm **sk0** (the next-family Small Instant-Only model (SM205, `sm205sio`) plus one extra pass with
the binary recall loss only, `loss = BCE(recall) + K x CE(grade | pass)` at K 0, seed 2025) is a **free-bar GO on one
seed**:

| sk0 (seed 2025) | 732 REF | 732 F6 (shipped Small format) | decisive REF |
|---|---|---|---|
| vs the next-family Small Instant-Only (SM205, `sm205sio`) | -0.0264% [-0.0330, -0.0204] | -0.0248% [-0.0317, -0.0184] | -0.0204% [-0.0263, -0.0147] |
| vs the matched control (SM216 sc, same pass with the stock loss) | -0.0310% [-0.0357, -0.0267] | -0.0306% [-0.0357, -0.0259] | -0.0289% [-0.0334, -0.0246] |

Guards (732 REF, vs `sm205sio`): 4-class cross-entropy +0.0666% (limit +0.5%), grade given pass +0.1732% (limit +1.0%).
Training 38,550 reviews/s = 0.996x of sc. The decisive set clears the -0.02% bar by 0.0004% only. The free-change bar
(D-1202-07, memory "Minimum effect": >= 0.02% with CI upper below 0, after a seed-noise check) needs a second seed before
anything is exported.

## Does the Small ship as an ensemble? No

Checked on fork main (`C:/Users/jonat/workspace/anki`, `origin/main` 602c8d2a1, read only):
`rslib/src/rwkv/runtime.rs::instant_ensemble_weight` returns a weight only for the Tiny pairs
(`Sm130Th + Sm130Io`, `Sm197Tth + Sm189Tio`, `Sm197Tth + Sm204Tio`, `Sm209Tth + Sm204Tio` at 0.66); every other pair,
Small included, returns `None` (fork tests assert `small.instant_ensemble_weight() == None` and `next_small.instant_ensemble_weight() == None`). D-1208-02 fitted an ensemble
weight for Tiny only, D-1210-01 kept the Small two-head `sth` unchanged, D-1210-03 changed the Tiny pair only. So the
next-family Small RWKV-Instant is the Small Instant-Only model (`sm205sio`) alone, and:
- **the judge is the single model** (instant LogLoss of the Small Instant-Only on the three sets), exactly SM217's Small
  rule; no ensemble statistic and no per-review dumps;
- **no Small two-head K 0.2 arm.** The Small two-head's instant head does not reach RWKV-Instant in the fork, so a
  recall-weighted pass on it cannot move what ships (SM217's Tiny two-head arm thk2 only mattered through the Tiny
  ensemble, and even there it added about 0.004%). Building a Small instant ensemble would be a new product change, not
  part of this seed check.

## The question

**Does SM217's Small arm sk0 (binary recall loss, K 0) reproduce on a second seed, so that the Small Instant-Only with
this extra pass is a seed-checked free-bar GO (at least 0.02% instant LogLoss, CI upper below 0, on all three sets),
with the grade guards and the training-speed budget holding?**

## Arm (pre-registered)

| tag | base | recipe | K | seed | role |
|---|---|---|---|---|---|
| sc | `sm205sio` | SM197's Small Instant-Only extra pass, stock loss (SM216, **reused**: rows on origin/sm216) | 1 | 2025 | matched control of seed a |
| sk0 | `sm205sio` | as sc, `sm216_train.py --kappa 0` (SM217, **reused**: rows on origin/sm217) | 0 | 2025 | seed a |
| **sk0b** | `sm205sio` | sk0's exact command, only `--seed 2026` and `--out` changed | 0 | **2026** | seed b (this run) |

Extra pass: 5,000 gate users in `random.Random(seed)` order, phase A 500 users (head only), phase B 5,000 users, AdamW,
2,750 steps, hard labels, no teacher, session inputs, max 40,960 reviews per user (SM197's Small cap), `--workers 6
--memory-fraction 0.8`. With seed 2026 phase B is the same 5,000 users in a different order and phase A shares only 48
of its 500 users with seed 2025 (proof P2), so seed b also re-draws the data order, as SM217's seed b did.

Folder (not committed): `wt/sm220/work/sm220-train/sm220-sk0b/`.

## G1: the matched-control check

Reused, as SM217 did for its Instant-Only arms: SM216's G1 was **bitwise** (origin/sm216 `gpu/check-ctl-sm216.json`), the
tree and the wrapper are the same bytes (P0), and sk0b's command equals sk0's except `--seed` and `--out` (P0 compares
the launcher's argv with sk0's recorded argv). SM217's seed-b rule has no control comparison (the control comparison
is seed a's, sk0 vs sc: -0.031%), so no seed-2026 control is trained.

## Proofs (CPU, `sm220_check.py cpu` -> `check-cpu-sm220.json`; ALL OK before launch, 35 s)

- **P0 trees and inputs.** Both run trees at their commits and clean; sha256 of `sm205sio` (`27311904...`) and of
  SM217's sk0 master (`bc71ba01...`, used by S2); `sm216_train.py` here = origin/sm216's = origin/sm217's; SM216's G1
  verdict bitwise; SM217's sk0 result.json complete, seed 2025, K 0, run tree 7b7a86c7 clean, base `sm205sio`, and its
  argv (without `--out` / `--seed`) equals the launcher's sk0b argv. OK.
- **P1 the wrapper at K 0, seed 2026, Small** (`sm205sio`, w64, users 2388 + 4676 x 600 reviews, both phases, CPU): runs,
  finite losses, result.json records kappa 0.0 and seed 2026, the master differs from the stock trainer's with the
  same users and seed. OK.
- **P2 seed 2026's user order** (the trainer's code lines checked present, order replicated): phase B is the same 5,000
  gate users in a different order; phase A overlap with seed 2025 is 48 of 500. OK.
- **P3 report selftest.** `sm220_report.py selftest` recomputes SM217's sk0 read-out from the committed rows: all six
  comparisons equal SM217's to four decimals (723 / 723 / 761 users), guards +0.0666% / +0.1732%, "GO (one seed)"; the
  seed-b code path on sk0's own rows gives VALID and the two-seed mean equals seed a's. OK.
- **P4 data separation.** The 5,000 gate users overlap neither the 732 set, nor the 765 decisive users (sha256
  `3edad607...`), nor the 500 sealed final-test users; no smoke or proof user is sealed. OK.

## GPU smoke (`sm220_gpu_check.py` -> `gpu/check-gpu-sm220.json`, the launcher's first ticket)

- **S1:** the K 0 extra pass with seed 2026 on the longest gate user (6810), Small at 40,960 reviews, cap 0.8: exit 0,
  finite losses, peak <= 10,400 MiB, kappa 0 and seed 2026 recorded.
- **S2:** the scorer on SM217's sk0 master, 3 users of the 732 set, REF and F6: instant LogLoss, 4-class CE and binary
  LogLoss equal SM217's committed sk0 rows within 1.5e-6.

## Evaluation

SM197's scorer and flags, unchanged (`wt/sm195-run/scripts/small_model_heldout.py`, one model per ticket): `--inputs
e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets 0,1,3,5,9,16,32,128,300,1000`;
`SM179_INPUTS=session`, `PYTORCH_JIT=0`; memory cap 0.8, retry passes at 0.92 for memory only (at most 3 passes). sk0b on
the 732 set at REF (`w8+s8hx8`), the 765 decisive users at REF, and the 732 set at F6 (`w8+lr2.16.4q6x8`, the shipped
Small format). **Targets = the users the reference run scored** (SM217's sk0 rows: 723 / 761 / 723; the four longest
decisive users run out of GPU memory for every model), read from origin/sm217 at run time; the rule's minimums stay
SM217's (720 on the 732 set, 743 on the decisive set). Shipped, control and seed-a rows are the committed ones
(origin/sm205 `io-lo`, origin/sm216 `sc`, origin/sm217 `sk0`).

## Rule (pre-registered; `sm220_report.py`)

**Statistic.** SM203-SM217's: % of the review-weighted LogLoss sum, paired user bootstrap 2,000 draws, `default_rng(0)`,
95% percentile CI, instant head, users with a finite row for both models and equal benchmark sizes.

**SM217's rule, copied.** SM217 judged a seed-a member against the shipped model and its matched control, and its seed-b
member "valid without the control comparison"; the pick was seed-checked only if seed b passed too. Here:

- **Seed a (sk0, recomputed from the committed rows):** SM217's Small rule unchanged: gains (point <= -0.02%, CI upper
  < 0) on all three sets vs `sm205sio` AND vs the matched control sc; guards vs `sm205sio` (732 REF): 4-class CE
  <= +0.5%, grade given pass <= +1.0% (point). Expected: "GO (one seed)" (P3).
- **Seed b (sk0b) VALID:** gains (point <= -0.02%, CI upper < 0) on all three sets vs `sm205sio`; both guards vs
  `sm205sio`; and training speed >= 0.8x the matched control sc (38,707 reviews/s; speed budget 12-05).
- **Verdict:** **GO (seed-checked)** = seed a GO and seed b VALID; **NO GO (seed b fails)** = seed a GO, seed b not
  valid (the reason is named: no gain, guard, speed); **PENDING** = missing rows, fewer than 720 / 743 users,
  non-finite rows, or sk0b's training not complete.
- **Not the rule (report only):** the mean of the two seeds per set, the "two-seed average model" (per user, the mean
  of sk0's and sk0b's LogLoss sums vs `sm205sio`, same bootstrap), sk0b vs sk0 (seed-to-seed difference = the seed
  noise) and sk0b vs sc. A seed b that misses only the decisive set by a hair is a NO GO by the rule; the report-only
  numbers then tell the main session how close it was.
- **Stopping rule D-1207-01:** a seed-checked GO counts as "a go of at least 0.05%" if the mean of the two seeds on the
  732 set at F6 (the shipped format) is -0.05% or better. Expected about -0.025%: it will not count.

**A GO is a candidate only.** The export is a separate SM (see "Export prep" below).

## Costs (always reported)

- **In the app:** none (same model shape, state, compute and F6 format).
- **Training:** sk0b reviews/s, minutes and peak memory vs the matched control sc (38,707 reviews/s, budget >= 0.8x) and
  vs sk0 (38,550). The loss change is a few elementwise ops: SM217's sk0 ran at 0.996x of sc.
- **Replay:** unchanged (no model-shape or runtime change), 1.0x. **8k 10-epoch ETA:** unchanged (the epoch trainer
  is not touched).

## Queue, budget, ETA

`launch-sm220-gpu.sh` runs detached (WMI hidden), one queue ticket per step (owner `sm220`, cap 0.8). Before every
ticket: STOP file, quiet windows (`sm135_block.py`), budget: used + expected <= `BUDGET_TOTAL` = **240 GPU minutes, the
hard cap** (the whole run stays far under the 8-hour limit even with waits for another agent's ticket).

| step | expected GPU minutes (SM217 sk0 measured) | ticket cap |
|---|---|---|
| GPU smoke (S1 + S2) | about 3 | 20 |
| sk0b extra pass | about 66 (65.2) | 80 |
| 732 REF scoring (+ retry pass) | about 12 (11.4 + 0.5) | 20 |
| decisive REF scoring (+ retries) | about 17 (16.1 + 1.2) | 25 |
| 732 F6 scoring (+ retry pass) | about 17 (15.8 + 0.6) | 25 |
| **total** | **about 115** | cap 240 |

Launch about 08:55 Sat 12-12; `SM220 DONE` about 10:55 if the GPU stays free (another agent may hold it briefly for a
fork export: the queue serialises it, add its minutes).

## Read-out (for the agent that reads the result)

1. Check the end line (`SM220 DONE`) and `gpu/report.out` (`report exit 0` = decided, 2 = pending).
2. Re-run `python sm220_report.py report` (CPU, seconds) and recompute the three sk0b-vs-`sm205sio` comparisons and both
   guards independently (own code, 2,000 bootstrap draws, `default_rng(0)`); they must match `sm220-result.json` to
   four decimals.
3. Check coverage: 723 / 761 / 723 users (the reference run's), no non-finite rows; the only repeated keys may be CUDA
   out-of-memory rows followed by a successful retry (the report reads the last row with a benchmark).
4. Write `RESULT.md`: verdict; seed a and seed b tables (vs `sm205sio`, vs sc for seed a); guards; the mean of the two
   seeds and the two-seed average model (report only); seed-to-seed difference; training table (reviews/s, minutes,
   peak MiB, speed vs sc); GPU minutes; sha256 of sk0b's master; stopping-rule count; "Export prep" decision below.
   Every model as "plain name (ID)".

## Export prep (for a later SM, like SM219 for Tiny; nothing here exports)

Only if the verdict is **GO (seed-checked)**:
- **Which seed:** pre-registered **seed 2026 (sk0b)**: it was not selected on its own result (sk0 was carried forward
  because it passed, so its estimate carries a small winner's-curse bias), as SM217 / SM219 chose seed b for Tiny. Use
  sk0 instead only if sk0b is worse than sk0 by more than 0.005% on the 732 set at F6 or its grade given pass guard is
  above +0.3% (both report-only thresholds, stated here so the choice is not made after seeing the numbers).
- **What the export SM runs (SM219's gates for one key, no ensemble):** new key (e.g. `sm220sio`); answer-time head
  refit on the new trunk (SM200 recipe, as SM200LO for `sm205sio` in D-1208-02); H1 grade unchanged bitwise and head
  beats the card's last time and the user median; H2 head vs the `sm205sio` head (point <= 0); H3 the grade-weighted
  (app button mix) head; R1 recalibration go; M1 fresh rows equal SM220's committed rows; Q1 grade guards. No E gates:
  Small has no instant ensemble weight.
- **Fork (separate agent, after the main session's call):** new `ModelKind`, point the next-family Small Instant-Only
  mapping at it (`sm205sio` stays bundled for the undo), F6 package, synthetic fixtures, parity, Rust tests,
  rc-next-family SHA256SUMS; no ensemble constant. The kuma3 port takes it with the Tiny pair in the same single PR.
- **The trade the main session owns:** K 0 makes the Hard / Good / Easy split slightly worse (sk0: grade given pass
  +0.17%, inside the +1.0% guard; for Tiny the same change gave +0.42% and H3 showed no damage in the app's answer-time
  use). Worth bundling with the Tiny SM217 / SM219 export so the next family moves both sizes at once.

## Risks

- **The decisive set is the tight one** (seed a -0.0204%, the bar is -0.02%). If seed b lands between -0.015% and
  -0.02% there, the rule says NO GO although the two-seed mean may pass: the report-only mean and the two-seed average
  model are there for the main session, the verdict does not change.
- **The extra-pass trainer is not bit-reproducible on the GPU** (SM202 / SM209 / SM210: first difference at 600-700
  users, 1e-5); that is part of what the seed check measures.
- **Another agent may use the GPU** for a fork export: one queue ticket at a time; the launcher waits.
- **A PC restart** (SM217 lost 20 hours to a Windows Update reboot) kills the detached launcher: resume = the same WMI
  command (HANDOFF.md); a finished pass and scored users are kept, an unfinished pass restarts.
