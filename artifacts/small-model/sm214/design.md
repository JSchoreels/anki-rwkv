# Tiny export prep (SM214): design

Pre-registered Thu 2026-12-10 ~06:10, before any GPU ticket and any score of SM214 (only the CPU proof ran). Branch
`sm214` (from `origin/main` `7cef3024`), worktree `C:/Users/jonat/workspace/wt/sm214`. Run tree: branch `sm214-run`
(from `origin/export-instant-lo` `26f9ab7c`), worktree `C:/Users/jonat/workspace/wt/sm214-run`. Track: small model.

## Why

D-1209-03 / D-1210-01: the six-layer Tiny two-head with session inputs distilled from Big with session inputs (SM187)
(SM207 arm T) plus SM197's extra pass with curve loss weight 2 (SM209 arm X2) replaces the next-family Tiny two-head
`sm197tth`; Small does not change (SM210 no go). Before the fork gets it, the same two things D-1208-02 did for the
Instant-Only models are needed, because both read the replaced model:

1. **The answer-time head.** A head reads its frozen trunk's states, so the new trunk needs its own head, fitted with
   the SM200 recipe exactly as SM200 did for `sm197tth` (and SM200LO for `sm204tio` / `sm205sio`), with the SM200 gate
   and the rolling recalibration go check.
2. **The Tiny instant-ensemble weight.** The fork's `NEXT_TINY_LO_INSTANT_ENSEMBLE_WEIGHT = 0.70` was fitted for
   (`sm197tth`, `sm204tio`). The new pair (`sm209tth`, `sm204tio`) gets its own fit with the same protocol (SM160).

## The chosen checkpoint (seed)

SM209 arm X2 ran on SM207 arm T's two cool-down seeds (same extra-pass seed 2025). Both passed the rule alone. The
pre-registered pick for the export is the lower instant + curve LogLoss change on the 732 set at REF vs the control
(`sm209-result.json` `rule.x2.seed_alone`, control `c1`):

| seed | base | instant 732 REF | curve 732 REF | sum |
|---|---|---|---|---|
| **a = `x2`** | SM207 arm T seed 2025 (`b3146611`) | -0.0937% [-0.1259, -0.0659] | -0.0083% [-0.0245, +0.0073] | **-0.1020%** |
| b = `x2-s2` | SM207 arm T seed 2026 (`052c00dc`) | -0.0856% [-0.1188, -0.0569] | +0.0026% [-0.0259, +0.0325] | -0.0830% |

Seed a also leads on 732 T24 (instant -0.0961% vs -0.0810%, curve -0.0097% vs +0.0037%) and ties on the decisive
curve (+0.0052% both, with a narrower CI). **Chosen: `x2`**, master
`C:/Users/jonat/workspace/wt/sm209/work/sm209-train/sm209-x2/master.pth`, sha256
`ec767ed658ed2a50ea134c85e36481c08291452569309e80e3f2985411f2bc33` (= `train-sm209-x2-result.json`), 185,825
parameters, `w64-c1-d2p1u1`, session inputs, trained in `wt/sm195-run` `7b7a86c7`. Fork key **`sm209tth`** (pattern
`sm<experiment that produced the checkpoint><size t><role tth>`, as `sm197tth`, `sm204tio`). The master lives in a
git-ignored work folder: read only, sha256 checked by the launcher before every run.

## Trees

- The head scripts (`scripts/sm117_head.py`, `sm117_check.py`, `sm117_timelib.py`, `sm120_fast.py`, `sm125_recal.py`)
  and the session-input scorer exist only on the run-tree lineage (`wt/sm195-run` `7b7a86c7` + the sm140 head scripts =
  `sm200` -> `export-instant-lo`), not on main. So the code runs in a new run tree `sm214-run` cut from
  `export-instant-lo` (the exact tree SM200LO ran in), with one commit: the `sm209tth` model entry in
  `scripts/sm117_head.py` (session inputs, sha256 pinned, `existing: None`, label `x2`, tuple `SM214`) and its head folder
  in `scripts/sm120_fast.py` (`wt/sm214-run/artifacts/small-model/sm214-sm209tth-head`). No recipe or rule code changed.
- Branch `sm214` (from main) holds this design, the launcher, the GPU smoke R script, the ensemble scripts, the verdict
  script, the handoff and (after the read-out) the results.

## What runs (exactly SM200 / SM200LO; nothing new in the recipe)

**Part A, answer-time head** (SM200 design "Part A rules"): MLP inputs (346 for the six-layer Tiny) -> 128 -> 4 grades x
16 log-time bins, trained alone on the frozen model with the explicit-only ablation; 1,991 training users of SM117's plan,
first 400,000 reviews each, one pass, AdamW lr 2e-3, 2% warm-up, cosine, batch 8,192, seed 0, buffer 1M rows; show-time
inputs (`e2s-query`), same-day reviews included, `SM179_INPUTS=session`, `PYTORCH_JIT=0`; scoring on the 732 set
(723 users, 722 in the gate pool), fp32, leak-free (deleted cards: neighbour). Steps: smoke, head training, bitwise grade
check (5 users, two scorer processes), scoring, `decide`, `report`.

**Part B, rolling recalibration** (SM200 design "Part B rules", = SM140 / SM128 / SM125): SM120 scoring, per-review
dump (checked against the SM120 sums within 1e-5), CPU rolling Platt scaling (7-day blocks, latest 30,000 earlier
reviews, raw before 1,000), the G1-G4 go rule over 21 cells.

**Part C, Tiny instant ensemble** (SM160 protocol, as D-1208-02 / export-instant-lo `ens/`): T24
(`w8+lr2.16.4q8x8@e2s-query`, the shipped Tiny format); E(w) = sigmoid(w logit p_IO + (1-w) logit p_TH), two-head
`sm209tth` (tag `x2`), Instant-Only `sm204tio` (tag `io-lo`); w fitted on the grid 0.00..1.00 (step 0.01) on SM160's
100 training users (CPU, before any 732 row); then the 732 set (723 users) on the GPU with the per-review dump; D = % of
E(w_fit) vs the Instant-Only model alone, paired user bootstrap 2,000 draws seed 0; oracle w reported.

**Training mode.** Nothing here runs the cool-down trainer, so F22 (D-1209-04) does not apply; the head trainer and all
scorers run as in SM200 / SM200LO (deterministic).

## Proofs

- **CPU proof** (done, `wt/sm214-run/artifacts/small-model/sm214/check-cpu-sm214.{json,out}`, copied here):
  `sm117_head.py check --models sm209tth` with `SM179_INPUTS=session PYTORCH_JIT=0`, SM200's C0-C10: **12 checks PASS
  (51 s)** (frozen trunk written back bitwise, capture path bitwise, train path = score path, scorer grade bitwise, show-time
  audit, labels, loss = metric, session inputs fed). The SM125 CPU proofs (`sm125/check-cpu.json`) are inherited.
- **GPU smoke** (the launcher's first tickets, after SM213): (R) `sm214_gpu_check.py`: the run tree's scorer reproduces
  SM209's committed `x2` REF rows (`origin/sm209` `gpu/sm209-rows-732.jsonl`, `w8+s8hx8`) on users 2388, 4676, 1712,
  instant and curve within 1.5e-6; then SM138's per-model smoke (head training on 4 users incl. the longest, time scoring
  of 3 users, bitwise grade check of 2); then SM140's dump smoke (3 users vs the SM120 sums within 1e-5).
- **Ensemble data path.** The CPU weight fit (100 users) runs the same scorer and dump; the 732 rows must reproduce
  SM209's `x2` and SM204's `io-lo` T24 rows within 1.5e-6 (`valid`). The report-only comparison with the current
  ensemble was self-tested on the current pair's own dumps (0.0 on 723 users).

## Pass criteria (pre-registered; `sm214_verdict.py`, run by the launcher before `SM214 DONE`)

- **H1 SM200 gate** of the new head: grade unchanged bitwise (5 users, rows and dumps) AND the head beats both
  answer-time baselines (the card's last time, the user's running median) on time LogLoss and mean |ln error|, each paired
  difference with its 95% CI below 0.
- **H2 at least as good as the head it replaces** (SM200's `sm197tth` head: time LogLoss 1.91235, mean |ln error|
  0.48625, 722 users): the pooled answer-time LogLoss (all rows, 722 gate users, paired per user on the same review set)
  of the new head <= the replaced head's. **pass** if the change <= 0; **near** if 0 < change <= +0.10% (the main session
  decides; the export waits); **fail** above +0.10%. The paired 95% CI (2,000 user bootstraps, seed 0) and mean |ln
  error| are reported. (SM200LO's new heads were -0.09% / -0.17% vs the heads they replaced.)
- **R1 recalibration go** (G1-G4, SM200's rule) for `sm209tth`; the `sm197tth` recalibration (SM200: go, 12 / 21 raw,
  21 / 21 recalibrated) is reported next to it.
- **E1 ensemble result valid**: rows_ok (dumps vs rows within 2e-6), coverage_ok (>= 715 users, no non-finite), the 732
  rows reproduce SM209 `x2` and SM204 `io-lo` T24 rows within 1.5e-6, no fit user in any training tier.
- **E2 ensemble go** (decides the weight, not readiness): D(w_fit) <= -0.05% and CI upper < 0 vs `sm204tio` alone. go:
  the fork gets `w_fit` for (`sm209tth`, `sm204tio`); no go: no ensemble for the new pair (None) and the main session is
  told. Reported: w_fit vs the oracle w, D at the current 0.70, and (report only) the new ensemble vs the current
  next-family Tiny ensemble (`sm197tth` + `sm204tio` at 0.70) and the new two-head alone vs `sm197tth` alone, paired on
  723 users.

**Verdict:** READY iff H1, H2 pass, R1 go and E1 valid; NEAR iff only H2 is near; otherwise NOT READY (the export
waits; the main session decides).

## Launch, budget, outputs

`launch-sm214-gpu.sh`, detached (WMI, ShowWindow=0). At launch it starts the CPU weight fit in the background
(`ens/run_wfit_cpu.sh`, 3 processes x 3 threads, about 40 min, each process well under 6 GB), then waits until the last
line of `wt/big-app-curve/artifacts/small-model/sm213/gpu/launch-sm213-gpu.log` is `SM213 DONE` or `SM213 STOP`
(polling 5 min). Every GPU step is one `scripts/r01_queue.py` ticket (owner `sm214`, claim gpu, cap 0.8; 0.92 only for
retry passes on missing users). Before every ticket: STOP file, quiet.json windows (`sm135_block.py`), GPU budget
(used + expected <= 160 min; plan about 105: SM200LO's Tiny steps 79 + ensemble 25 + smokes). Order: smoke R; A; B (the
recalibration runs in the background on the CPU, 1 thread); C; reports; final check; verdict. Log
`artifacts/small-model/sm214/gpu/launch-sm214-gpu.log`, last line `SM214 DONE` or `SM214 STOP`.

Outputs: run tree (`wt/sm214-run/artifacts/small-model/`): head `sm214-sm209tth-head/` (`head.pth`, `ablation-head.pth`,
`master.pth`, `train.json`), gate `sm214/sm209tth-gate.json`, result `sm214/sm214-result.{md,json}`, recalibration
`sm214-recal/sm214-recal-result.{md,json}` and `rows/`, SM120 rows `sm120/gpu/sm120-sm209tth-rows.jsonl`. Branch tree
(`wt/sm214/artifacts/small-model/sm214/`): `gpu/` logs, time rows `gpu/sm214-sm209tth-rows.jsonl`, grade check,
`gpu/ens-result.json`, `gpu/wfit-T24.json`, `sm214-verdict.{md,json}`. Ensemble dumps in `wt/sm214/work/ens/` (never
committed).

## Export (a later step, only if READY)

See HANDOFF.md "Export": package the model (`sm209tth`, Tiny format `t24`) and its head, fork change set replacing
`sm197tth` in the next-family Tiny mapping, the new ensemble weight, synthetic fixtures only, fork tests, then fork main.
No release build, tag, GitHub release or Hugging Face upload without the user's OK.
