# Answer-time heads for the next family (SM200): design

Pre-registered Fri 12-04 ~01:30, before any GPU ticket and any score of SM200.

**Why.** The user said go on 12-04 ~00:50 ("Let's do it") to answer-time heads for the six next-family models. The fork's
`next-family` branch does not switch the default sizes yet because these models have no answer-time head (Card Info would
lose its answer-time estimates; `rc-next-family/HANDOFF-next-family.md`, open question 1). A head reads its frozen
trunk's internal states, so every new trunk needs its own head, and the 11-28 family's per-user rolling recalibration of
the timed predictions must be validated again per model with the same go rule.

**What answer time means.** The answer time is the whole time on the card, front and back together: from the moment the
question is shown to the moment a grade button is pressed, capped at the preset's maximum answer seconds. "Recall within
S s" = recalled (Hard, Good or Easy) and answered within S s, reading the back included. The moment "Show answer" is
pressed is not stored, so a front-only time cannot be computed.

## Branch and tree

Branch `sm200`, worktree `C:/Users/jonat/workspace/wt/sm200` (code tree and run tree at once, as SM138 / SM140). It is
cut from `origin/sm195-run` (`7b7a86c7`, the run tree that trained and scored the Small and Tiny session models: session
inputs (SM179, `cd220759`), the `fork::` scorer with the session columns (SM187, `3709e917`), SM189's write-back hook
(opt-in, off)) with `origin/sm140` (`f7a32b48`) merged in (merge `747f4736`, no conflict): the head scripts of the time
heads for the family (SM117) / for the new candidates (SM119) / for the six-layer Tiny (SM138)
(`scripts/sm117_head.py`, `sm117_check.py`, `sm117_timelib.py`), the fast Good/Easy prediction scorer (SM120,
`scripts/sm120_fast.py`) and the rolling recalibration (SM125 / SM128 / SM140, `scripts/sm125_recal.py`), plus their
read-only inputs (`artifacts/small-model/sm117/` plan, priors, baselines, user lists; `sm120/priors.json`;
`sm125/check-cpu.json`). The sm140 side added only those five scripts outside `artifacts/`, so the merge leaves the
session-input code unchanged.

## Models (frozen, read only; sha256 pinned in `scripts/sm117_head.py`, equal to `rc-next-family/EXPORT.md`)

| key (= fork package) | model | kind, arch | head inputs | master | recorded REF rows |
|---|---|---|---|---|---|
| `sm197tth` | the six-layer Tiny two-head model with session inputs and one extra pass (SM183, SM197) | expertium `w64-c1-d2p1u1` | 346 | `wt/sm197/work/sm197-train/sm197-tth-ctl/master.pth` (`aac37db7`) | sm197 `tth-ctl` |
| `sm189tio` | the six-layer Tiny Instant-Only model with session inputs and one extra pass (SM183, SM189) | expertium `w64-c1-d2p1u1` | 346 | `wt/sm189/work/sm189-train/sm189-b-ctl/master.pth` (`e0816e5a`) | sm189 `b-ctl` |
| `sm195th` | the Small two-head model with session inputs and one extra pass (SM185, SM195) | expertium `w64` | 474 | `wt/sm195/work/sm195-train/sm195-th-ctl/master.pth` (`73eebab2`) | sm195 `th-ctl` |
| `sm197sio` | the Small Instant-Only model with session inputs and one extra pass (SM185, SM197) | expertium `w64` | 474 | `wt/sm197/work/sm197-train/sm197-sio-ctl/master.pth` (`d4cdf423`) | sm197 `sio-ctl` |
| `sm187` | the Big two-head model with session inputs (SM187) | fork | 1,306 | `wt/sm179-run/artifacts/small-model/sm187-big-ses/expertium/big-showtime/master.pth` (`88d28830`) | sm187 `sm187-big-ses` |
| `sm188` | the Big Instant-Only model with session inputs (SM188), epoch 2 | fork | 1,306 | `wt/sm179-run/artifacts/small-model/sm188-big-ses-e2/expertium/big-inst/master.pth` (`2f8d94ea`) | sm188 `sm188-big-ses` |

Head inputs = the 11-28 rule unchanged: layer-normalised (no affine) residual after the input encoder and after each layer
round, the instant head's hidden layer, and the 26 explicit time features. The session inputs widen the input layer
(92 -> 98) but not the residual, so the head widths are those of the 11-28 heads of the same architecture (Big 1,306,
Small 474, six-layer Tiny 346); the fork's answer-time runtime already accepts these three widths.

**Session inputs.** Every Python process of SM200 runs with `SM179_INPUTS=session` and `PYTORCH_JIT=0`, the convention
of the session runs (SM185, SM187, SM188, SM189, SM197): `rwkv/extra_inputs.py` then adds the six session columns
(`sm179_gap`, `sm179_n10`, `sm179_n60`, `sm179_sess_min`, `sm179_sess_pos`, `sm179_sess_again`, z-scored with the
SM179 constants) to the frame in `get_rwkv_data`, which both the head-training batch (`show_time_batch`) and the
scorer's batch (`LeakBatches`, `e2s-query`) go through. `verified_master` refuses a model whose `extra_inputs` mode
differs from the process's, so a next-family key cannot run without the session columns (and an 11-28 key cannot run
with them).

## Part A rules: the answer-time head (exactly SM138's = SM119's = SM117's)

Same recipe: MLP inputs -> 128 -> 4 grades x 16 log-time bins, zero-initialised output, censored cross-entropy of the
true grade's bins, trained ALONE on the frozen model (no model parameter trainable or in the optimizer), the
explicit-only ablation head in the same pass; 1,991 training users of SM117's plan, first 400,000 reviews each, one
pass, AdamW lr 2e-3 with 2% warm-up and cosine, batch 8,192, seed 0, shuffle buffer 1M rows (Big 500k); show-time
inputs (`e2s-query`), same-day reviews included; scoring on the 732 set (723 users, 722 with time rows), fp32, full
history, leak-free (deleted cards: neighbour); the same S grid (3, 5, 8, 10, 15, 20, 30 s) and baselines. Steps per
model: smoke, head training, grade-unchanged check, scoring of the answer time and of P(recall within S seconds),
`decide`, `report`.

**Gate per head (go / no-go, fixed):** pass iff (1) **grade unchanged**: the show-time grade scorer
(`small_model_heldout.py`, w8+s8, `--inputs e2s-query --split-existing --deleted-cards neighbour`) gives every grade
field and every per-review dump array bitwise equal for the release and the trunk written after head training, on
SM82c's 5 grade users, in two separate scorer processes; and (2) the head **beats both answer-time baselines** (the
card's last time, the user's running median per grade) on the censored answer-time LogLoss and on the mean |ln error|,
each paired review-weighted difference with its 95% CI (2,000 user bootstraps, seed 0) below zero (all rows).
Reported: the answer-time LogLoss of the head, the ablation and both baselines, all rows and the later-day subset.

**Reliable (a report, not a go / no-go):** at a given S the head's P(recall within S seconds) is reliable iff its ECE
(20 equal-mass bins) is below 0.01 and its LogLoss is below both baseline (a) (the model's own P(grade) x the user's
running share of earlier answers of that grade under S) and baseline (b) (the user's running rate of the event), each
paired difference with its 95% CI below zero. A model is reliable iff it is reliable at all seven S.

The 11-28 heads of the same size (SM119 / SM138 results; the time heads for the family (SM117) for Big) are compared as
information only (different trunk, same rules).

## Part B rules: rolling recalibration (exactly SM140's = SM128's = SM125's)

- **SM120 scoring** of each model with its new head (the baselines and the dump check; same code, priors
  `sm120/priors.json`, 732 set, cap 0.8 then 0.92 for missing users), rows in `sm120/gpu/sm120-<key>-rows.jsonl`.
- **Dump** (GPU, `sm125_recal.py dump`): per review the 33 event probabilities, grade, duration, day; every user's dump
  checked against the SM120 sums (same review sha256, counts, LogLoss / Brier / sum of p within 1e-5 relative).
- **Scheme** (CPU, `sm125_recal.py recal`): per user, causal, rolling Platt scaling: 7-day blocks, (a, b) fitted on the
  user's latest 30,000 scored reviews of strictly earlier days; raw model before 1,000 earlier reviews; Newton fit
  warm-started; fewer than 20 positives or negatives keeps the raw model; clamps a in [0.05, 20], b in [-15, 15];
  repair (non-decreasing in S, Easy within Good or Easy within recalled, each timed event at most the raw P(set)).
  Grade-only P(set) is not recalibrated.
- **Reliable** at an event and S: ECE (20 equal-mass bins) below 0.01 and LogLoss below every SM120 baseline of the
  event, each paired review-weighted difference with the 95% CI (2,000 user bootstraps, seed 0) below 0 and at least
  0.05% of the baseline's LogLoss.
- **Go rule per model** over S in {2, 3, 4, 5, 6, 8, 10} and the three timed events (Good or Easy, recalled, Easy
  within S s), 21 cells: **G1** all 21 cells reliable after recalibration; **G2** "Good or Easy within 4 s":
  recalibrated LogLoss below raw with the CI below 0 and at least 0.05%; **G3** no cell where the recalibrated LogLoss is
  worse than raw with the CI above 0; **G4** P(Good or Easy) and P(Easy) (grade only, raw) reliable. **Go** iff G1-G4
  all hold. Verdict: go if all six are go, otherwise the models that are go are named.

## Expressiveness (SM142)

How expressive the answer-time predictions are (SM142) was a description, not a go / no-go, and not part of the 11-28
release checks (the release used the head gates of SM117 / SM119 / SM138 and the recalibration go of SM125 / SM128 /
SM140). SM200 does not run it. If the user wants it for the new heads, it is a separate later step (one GPU dump per
model with the SM142 script); the SM200 rows already carry the calibration and AUC read-outs of the head report.

## Changes against SM138 / SM140 and their proof

Source changes (commit after the merge, before any GPU ticket):
- `scripts/sm117_head.py`: the six model entries (`extra_inputs: "session"`, `existing: None` because their recorded
  rows are at w8+s8hx8, not w8+s8), `NEXT_FAMILY`, `RUN = "sm200"`, the session-mode guard in `verified_master`,
  `gradecompare` accepts `existing: None`, the report title. No recipe or rule code changed.
- `scripts/sm117_check.py`: C0 checks the masters of the checked models only; C4a's revlog edit also applies to the
  session reads of both exports (duration + 5 s with the show time kept; those reads carry no interval column); new
  **C10 session inputs** per model: the process mode is `session`, the batch is 98 wide with the six session columns
  live (nonzero spread, finite), the model's input layer is 98 wide, and `info` refuses the key without
  `SM179_INPUTS`.
- `scripts/sm120_fast.py`: `HEAD_DIRS` of the six SM200 heads (`artifacts/small-model/sm200-<key>-head`).
- `scripts/sm125_recal.py`: report title from `SM125_TITLE` (output folder `SM125_TAG=sm200-recal`).

**CPU proof** (`sm117_head.py check --models sm197tth,sm189tio,sm195th,sm197sio,sm187,sm188` with
`SM179_INPUTS=session PYTORCH_JIT=0`, `check-cpu-sm200.json` / `.out`): SM117's C0-C9 on all six models plus C10. What
it proves: the trunk is frozen and written back bitwise (C1), the head inputs are built exactly as for the 11-28 heads
(C1 widths 346 / 474 / 1,306, C3 the capture path gives every model output bitwise the stock forward's, C8 the training
batch's features equal the scorer's), the grade predictions do not change (C7: scorer rows and per-review dumps of the
release and the trunk after head training bitwise equal), show-time causality (C4a, C4b), labels (C5), loss = metric
(C6), and the session inputs are fed (C10). The SM125 CPU proofs P1-P8 (`sm125/check-cpu.json`) are inherited
unchanged (recipe untouched). The launcher refuses to start unless `check-cpu-sm200.json` passed for all six.

**GPU smoke** (the launcher's first tickets): (R) `sm200_gpu_check.py`: the sm200 tree's scorer reproduces the
committed REF rows (w8+s8hx8) of all six frozen models on users 2388, 4676, 1712, instant and curve LogLoss within
1.5e-6 (SM189 / SM197 tolerance), proving the data path feeds the session inputs exactly as the models were trained and
scored; (per model) SM138's smoke: head training on 3 small users + the longest user cut at 400k (peak GPU memory
recorded in the log; a skipped user stops Small / Tiny, is reported for Big), time scoring of 3 users, bitwise grade
check of 2 users; (once) SM140's dump smoke on 3 users vs the SM120 sums within 1e-5.

## Launch, budget, outputs

`launch-sm200-gpu.sh`, detached (WMI hidden). It waits for `SM199 DONE` / `SM199 STOP` (new lines only) in
`wt/sm199/.../gpu/launch-sm199-gpu.log` (polling every 5 min), then for the RC agent's GPU work (any
`rc-next-family/**/launch-*.sh` alive or an `rc-next-family` ticket in the queue; after 120 min without a queue ticket
it goes on, the queue serializes tickets). Before every ticket: STOP file, quiet.json windows (`sm135_block.py`), GPU
budget used + expected <= 840 min (the 14 h hard stop; plan about 11 h). GPU cap 0.8 (0.92 only for retry passes on
missing users, as SM117 to SM140). Order: Tiny two-head, Tiny Instant-Only, Small two-head, Small Instant-Only, Big
two-head, Big Instant-Only; per model A then B (the CPU recalibration runs in the background, 1 thread).

Outputs: heads `artifacts/small-model/sm200-<key>-head/` (`head.pth`, `ablation-head.pth`, `master.pth`,
`train.json`); gates `sm200/<key>-gate.json`; result `sm200/sm200-result.{md,json}`; recalibration
`sm200-recal/sm200-recal-result.{md,json}`, rows `sm200-recal/rows/`; SM120 rows `sm120/gpu/sm120-<key>-rows.jsonl`;
logs in `sm200/gpu/`. Log `sm200/gpu/launch-sm200-gpu.log`, last line `SM200 DONE` or `SM200 STOP`.

## Export to the fork (a later step, only for heads that pass)

For each model whose head gate passes (and whose recalibration is go, or with the recalibration verdict stated if not):
package the head as the 11-28 heads were (`wt/fork-rc-export/artifacts/small-model/fork-rc/time_heads_package.py`,
which produced the SM138 heads of fork commit `aecc5b09d`): trunk check (the head folder's `master.pth` equals the
released master and the fork package's `weights.f32.bin` tensor for tensor), `time_head.f32.bin` (`ARWKVWEIGHTS1`),
`time_head.int8.bin` (`ARWKVWEIGHTS8PC1`), `time_head.json` (format_version 2), and a synthetic-user parity fixture
`rslib/src/rwkv/testdata/<key>-time-vectors.json.gz` (users 900001 / 900002 only, with the session raw values;
PyTorch head logits f32 and int8, grade-bin probabilities within 1e-5 of the NumPy check as `check_time_vectors.py`).
Run with `SM179_INPUTS=session` and `SM179_TIME_DATA=<synthetic show-time export>`. Copy into
`rc-next-family/models/<key>/` and the fork branch `next-family` (`wt/fork-next-family`, `qt/aqt/rwkv_inference/<key>/`).
No release build, tag or upload without the user's OK.
