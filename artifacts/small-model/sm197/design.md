# One extra continued-training pass on the next-family candidates (SM197): design

Written Thu 2026-12-03 06:30, after Part 1 (CPU only, committed rows, `sm197_part1.py` -> `part1-result.json`, summary in `RESULT-part1.md`) and before any Part 2 ticket or score. Branch `sm197` (from `origin/main` `cbd96238`), worktree `C:/Users/jonat/workspace/wt/sm197`. No code change is needed: Part 2 runs in SM195's run tree `C:/Users/jonat/workspace/wt/sm195-run` (branch `sm195-run` = `7b7a86c7`, read-only, clean), with its trainer `scripts/sm195_train.py` and scorer `scripts/small_model_heldout.py`. No `wt/sm197-run`. Track: small model.

## The side finding

In the write-back test on Small (SM195), the matched control `th-ctl` was Small two-head with session inputs (SM185) continued by ONE pass of SM189's continued-training recipe without writers (5,000 gate users, seed 2025, hard labels, no teacher, at most 40,960 reviews per user, 68 minutes). Against its own starting checkpoint it scored -0.167% instant [-0.206, -0.133] and -0.018% curve [-0.060, +0.030] on the 732 set (723 users, REF). If that holds, a cheap extra pass improves a release candidate at no cost in the app.

## Part 1 (done before this design; CPU, committed rows only)

Statistic as SM183 / SM189 / SM195 (below). Continued model against its own starting checkpoint, same users:

| model | set / format | users | instant | curve | like-for-like |
|---|---|---|---|---|---|
| Small two-head with session inputs (SM185), + 1 pass (`th-ctl`) | 732 set, REF | 723 | -0.167% [-0.206, -0.133] | -0.018% [-0.060, +0.030] | yes |
| same | decisive users, REF | 761 | -0.155% [-0.197, -0.123] | -0.008% [-0.025, +0.010] | yes |
| same | 732 set, F6 | 723 | -0.165% [-0.204, -0.130] | -0.020% [-0.061, +0.026] | yes |
| six-layer Tiny Instant-Only with session inputs (SM183), + 1 pass at 81,920 reviews (`b-ctl`) | 732 set, REF | 723 | -0.151% [-0.188, -0.118] | (not trained) | yes |
| same | 732 set, T24 | 723 | -0.151% [-0.188, -0.119] | (not trained) | yes |
| same | decisive users, REF | - | start never scored (SM183's budget gate) | | - |
| six-layer Tiny Instant-Only (SM130, the release, no session inputs), + 1 pass (`a-ctl`) | 732 set, REF | 723 | -0.001% [-0.007, +0.005] | (not trained) | yes |
| same | 732 set, T24 | 723 | +0.001% [-0.005, +0.007] | (not trained) | yes |

The gate of the brief (at least -0.05% with the CI below 0 on both the 732 set and the decisive users at REF, for at least one model) is met by Small two-head with session inputs (SM185): Part 2 is launched.

**Reading.** The pass helps both session-input models by about 0.15% instant, and does nothing for the release Tiny without session inputs (SM130) under the identical recipe. SM183 / SM185 started their cool-down from the release recovery epoch with the six session-input weights at zero, so the session inputs (and whatever the network learns to do with them) were trained by one cool-down only; the release model had nothing new to learn. The likely mechanism is therefore "the session-input models are under-trained by one cool-down", not "this recipe beats the release cool-down". If true, the extra pass should help every session-input candidate (Small Instant-Only, Tiny two-head, Big), and the next family's recipe may want a longer cool-down instead of an extra pass. Part 2 tests the two candidates that have no extra pass yet.

## Caveat: the gate users (checked)

The 5,000 gate users of the recipe are training users: `artifacts/accuracy/tiers.json` gate train users are a subset of the 8,000 final-tier train users (overlap 5,000 of 5,000), and every cool-down of SM130, SM183 and SM185 trained on those 8,000. So the extra pass sees no new users; it re-trains on users the starting model already saw. The 732 set and the decisive users are held out from all tiers and from every cool-down (SM189's check, SM195 design), so the comparison is fair. The same pass on the release Tiny (SM130) gives 0.00%, which also shows that "training on the gate users again" with this recipe is not by itself what helps; the gain is tied to the session-input models.

## Part 2 arms (Small first, then Tiny)

| arm | starting model (base) | continued model | recipe |
|---|---|---|---|
| **sio (decides)** | Small Instant-Only with session inputs (SM185), `sm185-io-ses-p2` (sha256 `aa6e61ce...`) | `sm197-sio-ctl` | `sm195_train.py --arm ctl --arch w64 --loss instant`, at most **40,960** reviews per user (the recipe of the Small finding, SM195's `th-ctl`) |
| **tth (decides, if the budget allows)** | six-layer Tiny two-head with session inputs (SM183), `sm183-th-ses-p2` (sha256 `39e59bb3...`) | `sm197-tth-ctl` | `sm195_train.py --arm ctl --arch w64-c1-d2p1u1 --loss both`, at most **81,920** reviews per user (the recipe of the Tiny finding, SM189's `b-ctl`; the smoke falls back to 40,960 if the longest gate user does not fit) |
| (already done) | Small two-head with session inputs (SM185) | SM195's `th-ctl` | Part 1 |

Everything else is SM189's recipe unchanged: the 5,000 gate users in `random.Random(2025)` order; phase A = the first 500 users with the trunk frozen (head lr 2.5e-4, 10% warm-up, half-cosine to 50%); phase B = the 5,000 users reshuffled (trunk lr 1.4e-4, head 0.75 x 2.5e-4, cosine to 0); AdamW (0.9 / 0.99, eps 1e-8, weight decay 1e-4, clip 1.0), one step per 2 users (2,750 steps); show-time `e2s-query` inputs, deleted cards "neighbour", session inputs on; BF16 compute copy of an FP32 master; seed 2025. `--loss instant` trains the instant head's 4-class cross-entropy (the curve head is not trained, as in the Instant-Only cool-down); `--loss both` is the stock two-head loss with hard labels and no teacher. No writers. `sm195_train.py` with `--arm ctl` is the stock model and loss bit for bit (SM195 proofs K1a / K1b), and with `--arch w64-c1-d2p1u1 --loss instant` it trains exactly as `sm189_train.py` (K1a).

Start-side scorings that committed rows do not have, done in the same run tree so both sides share the scorer:

- Small Instant-Only with session inputs (SM185) at F6 on the 732 set (SM186 scored only its two-head model at F6).
- six-layer Tiny Instant-Only with session inputs (SM183) at REF on the decisive users (completes Part 1's Tiny Instant-Only pair; report only, its continued side was already known).

**Big is not run tonight.** Big two-head (SM187) and Big Instant-Only (SM188) train at about 15,000 reviews/s with session inputs, so one pass of 150 M reviews is about 2.8-3 h per model (more if the longest users force a 20,480 cap), plus about 1.5-2 h of scoring (732 set REF and F6, decisive users REF; the 7 longest 732-set users do not fit with Big): about 4.5-5 GPU hours per Big model, 9-10 h for both.

## Evaluation

Scorer `scripts/small_model_heldout.py` of `wt/sm195-run`, one model per ticket: `--inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets 0,1,3,5,9,16,32,128,300,1000`, `SM179_INPUTS=session`, `PYTORCH_JIT=0`, GPU cap 0.8 then retry passes at 0.92 for memory only. No dumps.

- **Sets.** The 732 set (`eval-users-732-fit.json`, 723 users) and the 765 decisive users (`users-decisive.json`, sha256 `3edad607...`, the copy of SM183 / SM185 / SM189 / SM195; 761 scored before).
- **Formats.** REF `w8+s8hx8` on both sets; the shipped format on the 732 set: **F6** `w8+lr2.16.4q6x8` for Small, **T24** `w8+lr2.16.4q8x8` for Tiny.
- **Starting-model rows.** Small Instant-Only (SM185): REF 732 / decisive from SM185's committed rows, F6 scored here. Tiny two-head (SM183): REF 732 / decisive from SM183's committed rows, T24 from SM186's committed rows. The smoke checks that this run tree reproduces those committed rows.

## Rule (pre-registered; `sm197_report.py`)

Statistic, per head: % = 100 x (sum over users of LogLoss x reviews of the continued model / the same of its starting model - 1), benchmark rows, paired user bootstrap with 2,000 draws (`numpy.random.default_rng(0)`), 95% CI, on the rule users (a finite row for both models on both heads, equal benchmark sizes). Heads: instant (`instant`) and curve (`ahead`).

The extra pass is free in the app (same parameters, same state, same compute per review) but costs GPU time for every release, so the bar is **0.05%**.

- **Instant passes on a set (REF):** change at most -0.05% with the CI upper bound below 0.
- **Kept at the shipped format:** the same on the 732 set at F6 (Small) or T24 (Tiny).
- **Curve (two-head models):** "curve not worse" if the CI upper bound is at most +0.05% on both REF sets; otherwise "curve worse". For Instant-Only models the curve head is not trained; its change is reported only.
- **Verdict per arm:** GO if the instant change passes on both REF sets, is kept at the shipped format, and (two-head) the curve is not worse; PARTIAL if it passes on one REF set, or on both but is not kept at the shipped format ("PARTIAL (not kept)"), or passes everything but the curve is worse ("PARTIAL (curve worse)"); NO GO otherwise.
- **Pending** (exit 2): fewer than 720 rule users on the 732 set or 743 on the decisive users, a non-finite row, or a missing scoring.
- The report also prints, under the same rule but marked "post hoc (Part 1, not pre-registered)", Small two-head with session inputs (SM185) + SM195's `th-ctl`, and the completed six-layer Tiny Instant-Only with session inputs (SM183) + SM189's `b-ctl` with its decisive users.
- **Report only:** training minutes, reviews/s and peak memory per model; GPU minutes per ticket.

## GPU smoke (first ticket, `sm197_gpu_check.py` -> `gpu/check-gpu-sm197.json`)

- **S1 training memory and path** on the longest gate user (6810), phase A + B, cap 0.8: Small Instant-Only control at 40,960 reviews, Tiny two-head control at 81,920 (else 40,960); each must run with a finite loss and a peak at most 10,400 MiB (SM195's limit). The Tiny cap chosen is written to `gpu/max-reviews-tth`.
- **S2 the scorer reproduces the committed starting rows**, 3 users of the 732 set (2388, 4676, 1712), both heads: Small Instant-Only (SM185) at REF equals SM185's rows, Tiny two-head (SM183) at REF equals SM183's rows (within 1.5e-6, one rounding unit), and Tiny two-head (SM183) at T24 equals SM186's rows (within 1.5e-6). Any failure stops the launcher before training.

## Budget and ETA

| step | GPU (estimate) |
|---|---|
| smoke | 10-15 min |
| train `sm197-sio-ctl` (150.5 M reviews at about 37k reviews/s) | 65-80 min |
| scoring `sio-ctl` 732 REF / decisive REF / 732 F6, and the start at 732 F6 | about 70 min |
| train `sm197-tth-ctl` (222.5 M reviews at about 80k reviews/s) | 45-60 min |
| scoring `tth-ctl` 732 REF / decisive REF / 732 T24 | about 45 min |
| start: Tiny Instant-Only (SM183) on the decisive users, REF | about 18 min |
| **total** | **about 4.2-4.8 h**; budget `BUDGET_TOTAL` 480 GPU minutes (the 8 h hard stop): no ticket starts if its expected minutes would cross it |

Launch about 06:45 Thu 12-03; `SM197 DONE` about 11:00-11:45. Trainings have no snapshots: a stop or failure restarts that training from scratch. Before every ticket the launcher checks the quiet windows (`sm135_block.py`) and the STOP file `gpu/STOP`.

## Doubts

- Small two-head (SM185) is the finding itself, so its "verdict" is post hoc; the pre-registered test is the two new arms.
- The recipe differs between sizes (40,960 reviews per user on Small, 81,920 on Tiny), as in the findings; the arms copy their own size's finding.
- Hard labels and no teacher: the curve head of a two-head model is trained without the big model's targets; on Small it stayed neutral (-0.018%), on Tiny two-head it is untested.
- One seed. The 0.15% effects in Part 1 are about four times the CI half-width, so seed noise is unlikely to decide, but an independent seed is not run.
