# One extra continued-training pass on the next-family candidates (SM197): result

Thu 2026-12-03. `SM197 DONE` at 10:09, report exit 0. Tables are from `sm197-result.json` (script `sm197_report.py`); Part 1 is in `RESULT-part1.md`.

## Verdicts

- Small Instant-Only with session inputs (SM185) plus one extra pass: **GO** (pre-registered).
- Six-layer Tiny two-head with session inputs (SM183) plus one extra pass: **GO**, curve not worse (pre-registered).
- Small two-head with session inputs (SM185) plus one extra pass: **GO**, curve not worse (post hoc, from Part 1).
- Six-layer Tiny Instant-Only with session inputs (SM183) plus one extra pass: **GO** (post hoc, now with its decisive users).

## 1. The question

In the write-back test on Small (SM195), the matched control was Small two-head with session inputs (SM185) continued by one pass of SM189's continued-training recipe without writers. That control beat its own starting checkpoint by 0.167% on the instant head. The question of SM197 is whether one extra pass of the same recipe gives a real, free-in-the-app gain for every next-family Small and Tiny candidate with session inputs, not only for that one model.

## 2. Part 1 and the like-for-like evidence

Part 1 used only committed rows (CPU, no new scoring). Each continued model was compared with its own starting checkpoint on the same users: Small two-head with session inputs (SM185) gained 0.167% on the 732 set, 0.155% on the decisive users and 0.165% at the shipped format F6, with the curve not worse; six-layer Tiny Instant-Only with session inputs (SM183) gained 0.151% on the 732 set, at REF and at T24; the release six-layer Tiny Instant-Only (SM130) gained 0.001%. All seven comparisons are like-for-like: identical users on both sides (723 on the 732 set, 761 decisive), identical benchmark sizes, no non-finite row, and the scorer reproduced the committed starting rows exactly (difference 0.0) in the smokes of SM186, SM189, SM195 and again in the SM197 GPU smoke. The gate for Part 2 (at least 0.05% instant with the CI below 0 on both sets for at least one model) was met, so Part 2 was launched. Details: `RESULT-part1.md`.

## 3. The control finding

The same pass does nothing for the release six-layer Tiny Instant-Only (SM130), which has no session inputs: -0.001% [-0.007, +0.005] at REF and +0.001% at T24. Six-layer Tiny with session inputs (SM183) and Small with session inputs (SM185) started their cool-down from the release recovery epoch with the session-input weights at zero, so the session inputs were trained by a single cool-down only. The most likely reason for the gain is therefore that the session-input models were under-trained after that one cool-down, not that this is a better recipe. The 5,000 gate users are a subset of the 8,000 users every cool-down already trained on, so the pass brings no new data, and the release model gaining nothing from the same users also shows that re-training on them is not what helps. The 732 set and the decisive users are held out from every cool-down.

## 4. The rule, the verdicts and all tables

The rule was written in `design.md` before any Part 2 score. The extra pass is free in the app but costs GPU time at each release, so the bar is 0.05%. Per head, the change is 100 times (review-weighted LogLoss of the continued model divided by that of its starting model, minus 1), with a paired user bootstrap of 2,000 draws and a 95% CI; negative is better. The instant head passes on a set when the change is at most -0.05% and the CI upper bound is below 0. It must pass on the 732 set at REF and on the decisive users at REF, and be kept at the shipped format (F6 for Small, T24 for Tiny) on the 732 set. For two-head models the curve is "not worse" when the CI upper bound is at most +0.05% on both REF sets. For Instant-Only models the curve head is not trained and is only reported. GO means every condition holds. All four arms are GO. The first two arms were pre-registered; the last two are post hoc and use rows from Part 1 plus the one start-side scoring done here.

Tables (start LogLoss is the starting model, continued LogLoss is the model after the extra pass; 723 users on the 732 set, 761 on the decisive users):

**Small Instant-Only with session inputs (SM185) + one extra pass: GO** [pre-registered]

| set / format | users | head | start LogLoss | continued LogLoss | change | 95% CI |
|---|---|---|---|---|---|---|
| 732 REF | 723 | instant | 0.276232 | 0.275719 | -0.186% | [-0.224, -0.155] |
| 732 REF | 723 | curve | 0.485850 | 0.485842 | -0.002% | [-0.003, -0.001] |
| decisive REF | 761 | instant | 0.277407 | 0.276940 | -0.168% | [-0.206, -0.139] |
| decisive REF | 761 | curve | 0.476454 | 0.476445 | -0.002% | [-0.003, -0.001] |
| 732 F6 | 723 | instant | 0.276410 | 0.275898 | -0.185% | [-0.223, -0.154] |
| 732 F6 | 723 | curve | 0.485849 | 0.485841 | -0.002% | [-0.003, -0.001] |

**six-layer Tiny two-head with session inputs (SM183) + one extra pass: GO** (curve not worse) [pre-registered]

| set / format | users | head | start LogLoss | continued LogLoss | change | 95% CI |
|---|---|---|---|---|---|---|
| 732 REF | 723 | instant | 0.278674 | 0.278298 | -0.135% | [-0.171, -0.102] |
| 732 REF | 723 | curve | 0.303303 | 0.303272 | -0.010% | [-0.040, +0.019] |
| decisive REF | 761 | instant | 0.279820 | 0.279481 | -0.121% | [-0.163, -0.089] |
| decisive REF | 761 | curve | 0.303466 | 0.303463 | -0.001% | [-0.019, +0.014] |
| 732 T24 | 723 | instant | 0.278888 | 0.278519 | -0.133% | [-0.169, -0.100] |
| 732 T24 | 723 | curve | 0.303426 | 0.303406 | -0.007% | [-0.036, +0.022] |

**Small two-head with session inputs (SM185) + one extra pass: GO** (curve not worse) [post hoc (Part 1, not pre-registered)]

| set / format | users | head | start LogLoss | continued LogLoss | change | 95% CI |
|---|---|---|---|---|---|---|
| 732 REF | 723 | instant | 0.277095 | 0.276632 | -0.167% | [-0.206, -0.133] |
| 732 REF | 723 | curve | 0.301879 | 0.301824 | -0.018% | [-0.060, +0.030] |
| decisive REF | 761 | instant | 0.278236 | 0.277803 | -0.155% | [-0.197, -0.123] |
| decisive REF | 761 | curve | 0.302078 | 0.302056 | -0.008% | [-0.025, +0.010] |
| 732 F6 | 723 | instant | 0.277248 | 0.276792 | -0.165% | [-0.204, -0.130] |
| 732 F6 | 723 | curve | 0.301986 | 0.301926 | -0.020% | [-0.061, +0.026] |

**six-layer Tiny Instant-Only with session inputs (SM183) + one extra pass: GO** [post hoc (Part 1, not pre-registered)]

| set / format | users | head | start LogLoss | continued LogLoss | change | 95% CI |
|---|---|---|---|---|---|---|
| 732 REF | 723 | instant | 0.277866 | 0.277447 | -0.151% | [-0.188, -0.118] |
| 732 REF | 723 | curve | 0.491288 | 0.491287 | -0.000% | [-0.000, -0.000] |
| decisive REF | 761 | instant | 0.278998 | 0.278604 | -0.141% | [-0.186, -0.106] |
| decisive REF | 761 | curve | 0.481738 | 0.481738 | -0.000% | [-0.000, -0.000] |
| 732 T24 | 723 | instant | 0.278108 | 0.277687 | -0.151% | [-0.188, -0.119] |
| 732 T24 | 723 | curve | 0.491287 | 0.491287 | -0.000% | [-0.000, -0.000] |

## 5. The curve head

The curve head is unchanged everywhere. On the two-head models the largest change is -0.020% [-0.061, +0.026] (Small two-head with session inputs (SM185) at F6), and all CI upper bounds are at most +0.030%, well under the 0.05% limit. On the two Instant-Only models the curve head is not trained and moves by at most 0.002%.

## 6. Cost

Training only; nothing changes in the app (same parameters, same state, same compute per review). Training speed and size: Small Instant-Only with session inputs (SM185) 38,846 reviews/s for 65 minutes (150.5 M reviews, 7,938 MiB peak); six-layer Tiny two-head with session inputs (SM183) 81,589 reviews/s for 45 minutes (222.5 M reviews, 8,066 MiB peak). GPU minutes for the whole experiment: 226 (smoke 1.4, training 110, the rest scoring). The scorer left 761 of the 765 decisive users scored in both passes (the same 761 as in earlier experiments).

## 7. What it means for the next family

The gain holds on every session-input Small and Tiny model tested, in both head layouts, on both held-out sets and at the shipped format, at about 0.13% to 0.19% instant. Each next-family Small and Tiny candidate should therefore be its extra-pass version. Because the likely cause is an under-trained cool-down, the next family could also try a longer cool-down for the session inputs instead of a separate pass; that was not tested here.

## 8. Big

Big with session inputs (SM187 two-head, SM188 Instant-Only) was not run. Each would train at about 15,000 reviews/s (about 2.8 to 3 hours for a 150 M review pass) plus 1.5 to 2 hours of scoring: about 4.5 to 5 GPU hours per Big model, 9 to 10 hours for both.

## Checkpoints of the extra-pass models (not committed; `work/` is untracked)

- Small Instant-Only with session inputs (SM185) plus pass: `C:/Users/jonat/workspace/wt/sm197/work/sm197-train/sm197-sio-ctl/master.pth`
- Six-layer Tiny two-head with session inputs (SM183) plus pass: `C:/Users/jonat/workspace/wt/sm197/work/sm197-train/sm197-tth-ctl/master.pth`
- Small two-head with session inputs (SM185) plus pass: `C:/Users/jonat/workspace/wt/sm195/work/sm195-train/sm195-th-ctl/master.pth` (SM195's `th-ctl`).
- Six-layer Tiny Instant-Only with session inputs (SM183) plus pass: `C:/Users/jonat/workspace/wt/sm189/work/sm189-train/sm189-b-ctl/master.pth` (SM189's `b-ctl`).
