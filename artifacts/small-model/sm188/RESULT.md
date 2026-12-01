# Big Instant-Only cool-down with session inputs (SM188): result

Verdict: **GO** (report exit 0, decided). Finished Tuesday 2026-12-01 13:43 (`SM188 DONE`).

## The question

Adding the six causal session inputs to the last training step gave an instant gain to every family member tried before: Tiny two-head (SM183) -0.50% and Tiny Instant-Only (SM183) -0.59%, Small two-head (SM185) -0.55% and Small Instant-Only (SM185) -0.619% / -0.595% (its two sets), and Big two-head (SM187) -0.61% on the 732 set. The question here is whether repeating the training of Big Instant-Only, the show-time instant-only big model (SM99), with the session inputs gives a comparable instant gain. The arm repeats exactly the two instant-only epochs of the show-time instant-only big model (SM99) from the show-time big model (SM91s2), with the six session inputs switched on and nothing else changed.

## Control

The control is the show-time instant-only big model (SM99) itself, rescored in the scorer tree with the same flags as the arm. The reproduction check (G0, `check-ctl-sm188.json`) passed: SM99's own epoch-1 folder, trained in the new training tree with the session flag unset, matched SM99's epoch 1 bit for bit at its 100-user snapshot (all 504 master tensors, all 1,467 optimizer tensors, the counters and the 551 per-update log entries). So the only difference between arm and control is the session inputs. The log line `G0 control reproduction: pass` appears at each of the three launcher starts.

## Rules (pre-registered in design.md)

The statistic is the LogLoss change in %, weighted by reviews, paired user bootstrap with 2,000 draws and a 95% interval, on the rule users (a finite row for both models, equal benchmark sizes). A set passes when the instant change is at most -0.05% and its interval's upper bound is below 0. The curve head of an instant-only model is not trained, so the curve change is reported only. The verdict is GO if both sets pass (the 732 set and the Big decisive users), PARTIAL if one does, NO GO if neither. A set is pending when it has too few rule users (fewer than 715 on the 732 set, fewer than 740 of 765 on the decisive users), a non-finite row, or a failed integrity check.

## Result

| set | rule users | control LogLoss (curve / instant) | curve change (reported only) | instant change | passes |
|---|---|---|---|---|---|
| 732 set | 716 | 0.30361 / 0.27341 | +0.175% [+0.104, +0.256] | **-0.785% [-0.951, -0.639]** | yes |
| Big decisive users | 765 | 0.31359 / 0.28075 | +0.159% [+0.074, +0.239] | **-0.606% [-0.689, -0.525]** | yes |

Arm LogLoss (curve / instant): 0.30414 / 0.27127 on the 732 set and 0.31409 / 0.27905 on the decisive users. Integrity is OK on both sets: on the 732 set the control's benchmark sizes equal the best-rescore run's (SM139) rows of the show-time instant-only big model (SM99) for all 718 common users, with a largest LogLoss difference of 1e-6 on the same label.

Next to the others: the Big Instant-Only instant gain is -0.785% on the 732 set, larger than Big two-head with session inputs (SM187, -0.61% on the 732 set), Small Instant-Only (SM185, -0.619% / -0.595%) and Tiny Instant-Only (SM183, -0.59%). On the decisive users it is -0.606%, about the same as those. The untrained curve head gets slightly worse, by +0.16% to +0.18%, which is reported only.

## The 7 long users on the 732 set

The 732 set targets 723 users. The control scored 718 and the session arm 716, so the rule set is the 716 users that have a finite row in both models. The missing users are very long ones (about 424,000 to 531,000 reviews each) that ran out of GPU memory during scoring: the control missed 5 (users 296, 2073, 2267, 3735, 4852) and the arm missed 7 (those 5 plus 481 and 510). The launcher's last two tickets rescored these users once without the per-review dump at a memory cap of 0.92, and every one of them ran out of memory again (CUDA out-of-memory errors of about 410 to 626 MiB per allocation with the GPU full; rows in `gpu/sm188-rows-732-long.jsonl`). So `added 0 of 7 users []` means that none of the 7 were added: they are excluded from the rule set because they could not be scored, not because of any selection. The arm's check user (2594) was rescored and matched its earlier row exactly; the control's check user (481) could not be rescored, which does not affect the rule. The 715-user minimum for the 732 set is met with one user to spare (716). The decisive users were all scored (765 of 765).

## Answer-count buckets (reported only)

Change per bucket of prior answers on the card, arm vs control, with the number of reviews:

| bucket (prior answers) | 732 set reviews | 732 curve | 732 instant | decisive reviews | decisive curve | decisive instant |
|---|---|---|---|---|---|---|
| 1 | 9,694,214 | +0.054% | -0.685% | 10,849,877 | +0.062% | -0.571% |
| 3 | 6,782,379 | +0.189% | -0.692% | 7,722,325 | +0.144% | -0.590% |
| 5 | 7,380,005 | +0.164% | -0.725% | 8,416,065 | +0.126% | -0.576% |
| 9 | 4,837,359 | +0.248% | -0.770% | 5,363,686 | +0.217% | -0.567% |
| 16 | 3,313,114 | +0.242% | -0.818% | 3,513,921 | +0.278% | -0.563% |
| 32 | 1,669,263 | +0.228% | -0.992% | 1,793,117 | +0.198% | -0.648% |
| 128 | 35,104 | +0.245% | -0.470% | 85,284 | +0.082% | -0.464% |
| 300 | 2,523 | +0.709% | -0.425% | 4,221 | -0.485% | -0.889% |
| 1000 | 5,997 | +14.672% | -16.013% | 0 | none | none |

The instant gain is present in every bucket on both sets and grows with the number of prior answers up to 32 on the 732 set. The 1000 bucket holds only 5,997 reviews (a few users), so its large changes are noise-level and not meaningful.

## AUC (secondary, report only, not part of the rule)

Arm minus control, paired user bootstrap (overall AUC and within-user AUC).

| set | head | overall AUC control -> arm | change | within-user AUC control -> arm | change |
|---|---|---|---|---|---|
| 732 | curve | 0.8464 -> 0.8459 | -0.0004 [-0.0008, -0.0001] | 0.7959 -> 0.7955 | -0.0004 [-0.0006, -0.0002] |
| 732 | instant | 0.8777 -> 0.8802 | +0.0025 [+0.0020, +0.0030] (+0.279%) | 0.8454 -> 0.8482 | +0.0027 [+0.0021, +0.0033] (+0.323%) |
| decisive | curve | 0.8477 -> 0.8473 | -0.0004 [-0.0008, -0.0001] | 0.7937 -> 0.7935 | -0.0002 [-0.0006, +0.0002] |
| decisive | instant | 0.8804 -> 0.8822 | +0.0018 [+0.0015, +0.0021] (+0.207%) | 0.8469 -> 0.8497 | +0.0028 [+0.0024, +0.0032] (+0.330%) |

The AUC agrees with the LogLoss: the instant ranking improves on both sets (overall and within the user), and the untrained curve ranking is slightly worse.

## Training speed and memory

| folder | reviews | reviews/s | minutes | peak allocated / reserved MiB | resumed |
|---|---|---|---|---|---|
| session arm epoch 1 (sm188-big-ses-e1) | 249,341,378 (last run only) | 14,812 | 280.6 | 11,067 / 13,020 | yes (twice) |
| session arm epoch 2 (sm188-big-ses-e2) | 370,292,439 | 15,135 | 407.8 | 11,069 / 13,020 | no |
| show-time instant-only big model (SM99) epoch 1 | 370,292,439 | 11,334 | 544.5 | 11,060 / 13,020 | no |
| show-time instant-only big model (SM99) epoch 2 | 227,371,580 | 11,737 | 322.9 | 10,961 / 13,020 | yes |

The arm trained about 30% faster in reviews/s than SM99 did (14.8k to 15.1k against 11.3k to 11.7k), which is mostly the newer training tree and not the session inputs; peak memory is the same (11.07 GiB allocated, 13.02 GiB reserved). Epoch 2 took 407.8 minutes in one go. Epoch 1 was interrupted twice (a CUDA crash at about user 203 of 5,001 on 11-30 at 22:05, and a planned stop for a reboot at 00:38 on 12-01) and resumed from snapshots each time; its full-epoch time is the sum of its three runs in `gpu/gpu-minutes.jsonl` (21.7 + 130.2 + 281.3 = 433 minutes, about 14,200 reviews/s overall). A resumed run is not bit-exact with an uninterrupted one, because the user in flight at a stop is retrained from its start (`resume.json` `exact: false`); SM99's epoch 2 made the same compromise.

GPU minutes (`gpu/gpu-minutes.jsonl`): 852.8 minutes of training (including the 0.2-minute smoke and the 11.1-minute G0 check) and 62.6 minutes of scoring, 915.4 minutes (15.3 hours) in all.

## Notes

- The launcher's pair check was fixed once after the reboot (commit `39be7f7d`, see HANDOFF.md). Nothing in the run tree changed.
- Not done here: the factory page and the decision log (the main session does them), and no release or deployment decision.
