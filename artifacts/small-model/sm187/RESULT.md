# Big cool-down with session inputs (SM187): result

**Verdict: GO.** Both evaluation sets pass both rules.

## The question

Does the show-time big model (SM91s2), cooled down from the leak-free big model (SM72) with the six session inputs added at input 24, predict better when it is given those session inputs at scoring time, without losing accuracy on the curve head?

## The control

The control check (G0) passed: the release step reproduced bit for bit. The run `sm187-big-ctlcheck` trained SM91s2's epoch to its 100-user snapshot with the flag unset, and it matched SM91s2's own epoch exactly (504 master tensors, 1,467 optimizer tensors and all 438 updates; `check-ctl-sm187.json`). So the show-time big model (SM91s2) is the control, and no separate control arm was trained. The session arm is `sm187-big-ses`.

## The rules

A set passes when the instant LogLoss change against the control is at most -0.05% with the upper end of the 95% confidence interval below 0, and the curve LogLoss change is at most +0.05%. The verdict is GO if both sets pass.

## Results per set

| set | users | control LogLoss (curve / instant) | curve change vs control | instant change vs control | passes |
|---|---|---|---|---|---|
| 732 set | 716 | see `sm187-result.json` | -0.018% [-0.066, +0.029] | -0.610% [-0.739, -0.496] | yes |
| 765 held-out users the Big model never trained on (`users-decisive-big.json`) | 765 | see `sm187-result.json` | -0.032% [-0.075, +0.003] | -0.449% [-0.517, -0.383] | yes |

The control for both sets is the show-time big model (SM91s2). The 732 set holds 723 fit users, of which 716 are rule users (see the long users below). The held-out users are the 765 users of the 2,225 pool outside the 732 pool; the decisive users of the six-layer Tiny and Small experiments (ids 5000 and above) are all training users of the Big models and could not be used.

## AUC (report only, not part of the rule)

| set | head | overall AUC control to arm | within-user AUC control to arm | within-user change |
|---|---|---|---|---|
| 732 set | curve | 0.8501 to 0.8503 | 0.7991 to 0.7992 | +0.0001 [-0.0001, +0.0004] (+0.017%) |
| 732 set | instant | 0.8774 to 0.8794 | 0.8447 to 0.8472 | +0.0024 [+0.0020, +0.0028] (+0.285%) |
| held-out users | curve | 0.8511 to 0.8513 | 0.7957 to 0.7960 | +0.0002 [-0.0001, +0.0006] (+0.030%) |
| held-out users | instant | 0.8800 to 0.8814 | 0.8464 to 0.8487 | +0.0022 [+0.0019, +0.0025] (+0.262%) |

## The held-out users incident and the fix

The first run (`SM187 DONE` at 18:42) scored 0 held-out users for both models, because the scorer read labels only from the 8k run's validation-user label database, and the held-out users are not in it. The fix: `sm187_labels.py` built the labels for the 765 users with the same builder, and it was checked on 8 validation users bit for bit against the existing database. The scorer tree `sm187-run` (05c20ad5) reads that extra database only for users missing from the first one. The second run (21:31) then scored all 765 users for both models.

## The 7 longest 732-set users

Users 296, 481, 510, 2073, 2267, 3735 and 4852 (424k to 531k reviews each) ran out of GPU memory with the per-review dump and the prior buckets switched on. They were rerun without those two flags, with the cap raised to 0.92, together with one check user (2594).

The rerun still added 0 of the 7 users. The scorer rows in `gpu/sm187-rows-732-long.jsonl` show why: every one of the seven users ran out of memory again, in both the show-time big model (SM91s2) and the session arm (`sm187-big-ses`), with the same message ("CUDA out of memory", a single allocation of 404 to 626 MiB failing at about 13.6 GiB already allocated, with 14.62 GiB allowed). Removing the dump and the prior buckets did not lower the peak enough, so the long users do not fit on this 16 GB card with the Big model at all. Only the check user 2594 was scored, and its row was identical to the first run's row on every compared field, which confirms the rerun path itself is sound. The rule therefore uses 716 users on the 732 set (723 minus 7), the same 716 for both models.

## Training speed and GPU time

| folder | reviews | reviews/s | minutes | peak allocated / reserved (MiB) |
|---|---|---|---|---|
| `sm187-big-ses` | 370,292,439 | 14,855 | 415.5 | 11,069 / 13,020 |
| show-time big model (SM91s2) release epoch | 370,292,439 | 11,387 | 542.0 | 11,063 / 13,020 |

The session arm trained about 30% faster in reviews per second (415.5 against 542.0 minutes). The logged GPU time for SM187 is 507 minutes in total (`gpu/gpu-minutes.jsonl`): 415.7 for the epoch, 8.0 for the control check, the rest for scoring (the two scoring rounds on the 732 set and the held-out users) and the long-user rerun.
