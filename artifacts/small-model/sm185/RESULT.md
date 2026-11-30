# Small cool-down with session inputs (SM185): result

The two-head arm finished Sun 2026-11-29 06:21; the Instant-Only arm finished Mon 2026-11-30 10:21. Verdicts: Small two-head (SM118) **GO**, Small Instant-Only (SM113) **GO**.

## Question

The Tiny cool-down with session inputs (SM183) went GO. This run asks whether the same holds for Small: repeat the exact release cool-down of Small two-head (SM118) (two passes, one decay over twice the 8,000 users' reviews, from the show-time retrain of the release (SM92)'s epoch 26, teacher targets of the show-time big model (SM91s2)) with the six session inputs added at input index 24 (zero-initialised weights), and compare with the release model itself.

## Control

The release model Small two-head (SM118) is the control. The reproduction check G0 passed: the run tree, with the flag unset, retrained the release pass 1 to its 400-user snapshot and matched it bit for bit (every master tensor, every optimizer tensor, and all 1,189 updates; `check-ctl-sm185.json`). So the only difference between the arm and the release model is the session inputs. One known difference is not covered: the release pass 2 was stopped once and resumed (one user in flight retrained from its start), while the arm's pass 2 ran unbroken.

## Rules (pre-registered in `design.md`)

A set passes if the instant LogLoss change is at most -0.05% with the confidence interval upper bound below 0, and the curve change is at most +0.05%. The verdict is GO if both sets pass (732 set and decisive users), PARTIAL if one, NO GO if neither. The statistic is the review-weighted LogLoss change per user, paired user bootstrap, 2,000 draws, 95% interval.

## Result

| set | users | head | control LogLoss | arm LogLoss | change vs control |
|---|---|---|---|---|---|
| 732 set | 723 | instant | 0.27862 | 0.27709 | -0.549% [-0.650, -0.453] |
| 732 set | 723 | curve | 0.30198 | 0.30188 | -0.034% [-0.060, -0.014] |
| decisive users | 761 | instant | 0.27973 | 0.27824 | -0.535% [-0.678, -0.430] |
| decisive users | 761 | curve | 0.30219 | 0.30208 | -0.037% [-0.051, -0.025] |

Both sets pass, with no non-finite rows and the control's benchmark sizes matching the reference rows (integrity OK). Small two-head (SM118) therefore goes GO. For comparison, the short fine-tune in SM181 gave -0.065% instant on the same model, and Tiny two-head in SM183 gave -0.499% / -0.474% instant; Small's gain is a little larger than Tiny's.

Answer-count buckets (report only), instant change on the 732 set: about -0.50% for cards with 1 to 4 prior answers, rising to -0.57% / -0.61% at 16 and 32 prior answers, -0.24% at 128; the 300 and 1000 buckets are small (2,723 and 5,997 reviews) and noisy. The curve gain is concentrated in the youngest cards (-0.07% at 1 prior answer) and is near zero beyond 5.

AUC (report only, not part of the rule): within-user instant AUC 0.8437 -> 0.8459 on the 732 set (+0.0023, +0.27%) and 0.8413 -> 0.8438 on the decisive users (+0.0025, +0.30%); overall instant AUC 0.8736 -> 0.8755 (732 set). Curve AUC is unchanged (within-user +0.003% and +0.030%, intervals touching zero).

## Training cost

| pass | reviews/s | minutes | peak allocated / reserved MiB |
|---|---|---|---|
| arm pass 1 | 28,777 | 337.0 | 7,442 / 12,894 |
| release pass 1 | 28,915 | 335.4 | 7,428 / 12,840 |
| arm pass 2 | 28,684 | 338.1 | 7,454 / 12,954 |
| release pass 2 (resumed, 116 min tail) | 28,690 | 116.2 | 7,267 / 10,844 |

Speed and memory are unchanged by the six extra inputs. Total GPU time was 756 minutes (G0 19.6, pass 1 337.6, pass 2 338.6, scoring about 60).

## Caveats

All scoring used the REF int8 states (`w8+s8hx8`). The shipped compressed state formats (T24 and 6-bit factors) have not been checked with the new model. The Instant-Only chain was not run in this launch because the 16 hour budget (960 minutes) did not leave room for it.

## Small Instant-Only (SM113): control and result

Control choice. The reproduction check G0 for the Instant-Only chain FAILED (`check-ctl-io-sm185.json`): the run tree, with the flag unset, did not reproduce the release pass 1 of Small Instant-Only (SM113) at its 400-user snapshot bit for bit (the update counts and the master and optimizer tensors differ). The release models therefore cannot serve as the control. With the user's OK on 11-29 ("run with a control"), the chain was relaunched with a matched control arm: `sm185-io-ctl` was trained in the same run tree (`sm179-run`, `cd220759`), from the same start (the Small Instant-Only model (SM98)'s epoch 35), with the same data order, seed, schedule and teacher targets of the show-time instant-only big model (SM99), differing only in the session-input flag (unset for the control, set for the session arm `sm185-io-ses`). Each arm ran two passes. The only difference between the arm and its control is the session inputs.

Rules. The pre-registered rule (`design.md`, "Rules") is the same as for the two-head arm, except that the curve condition applies only to two-head models: for an Instant-Only model the curve head is trained with curve loss weight 0, so its curve number is not used and is reported only. The rule therefore counted only the instant change (at most -0.05% with the confidence interval upper bound below 0). The curve guard would in any case be harmless here, since the curve change is only +0.018%, well under +0.05%.

| set | users | head | control LogLoss | arm LogLoss | change vs control |
|---|---|---|---|---|---|
| 732 set | 723 | instant | 0.27795 | 0.27623 | -0.619% [-0.743, -0.505] |
| 732 set | 723 | curve (not trained, report only) | 0.48576 | 0.48585 | +0.018% [+0.015, +0.021] |
| decisive users | 761 | instant | 0.27907 | 0.27741 | -0.595% [-0.758, -0.476] |
| decisive users | 761 | curve (not trained, report only) | 0.47637 | 0.47645 | +0.018% [+0.015, +0.020] |

Both sets pass with no non-finite rows and integrity OK, so Small Instant-Only (SM113) goes GO. The instant gain is a little larger than the two-head model's (-0.549% / -0.535%) and than Tiny Instant-Only's in SM183 (-0.589%, 732 set only).

Answer-count buckets (report only), instant change on the 732 set: -0.54% at 1 prior answer, -0.57% at 3, -0.58% at 5, -0.62% at 9, -0.65% at 16, -0.70% at 32, -0.28% at 128; the 300 and 1000 buckets are tiny (2,723 and 5,997 reviews) and noisy.

AUC (report only, not part of the rule): within-user instant AUC 0.8447 -> 0.8472 on the 732 set (+0.0024, +0.286%) and 0.8425 -> 0.8452 on the decisive users (+0.0028, +0.328%); overall instant AUC 0.8743 -> 0.8764 (732 set) and 0.8694 -> 0.8715 (decisive). The curve AUC changes by -0.0001 (not trained, so meaningless).

Training cost, per pass (reviews/s, minutes, peak allocated / reserved MiB):

| pass | reviews/s | minutes | peak MiB |
|---|---|---|---|
| session arm pass 1 | 28,719 | 337.7 | 7,442 / 12,894 |
| control arm pass 1 | 28,825 | 336.5 | 7,428 / 12,840 |
| release pass 1 (resumed, older tree) | 20,300 | 260.7 | 7,424 / 12,964 |
| session arm pass 2 | 28,780 | 337.0 | 7,454 / 12,954 |
| control arm pass 2 | 28,859 | 336.1 | 7,438 / 12,902 |
| release pass 2 (older tree) | 20,211 | 479.9 | 7,438 / 12,902 |

The six extra inputs cost about 0.3% of speed and no memory. The release passes ran in the older tree of Small Instant-Only (SM113) at about 20.2k reviews/s, so only the session vs control rows are a like-for-like speed comparison.

GPU time. The Instant-Only chain used 1,430 GPU minutes (23.8 h): G0 19.6, four training passes about 337 each (1,349), scoring about 61. The whole SM185 launch used 2,187 GPU minutes (36.4 h), 757 of them for the two-head arm.

## Caveats (Instant-Only)

All scoring used the REF int8 states (`w8+s8hx8`); the shipped compressed formats (T24, 6-bit factors) are unchecked with the new models. The control is a retrained control, not the shipped release model, so the gain is against a model trained identically except for the session inputs.
