# Small cool-down with session inputs (SM185): result (two-head arm)

Finished Sun 2026-11-29 06:21. Verdict for Small two-head (SM118): **GO**. The Small Instant-Only (SM113) arm was not run in this launch (budget); it is the follow-up (see the end).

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

## Follow-up

The Small Instant-Only (SM113) arm (`sm185-io-ses`, from the Small Instant-Only model (SM98)'s epoch 35) is prepared and proven; it is launched by relaunching with a larger `BUDGET_TOTAL`. See `HANDOFF.md` for its state.
