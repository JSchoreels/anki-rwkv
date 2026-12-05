# Wider card and note adapters, rank 16 (SM202): result

Verdict: **NO GO.** The change was suggested by Logic (Anki RWKV Discord), as the separable part "r16cn" of his EXP-020.

## Question

On the six-layer Tiny Instant-Only with session inputs + one extra pass (SM183, SM189), does widening the card and note adapters from rank 4 to rank 16 (+9,216 parameters), added function-preservingly and trained in SM189's extra-pass recipe, lower the instant-head LogLoss by at least 0.05% against the same recipe without the change? The design is in `design.md`. One seed (2025) was run for both arms. No second seed was queued, because the near-bar check found no set within 0.03% of the bar.

## Rule and verdict

The rule was fixed before any score of an arm. The bar is -0.05% on the instant head, with the upper end of the 95% paired user bootstrap interval below 0 (2,000 draws), and it must hold on all three sets: the 732-user set at the REF format, the 732-user set at the T24 format, and the decisive users at REF. The report exited with code 0 (decided), so the log line "0 decided, 2 pending" is only a fixed string. The user counts are full: 723 rule users on the 732 set (the minimum is 720) and 761 on the decisive set (the minimum is 743), with no non-finite user. All three sets miss the bar by a factor of about 15 to 20, so the verdict is NO GO.

## Instant LogLoss change against the control (negative is better)

| set and format | users | control LogLoss | rank-16 LogLoss | change | 95% CI | passes -0.05% |
|---|---|---|---|---|---|---|
| 732 set, REF | 723 | 0.277456 | 0.277447 | -0.0030% | [-0.0048, -0.0015] | no |
| 732 set, T24 | 723 | 0.277697 | 0.277688 | -0.0035% | [-0.0053, -0.0017] | no |
| decisive users, REF | 761 | 0.278609 | 0.278602 | -0.0028% | [-0.0042, -0.0015] | no |

The gain is real in sign (the interval excludes 0, and 398, 408 and 425 users improve) but about 0.003%, far below the bar.

Report only: on cards with 128+ earlier answers the change is -0.0077% [-0.0347, +0.0142] (732 set, REF), -0.0038% (732 set, T24) and +0.0040% (decisive users), all with intervals that include 0. The format cost of T24 against REF is +0.0871% [+0.0796, +0.0955] for the control and +0.0866% [+0.0792, +0.0948] for the rank-16 arm, so rank 16 does not change it.

## Control against SM189's committed rows

The retrained control of the six-layer Tiny Instant-Only with session inputs + one extra pass (SM183, SM189) differs from SM189's committed `b-ctl` rows by +0.0031% [+0.0020, +0.0041] on the 732 set at REF, +0.0036% at T24 and +0.0019% on the decisive users. Its master sha256 (`f0e9d58e...`) is not the `e0816e5a...` of `sm189-b-ctl`, so GPU training of this recipe is not bit-reproducible, and the run-to-run noise (about 0.003%) is the same size as the whole rank-16 effect. The effect is therefore not distinguishable from recipe noise in size, though the paired comparison inside this run used identical seeds and orders.

## Norms of the new ranks

The new ranks reached 2.6% to 30.8% of the matching old rank's norm per adapter (card gate output 2.6%, note gate input 30.8%), and 7.9% over all twelve adapters together. Logic's warm-start EXP-018 had 3.7-7.2% and a gain of -0.0017%; this run's -0.003% is of the same order, so a warm start does not show the gain here either. His from-scratch EXP-020 (-0.061%) was not reproduced and is not contradicted: from scratch the rank would have to be present in a full cool-down, which is a separate design.

## Costs

| item | control | rank 16 | change |
|---|---|---|---|
| parameters | 185,825 | 195,041 | +9,216 (+4.96%) |
| int8 model file | 226,959 B | 236,463 B | +9,504 B |
| state per card and note | | | +0 B |
| weight multiply-adds per row | 164,880 | 174,096 | +9,216 (+5.59%) |
| training reviews/s | 83,588 | 80,127 | ratio 0.959 (budget >= 0.8) |
| peak training memory | 7,715 MiB | 7,757 MiB | +42 MiB |

Both arms trained 5,500 users, 2,750 steps and 222,527,100 reviews (training seconds 2,662 and 2,777). GPU minutes in total: 153 (smoke 1.6, control training 44.4, rank-16 training 46.4, scoring 60.4).

## What it means

A warm-start pass of the six-layer Tiny Instant-Only with session inputs + one extra pass (SM183, SM189) does not show the gain of wider card and note adapters: the effect is -0.003%, about one seventeenth of the bar, at a cost of +4.96% parameters and +5.59% multiply-adds. The from-scratch question (the rank inside a full cool-down from the recovery epoch) would need a separate design and several GPU hours. No fork change and no timing replay follow from this result.
