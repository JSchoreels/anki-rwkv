# Seed-noise check for the free-change bar (SM191): result

Finished Wed 2026-12-02 11:14 (`SM191 DONE`, report exit 0 = decided). Branch `sm191`, run tree `37b5561b` (the write-back screen's run tree, SM189), unchanged. Tables: `sm191-result.json`, `sm191-result.md`.

## Question

Decision D-1202-01 lowers the go bar for free changes (no extra bytes per card, negligible compute) from 0.05% to 0.02% instant LogLoss, on the condition that training-seed noise is first shown to be well below 0.02%. The paired user bootstrap that gives our confidence intervals resamples users with the models held fixed, so it does not see how much a model moves when it is retrained with another seed. The question was: if the control of the write-back screen is retrained with the same recipe and only another seed, how far apart are the instant LogLosses?

## What the seed controls

The trainer has a single seed argument, and it drives every random choice of the recipe. It picks which users form the short first phase (500 of the 5,000 gate users) and the order of the second phase. It sets the random ID encodings (card, note, deck, preset) and the random day-offset baselines in the inputs. It also sets the dropout masks. The control arm has no new parameters, so the seed touches no initial weight. Proofs on the CPU (all OK) showed that seed 2025 reproduces the original training's 222,527,100 reviews and 5,500 users exactly, and that a new seed changes only the random encoding columns of the inputs.

## The rule (pre-registered in `design.md` before any score)

The seed noise N is the largest absolute instant LogLoss difference (point value) over the 9 comparisons: three pairs of models, each read on the 732 set at the reference format, on the decisive users at the reference format, and on the 732 set at the T24 format. If N is at most 0.010%, the 0.02% free-change bar stands. Otherwise the bar becomes the smallest multiple of 0.01% at or above 2 x N, capped at 0.05%.

## Verdict

**The 0.02% free-change bar stands.** The seed noise N is 0.0075%, which is below the 0.010% limit. The largest absolute confidence-interval bound over the 9 comparisons is 0.0120%. The mean absolute difference is 0.0037%. Twice N is 0.015%, so a free change that passes 0.02% beats the worst seed-to-seed swing we saw by a factor of 2.7.

Models: the control is the six-layer Tiny Instant-Only with session inputs (SM183), retrained by the write-back screen's control recipe (SM189), seed 2025. The two new models are the same retrained with seed 100000 (SM191, tag b-ctl-s1) and with seed 200000 (SM191, tag b-ctl-s2).

## The 9 comparisons

Difference = instant LogLoss change of the arm against the control, in %.

| pair | set / format | users | control LogLoss | arm LogLoss | difference | 95% CI |
|---|---|---|---|---|---|---|
| seed 100000 vs seed 2025 | 732 set, reference | 723 | 0.277447 | 0.277463 | +0.0056% | [+0.0019, +0.0091] |
| seed 100000 vs seed 2025 | decisive users, reference | 761 | 0.278604 | 0.278614 | +0.0035% | [+0.0005, +0.0066] |
| seed 100000 vs seed 2025 | 732 set, T24 | 723 | 0.277687 | 0.277708 | +0.0075% | [+0.0035, +0.0114] |
| seed 200000 vs seed 2025 | 732 set, reference | 723 | 0.277447 | 0.277457 | +0.0034% | [-0.0000, +0.0072] |
| seed 200000 vs seed 2025 | decisive users, reference | 761 | 0.278604 | 0.278611 | +0.0025% | [+0.0000, +0.0050] |
| seed 200000 vs seed 2025 | 732 set, T24 | 723 | 0.277687 | 0.277688 | +0.0002% | [-0.0033, +0.0042] |
| seed 200000 vs seed 100000 | 732 set, reference | 723 | 0.277463 | 0.277457 | -0.0022% | [-0.0064, +0.0022] |
| seed 200000 vs seed 100000 | decisive users, reference | 761 | 0.278614 | 0.278611 | -0.0010% | [-0.0043, +0.0024] |
| seed 200000 vs seed 100000 | 732 set, T24 | 723 | 0.277708 | 0.277688 | -0.0073% | [-0.0120, -0.0023] |

## Report-only readings (they do not change the rule)

- **Answers of cards with 128+ prior answers:** the largest absolute difference is 0.0385% (seed 200000 vs seed 100000, 732 set at T24 gives -0.038%; seed 200000 vs seed 100000 at the reference format gives -0.037%). This is larger than on all answers, as expected for fewer answers, and matches the long-card tolerance noted for the compact formats.
- **Gap bins and within-user AUC (reference readings):** per-bin differences stay within +-0.0125% in every pair (the largest are the two longest bins, 512-4095 days and 4096+ days, at +0.0114% and +0.0124% for seed 100000 vs seed 2025 on the 732 set). The within-user AUC differs by at most 0.0034% between any two models (about 0.8482 on the 732 set and 0.8485 on the decisive users for all three).
- **T24 format cost against the reference format on the 732 set:** seed 2025 +0.0865% (CI +0.0790 to +0.0948), seed 100000 +0.0885% (+0.0806 to +0.0970), seed 200000 +0.0834% (+0.0758 to +0.0917). The cost is stable across seeds within about 0.005%.

## GPU

- **Same-seed repeatability (smoke G2):** GPU training is NOT bitwise repeatable with the same seed. Two seed-2025 trainings on 2 short users differ by a maximum weight difference of 2.79e-4, against 8.75e-4 for seed 100000 vs seed 2025 at the same horizon, so GPU non-determinism is roughly a third of the new-seed difference at that horizon. It is part of the noise measured here, which is what we want, because a future arm and its control are two GPU trainings too. Smoke G3 also showed that the scorer reproduces the original control's rows exactly (maximum difference 0.0 on 3 users), and G1 (seed 100000 on the longest gate user) peaked at 6,224 MiB.
- **Training speed:** seed 2025 (original, SM189) 83,407 reviews/s in 2,668 s (44.5 min); seed 100000 81,250 reviews/s in 2,737 s (45.6 min), 222,380,854 reviews; seed 200000 80,998 reviews/s in 2,747 s (45.8 min), 222,497,576 reviews. Peak allocated memory 7,715 / 7,723 / 7,753 MiB. All three: 5,500 users, 2,750 steps. The new trainings were about 2.6-2.9% slower than the original (a different review count and another time of day).
- **GPU minutes:** 171 (2.85 GPU hours): smoke 1.3, two trainings 45.7 and 45.9, scoring 39.2 minutes per model (732 set reference 10.4-10.6, decisive users 15.2-15.4, 732 set T24 13.2-13.4), against an estimate of about 3.0 hours and a hard stop of 5 hours.

## Doubts

- Two new seeds give three non-independent pairs; N is the largest of 9 correlated differences. It is a rough upper scale of the seed noise, not a variance estimate, which is why the rule doubles it.
- The noise is measured on one model (six-layer Tiny with session inputs) and one recipe (a short continued training from a trained base against a matched control). A from-scratch training would likely vary more.
- Seed noise adds to the user-sampling noise of the confidence interval. A free change judged at 0.02% still needs its CI below 0 on the 732 set and the decisive users and has to hold at T24 (D-1202-01).
- The pages and the decision log (`D-1202-01` gets the measured bar) are updated by the main session, not here.
