# One extra training pass on Big with session inputs (SM198): result

Read out Thu 2026-12-03 after `SM198 DONE` (18:42), report exit 0 (both arms decided). Both arms are **NO GO**.

## The question

The extra-pass screen (SM197) found that one extra continued-training pass gave an instant gain of 0.12% to 0.19% on every Small and Tiny model with session inputs, on both the 732 set and the decisive users. This test asks whether Big benefits in the same way.

## The recipe adaptation (design.md)

The pass runs Big's own epoch pipeline unchanged, on Big's own training users (ids 5000-10000, 5,001 users), each user's first 40,960 reviews (136,797,335 reviews, 10,819 updates). It uses a fresh AdamW, a 200-update warmup, a peak learning rate of 7e-5 (0.2 times the epoch's 3.5e-4), hard labels and no teacher. Big's pipeline has no parameter freezing, so there is no first phase with the trunk frozen (the Small and Tiny recipe has one).

## The rule (pre-registered)

The pass is free in the app but costs about 3 GPU hours per Big model per release, so the bar is 0.05%. The instant head must improve by at least 0.05% with the 95% confidence interval upper bound below 0, on the 732 set and on Big's decisive users at the reference format, and it must be kept at the shipped format (F6) on the 732 set. For the two-head model the curve head must not get worse: the interval upper bound must be at most +0.05% on both reference sets. The 7 longest 732-set users do not fit in GPU memory with Big, so the rule users are 716 (732 set, reference), 765 (decisive users) and 718 (732 set, F6).

## Verdicts

### Big Instant-Only with session inputs (SM188) plus one extra pass: NO GO

| set / format | rule users | head | start LogLoss | after the pass | change | 95% CI |
|---|---|---|---|---|---|---|
| 732 reference | 716 | instant | 0.271268 | 0.271267 | -0.000% | [-0.006, +0.005] |
| 732 reference | 716 | curve | 0.304141 | 0.304345 | +0.067% | [+0.038, +0.100] |
| decisive reference | 765 | instant | 0.279049 | 0.279047 | -0.001% | [-0.006, +0.004] |
| decisive reference | 765 | curve | 0.314085 | 0.314350 | +0.084% | [+0.064, +0.106] |
| 732 F6 | 718 | instant | 0.273757 | 0.273756 | -0.000% | [-0.007, +0.005] |
| 732 F6 | 718 | curve | 0.306170 | 0.306369 | +0.065% | [+0.038, +0.097] |

The instant LogLoss after the pass is 0.271267 on the 732 set at the reference format, against 0.271268 for the starting model (0.27127). The pass changed nothing on the instant head. This model was trained with curve loss weight 0, so its curve head is untrained and its movement is not a loss of anything the model was meant to do.

### Big two-head with session inputs (SM187) plus one extra pass: NO GO (curve worse)

| set / format | rule users | head | start LogLoss | after the pass | change | 95% CI |
|---|---|---|---|---|---|---|
| 732 reference | 716 | instant | 0.272040 | 0.272018 | -0.008% | [-0.015, -0.001] |
| 732 reference | 716 | curve | 0.297654 | 0.297858 | +0.069% | [+0.036, +0.110] |
| decisive reference | 765 | instant | 0.279824 | 0.279800 | -0.009% | [-0.015, -0.003] |
| decisive reference | 765 | curve | 0.307946 | 0.308161 | +0.070% | [+0.038, +0.103] |
| 732 F6 | 718 | instant | 0.274507 | 0.274486 | -0.008% | [-0.015, -0.001] |
| 732 F6 | 718 | curve | 0.299741 | 0.299935 | +0.065% | [+0.031, +0.103] |

The instant head improves by only 0.008% to 0.009%, far under the 0.05% bar, and the curve head gets worse by about 0.07%, with an interval upper bound above the allowed +0.05%.

## The contrast with Small and Tiny

The same kind of pass gave -0.12% to -0.19% on every Small and Tiny model with session inputs in the extra-pass screen (SM197). On Big Instant-Only with session inputs (SM188) it gave -0.000%, and on Big two-head with session inputs (SM187) it gave -0.008%. The effect is not there for Big.

## The likely reasons (from design.md and the data)

These are explanations from the design and the numbers; none was tested by a separate experiment.

1. Big Instant-Only with session inputs (SM188) had already trained two epochs with session inputs and was already converged, so a third pass of the same data has little left to give. The Small and Tiny models in the screen had seen the session inputs for less training.
2. Big's pass is not the Small and Tiny pass. Big's pipeline cannot freeze the trunk for a first phase, so the whole network trains from the first update. The peak learning rate (7e-5) is 0.2 times Big's own epoch rate, an adaptation and not a tuned value. It uses hard labels and no teacher, as the Small and Tiny pass does, but without the setup that made it help there.
3. The two-head model losing about 0.07% on the curve head suggests that the hard-label pass pulls the curve head away from how its original epoch trained it, while giving almost nothing to the instant head in return. The untrained curve head of Big Instant-Only with session inputs (SM188) moved by the same +0.067%, which fits this reading: the shared trunk is being moved toward instant-only behaviour.

The design note's caveat still applies: the learning rate was adapted, not tuned, so this result does not rule out a pass at another learning rate. Given a measured gain of zero to 0.008%, a search is not worth its GPU cost.

## The consequence

The next family keeps the existing Big models, Big two-head with session inputs (SM187) and Big Instant-Only with session inputs (SM188), unchanged. The extra pass is a Small and Tiny recipe only.

## Training speed, time and memory

Both passes used the same trainer implementation as the starting models (`trainer_identical` is true in both arms, implementation `4654d729...`).

| arm | updates | reviews | training seconds | reviews per second | peak allocated | peak reserved |
|---|---|---|---|---|---|---|
| Big Instant-Only with session inputs (SM188) + pass | 10,819 | 136,797,335 | 9,664 | 14,156 | 10,073 MiB | 12,420 MiB |
| Big two-head with session inputs (SM187) + pass | 10,819 | 136,797,335 | 9,674 | 14,141 | 10,071 MiB | 12,418 MiB |

GPU minutes per ticket (total 495.7, budget 720): smoke 3.9; training of the Instant-Only arm 161.2; scoring of its pass model 12.5 + 1.3 + 0.9 (732 set, reference), 14.3 (decisive), 24.3 + 1.9 + 1.3 (732 set, F6), and of its start model at F6 24.1 + 2.4 + 1.5; training of the two-head arm 161.7; scoring of its pass model 12.7 + 1.3 + 1.0, 14.3, 24.4 + 1.9 + 1.3, and of its start model at F6 24.3 + 1.9 + 1.3 (each triple is the first pass and the memory retry passes). The 8.3 GPU hours are mostly the two trainings (about 2.7 hours each).
