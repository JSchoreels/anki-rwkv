# SM198 read-out (sm198_report.py)

**Big Instant-Only with session inputs (SM188) + one extra pass: NO GO** [pre-registered]

| set / format | rule users | head | start LogLoss | after the pass | change | 95% CI |
|---|---|---|---|---|---|---|
| 732 REF | 716 | instant | 0.271268 | 0.271267 | -0.000% | [-0.006, +0.005] |
| 732 REF | 716 | curve | 0.304141 | 0.304345 | +0.067% | [+0.038, +0.100] |
| decisive REF | 765 | instant | 0.279049 | 0.279047 | -0.001% | [-0.006, +0.004] |
| decisive REF | 765 | curve | 0.314085 | 0.314350 | +0.084% | [+0.064, +0.106] |
| 732 F6 | 718 | instant | 0.273757 | 0.273756 | -0.000% | [-0.007, +0.005] |
| 732 F6 | 718 | curve | 0.306170 | 0.306369 | +0.065% | [+0.038, +0.097] |

Training: {"status": "complete", "updates": 10819, "review_presentations": 136797335, "training_seconds": 9663.619963899982, "reviews_per_second": 14155.910053481884, "peak_allocated_mib": 10072.65478515625, "peak_reserved_mib": 12420.0, "implementation_sha256": "4654d729cade8325867c0cd961c615dbad26e11d9889d4f81791edf9555c1009", "trainer_identical": true}

**Big two-head with session inputs (SM187) + one extra pass: NO GO** (curve worse) [pre-registered]

| set / format | rule users | head | start LogLoss | after the pass | change | 95% CI |
|---|---|---|---|---|---|---|
| 732 REF | 716 | instant | 0.272040 | 0.272018 | -0.008% | [-0.015, -0.001] |
| 732 REF | 716 | curve | 0.297654 | 0.297858 | +0.069% | [+0.036, +0.110] |
| decisive REF | 765 | instant | 0.279824 | 0.279800 | -0.009% | [-0.015, -0.003] |
| decisive REF | 765 | curve | 0.307946 | 0.308161 | +0.070% | [+0.038, +0.103] |
| 732 F6 | 718 | instant | 0.274507 | 0.274486 | -0.008% | [-0.015, -0.001] |
| 732 F6 | 718 | curve | 0.299741 | 0.299935 | +0.065% | [+0.031, +0.103] |

Training: {"status": "complete", "updates": 10819, "review_presentations": 136797335, "training_seconds": 9673.686768600019, "reviews_per_second": 14141.178877533306, "peak_allocated_mib": 10071.42333984375, "peak_reserved_mib": 12418.0, "implementation_sha256": "4654d729cade8325867c0cd961c615dbad26e11d9889d4f81791edf9555c1009", "trainer_identical": true}

GPU minutes: 495.7
