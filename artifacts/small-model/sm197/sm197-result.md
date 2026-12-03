# SM197 read-out (sm197_report.py)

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

Training: {"sm197-sio-ctl": {"status": "complete", "reviews": 150546886, "training_seconds": 3875.5, "reviews_per_second": 38846, "peak_allocated_mib": 7938}, "sm197-tth-ctl": {"status": "complete", "reviews": 222527100, "training_seconds": 2727.4, "reviews_per_second": 81589, "peak_allocated_mib": 8066}}

GPU minutes: 225.5
