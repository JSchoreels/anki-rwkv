# Speed checks 0093: results

Production cool-down path (run tree `wt/speed-run` = `cd220759`), first 100 users of the source pass-2 order, every arm from the same start weights, optimizer state, LR position, seeds and KD replay targets. Timing: R01 replicated blocks (trimmed 5-MAD per-update gain vs the control run of the same block, calibrated SD 1.01%, one-sided 95% lower bound). See `design.md`.

## six-layer Tiny two-head with session inputs (SM183 recipe)

- Control exactness: 6 control runs, 1 distinct final weight hash(es); replica updates identical: True; first 251 updates vs the source run (loss, gradient norm, labels, LR): identical.

| Arm | Runs | Reviews/s (geo mean) | Gain vs control, mean [95% t CI] | One-sided lower | Same weights as control | First differing update | Train loss vs control | Peak allocated / reserved MiB | GPU power mean / busy median W |
|---|---|---|---|---|---|---|---|---|---|
| exact control (C) | 6 | 59,838 | (reference) | — | yes | — | +0.0000% | 3,510 / 6,568 | 92 / 94 |
| TF32 allowed (T) | 6 | 59,798 | -0.02% [-0.53%, +0.50%] | -0.69% | no | 1 | -0.0001% | 3,510 / 6,568 | 94 / 98 |
| BF16 autocast (A) | 0 (failed, see gpu/fail-tiny-A) | — | — | — | — | — | — | — | — |
| ordinary execution (F22) (N) | 6 | 65,739 | +10.67% [+10.24%, +11.10%] | +9.93% | yes | — | +0.0000% | 3,510 / 6,570 | 89 / 92 |

Quick held-out (150 users of the 732 set, fp32, show-time inputs; block-1 checkpoints; review-weighted benchmark LogLoss, change vs the exact control with a user bootstrap 95% CI):

- TF32 allowed (T), 150 users: curve +0.000% [-0.001, +0.001], instant -0.001% [-0.001, -0.000]
- ordinary execution (F22) (N), 150 users: curve +0.000% [+0.000, +0.000], instant +0.000% [+0.000, +0.000]

## Small two-head with session inputs (SM185 recipe)

- Control exactness: 4 control runs, 1 distinct final weight hash(es); replica updates identical: True; first 251 updates vs the source run (loss, gradient norm, labels, LR): identical.

| Arm | Runs | Reviews/s (geo mean) | Gain vs control, mean [95% t CI] | One-sided lower | Same weights as control | First differing update | Train loss vs control | Peak allocated / reserved MiB | GPU power mean / busy median W |
|---|---|---|---|---|---|---|---|---|---|
| exact control (C) | 4 | 27,734 | (reference) | — | yes | — | +0.0000% | 6,573 / 10,176 | 90 / 91 |
| TF32 allowed (T) | 4 | 27,796 | +0.19% [-0.19%, +0.56%] | -0.64% | no | 1 | +0.0000% | 6,573 / 10,176 | 88 / 89 |
| BF16 autocast (A) | 0 (failed, see gpu/fail-small-A) | — | — | — | — | — | — | — | — |
| ordinary execution (F22) (N) | 4 | 30,039 | +8.61% [+8.26%, +8.96%] | +7.72% | yes | — | +0.0000% | 6,573 / 10,176 | 86 / 87 |

Quick held-out (150 users of the 732 set, fp32, show-time inputs; block-1 checkpoints; review-weighted benchmark LogLoss, change vs the exact control with a user bootstrap 95% CI):

- TF32 allowed (T), 150 users: curve +0.000% [-0.001, +0.002], instant +0.000% [-0.000, +0.001]
- ordinary execution (F22) (N), 150 users: curve +0.000% [+0.000, +0.000], instant +0.000% [+0.000, +0.000]

Missing runs: tiny-A-b1, tiny-A-b2, tiny-A-b3, tiny-A-b4, tiny-A-b5, tiny-A-b6, small-A-b1, small-A-b2, small-A-b3, small-A-b4

