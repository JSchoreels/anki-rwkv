# Speed checks 0093: result

Report only; nothing here changes a default. Numbers come from `speed0093-result.json` / `.md` (run tree `wt/speed-run` = `cd220759`, first 100 users of the source pass-2 order, same start weights, optimizer state, LR position, seeds and KD targets in every arm). Used 91 GPU minutes of the 360 allowed.

## Control exactness

For the six-layer Tiny two-head with session inputs (SM183), the 6 control runs ended on one single weight hash and had identical updates, and the first 251 updates equal the recorded SM183 pass-2 run (loss, gradient norm, labels, LR). The same holds for the Small two-head with session inputs (SM185): 4 control runs, one hash, first 251 updates identical to the recorded run. The control is exact, so the comparisons are valid.

## Per arm

Reviews/s is the geometric mean; the gain is versus the control runs of the same blocks (95% CI, one-sided lower bound). The ETA is the 8k-user 10-epoch estimate from the report.

| Model | Arm | Reviews/s | Gain vs control | One-sided lower | 8k 10-epoch ETA | Weights vs control | Train loss | GPU power mean W |
|---|---|---|---|---|---|---|---|---|
| Tiny (SM183) | exact control | 59,838 | reference | n/a | 27.0 h | n/a | n/a | 92 |
| Tiny (SM183) | TF32 (F94) | 59,798 | -0.02% [-0.53%, +0.50%] | -0.69% | 27.0 h | differ from update 1 | -0.0001% | 94 |
| Tiny (SM183) | BF16 autocast (F95) | failed | n/a | n/a | n/a | n/a | n/a | n/a |
| Tiny (SM183) | ordinary execution (F22) | 65,739 | +10.67% [+10.24%, +11.10%] | +9.93% | 24.6 h | identical | +0.0000% | 89 |
| Small (SM185) | exact control | 27,734 | reference | n/a | 58.3 h | n/a | n/a | 90 |
| Small (SM185) | TF32 (F94) | 27,796 | +0.19% [-0.19%, +0.56%] | -0.64% | 58.2 h | differ from update 1 | +0.0000% | 88 |
| Small (SM185) | BF16 autocast (F95) | failed | n/a | n/a | n/a | n/a | n/a | n/a |
| Small (SM185) | ordinary execution (F22) | 30,039 | +8.61% [+8.26%, +8.96%] | +7.72% | 53.8 h | identical | +0.0000% | 86 |

Peak memory is the same in every arm (Tiny 3,510 MiB allocated / about 6,570 reserved; Small 6,573 / 10,176). GPU power is about 86 to 98 W in every arm, far below the 400 W cap, which confirms the path is host-bound.

Quick held-out (150 users of the 732 set, fp32, show-time inputs, change vs control with user-bootstrap CI): TF32 on Tiny curve +0.000% [-0.001, +0.001], instant -0.001% [-0.001, -0.000]; TF32 on Small curve +0.000%, instant +0.000%; ordinary execution (F22) +0.000% on both heads for both models.

## Verdicts

- **TF32 (F94): no gain.** Speed change is within noise on both models (-0.02% and +0.19%, lower bounds negative). The trunk already computes in BF16; only the output-head linears and the loss run in FP32, and the path is host-dispatch bound, so TF32 has nothing to speed up. It also breaks bit-exactness from update 1 for no benefit. Not worth a tolerance track.
- **BF16 autocast (F95): not runnable with the compiled model.** The trainer smoke failed on both models (`gpu/fail-tiny-A`, `gpu/fail-small-A`, `gpu/smoke-*-A.out`). First lines of the error: "RuntimeError: The following operation failed in the TorchScript interpreter ... in `_get_loss_variant` -> `forward_batch_variant` -> `_interleaved_streams`" and then "RuntimeError: expected dtype float for `weight` but got dtype struct c10::BFloat16" (raised from `state_carry_train.carry_layer`). The scripted carried-state layer expects float32 weights. Making it work would need source changes, which are out of scope.
- **Ordinary execution (F22, `nondeterministic: true`, i.e. `torch.use_deterministic_algorithms(False)`): about 9 to 11% faster with bit-identical weights on 100 users.** Tiny +10.67% (lower bound +9.93%), Small +8.61% (lower bound +7.72%), final weights identical to the control, held-out change +0.000%. This is a candidate for the default on this path, after a longer exactness check (more users, a full cool-down, and a scorer check), since identical weights on 100 users do not prove identical weights everywhere.
- **F05 (CUDA Graphs): not runnable as implemented.** `f05-shape-audit-300.json` shows 717 distinct shape keys in 717 updates (0 second-use hits; all 417 full 32,768-review windows distinct), and today's trainer refuses `dynamic_graphs` twice. See `design.md` section F05 for what a working version would need.
