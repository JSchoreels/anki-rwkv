# Synthetic six-bit arithmetic (SM227)

**Close the diagnostic.** Switching to the unfused CUDA encoder leaves discrepancies on identical operands. Keep the eight-bit format (T24) and the existing [six-bit scoring stop (SM225)](https://github.com/JSchoreels/anki-rwkv/blob/93ec2b331996736d7f4e1cbc6312925503be3f98/artifacts/small-model/sm225/sm225-result.md). Neither the cause of the historical Instant difference nor a repair is established.

The [registered test](design.md) passed CPU preflight and frozen replay. The synthetic GPU check (002656) exited successfully in about five seconds on 16 December. No reviews, checkpoints or quality evaluation. [Aggregate measurements](gpu/summary.json) include the implementation hashes, controls, counts and per-write maxima and medians for both widths and both input groups.

## Six-bit matrices

Each cell gives the first differing sampled write and the peak relative Frobenius difference against CPU. We sampled writes 1, 2, 15, 16, 17 and 32. Each group has 32 sequences. Frozen operands came from the CPU six-bit trajectory. In the recurrent test each route used its own previous reconstruction.

| Width and inputs | Frozen fused | Frozen unfused | Recurrent fused | Recurrent unfused |
|---|---|---|---|---|
| 16 ordinary | 17 / 0.000639 | 2 / 0.000639 | 17 / 0.2282 | 2 / 0.08922 |
| 32 ordinary | 17 / 0.008560 | 17 / 0.008560 | 15 / 0.30795 | 17 / 0.30795 |
| 16 nearly dependent | 2 / 0.000115 | 2 / 0.000137 | 2 / 0.001104 | 2 / 0.06350 |
| 32 nearly dependent | 2 / 0.000146 | 2 / 0.000129 | 2 / 0.07850 | 2 / 0.06602 |

Both routes reached 0.31049 maximum absolute difference on frozen matrices and 3.0973 in recurrence. For ordinary width 32 at write 32, the worst recurrent relative difference reached 0.30795 while the median was zero. One aligned left code changed on each route for frozen inputs there. At write 17 the ordinary frozen difference appeared without any visible left-code or scale change. Right factors are unavailable. Fused ordinary frozen inputs agreed through the transition to rank four at write 16. The recurrent width 32 difference already appeared at write 15.

The eight-bit control also diverged in recurrence, up to 0.30275 fused and 0.06202 unfused. Unquantized factors reached 0.00006786. Numerical drift is possible across formats and paths. These maxima do not predict review loss or establish a quality ranking.
