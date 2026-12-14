# Six-bit Tiny states (SM225) stopped at the parity check

**No quality verdict.** The Instant-Only smoke ticket (002638-sm225) stopped on 14 December 2026 at 13:18:10 Brussels time. One of three Instant benchmark LogLoss differences reached +0.000027 GPU minus CPU, 2.7 times the [registered limit](design.md). The full comparison never started. Keep eight-bit Tiny factors (T24) unchanged.

## Matched numerical check

I joined the three GPU rows to the same three CPU users for Mixed-weight Tiny Instant-Only (SM223, seed 2026, `rk2x`). Both used six-bit factors (F6, `w8+lr2.16.4q6x8`), rank 2 changing to 4 at 16 answers, int8 shifts and weights, the same checkpoint, session inputs, `e2s-query`, neighbour deletion and single-lane array metrics. All six matched rows record the clean frozen scorer (7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090). The registered experiment revision was the six-bit screen (d04d8a5d5d5c43f7e9af15604f162671afd14530).

Review counts, label counts and benchmark sizes matched for every user. Each device covered 13,074 reviews, 8,481 labels per output and all 6,985 benchmark decisions per output. Differences below use stored six-decimal benchmark LogLoss. The signed means weight users by benchmark size.

| Output | Maximum absolute difference | Signed mean, GPU minus CPU | Users above 0.000010 |
| --- | ---: | ---: | ---: |
| Curve (ahead diagnostic) | 0.000000 | 0.00000000 | 0 of 3 |
| Instant | 0.000027 | +0.00000976 | 1 of 3 |

The [parity check](sm225_report.py) requires every user and both outputs to pass. Averaging cannot rescue a miss. The ahead output on an Instant-Only model is a diagnostic. It says nothing about two-head Curve quality. The coverage message and stale track name in the launcher's final stop line mask the specific failure recorded by the assertion in `gpu/score.out`. No smoke row was missing.

## Interpretation and disposition

The [repository rule](../../../AGENT.md#discrete-state-codecs-adopted-2026-10-20) gives no exception for six-bit factors with int8 shifts. The GPU path uses the low-rank Torch step loop. Its use of state-VQ slots does not make this a vector-quantized codebook. Small device differences near a factor rounding boundary could change a quantized state and propagate through later reviews. The stored aggregates cannot identify the first divergence or rule out an implementation discrepancy.

The earlier state-format study (SM152) used limits of 0.000300 per user and 0.000100 for the absolute signed mean on low-rank states. Rechecking its saved six-bit smoke rows for six-layer Tiny (SM130) against today's strict limit gives three misses in six Instant comparisons across both members and two in three Curve comparisons for the two-head member. The largest absolute difference was 0.000017. That precedent explains how the earlier screen passed under its own rules. It provides no waiver here.

The CPU reference also covered recall-weighted two-head Tiny (SM217), but that GPU ticket never started. Neither the 723-user comparison with matched eight-bit controls nor the fixed 0.68 pair, Big references, grade checks or card diagnostics ran. Effects and confidence intervals are unavailable. No training, promotion, export, activation or exploration credit. Leave scoring stopped pending operator review and a demonstrated remedy under the frozen rule.

## Timing and evidence

The ticket waited zero seconds, occupied the GPU for 12 seconds and exited 1. The launcher charged 0.216 of 60 GPU minutes including overhead. The GPU scorer reported 8 seconds and 1,671 review evaluations/s including startup. Summed GPU row timings were 1.28 seconds of preparation and 1.679 model seconds (about 7,787 reviews/s). Matched CPU rows recorded 0.47 preparation seconds and 4.430 model seconds (about 2,951 reviews/s). CPU preparation was shared across two models. These short scoring timings do not establish training speed or an eight-bit speed comparison.

Local evidence consists of `gpu/check-cpu.jsonl`, `gpu/sm225-rows-732.jsonl`, `gpu/cpu-proof.out`, `gpu/score.out`, `gpu/launch-sm225-gpu.log` and `gpu/gpu-minutes.jsonl`. Historical evidence is in the earlier codec study (8f4604c7d7516b6036729184fda59c91490cd1b6), under `artifacts/small-model/sm152/` in `cpu/smoke-cpu-rows.jsonl`, `gpu/smoke-gpu-rows.jsonl`, `gpu/smoke-check.json` and `sm152_report.py`.
