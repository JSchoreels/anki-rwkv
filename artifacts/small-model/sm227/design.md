# Synthetic six-bit arithmetic (SM227)

This size diagnostic follows the [six-bit Tiny stop (SM225)](https://github.com/JSchoreels/anki-rwkv/blob/93ec2b331996736d7f4e1cbc6312925503be3f98/artifacts/small-model/sm225/sm225-result.md). The original difference of 0.000027 exceeded the unchanged 0.000010 per-user Instant loss limit. Keep the scoring stop in force. No model, review data, quality estimate, speed benchmark, format change or activation.

## Before running

Use the clean pinned scoring implementation (7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090) without edits. Run a CPU check first. Require finite values, correct shape, rank limit two before write 16 and four from write 16, unused left columns zero, scale and code checks and byte-stable CPU replay at recorded writes. On the first two float writes allow maximum relative reconstruction error below 0.00005 on ordinary matrices and 0.001 on nearly dependent matrices where the eigenvalue cutoff may drop the small direction. Stop on failure.

## One GPU check

Estimate two GPU minutes, cap five including overhead, child timeout 285 seconds. No retries. Seed 2026 per width. Use 64 single-head sequences at each of widths 16 and 32. Half have ordinary vectors, half use a fixed direction with 0.0001 Gaussian noise. Apply 32 right transforms and rank-one updates using identical CPU arithmetic between encodes. Save input tensors from the CPU six-bit path for writes 1, 2, 15, 16, 17 and 32. Compare CPU against both fused and unfused CUDA paths in float32. Controls are eight-bit and unquantized factors with the same rank tiers.

Report frozen writes separately from recurrent drift. Compare maximum absolute matrix error, maximum and median relative Frobenius error, and count of differing matrices per group. Check byte replay on frozen inputs. Compare returned left-factor codes and reconstructed scales after optimal sign and permutation matching. The encoder does not expose right factors. Treat these diagnostics as localization evidence only. A difference does not identify the cause of the historical user result. Only a demonstrated remedy warrants reconsidering the original strict test. Keep eight-bit factors (T24) in place.
