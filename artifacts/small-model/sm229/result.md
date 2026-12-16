# Small query-gap sensitivity (SM229)

Public scoring pilot (002658) completed on 16 December in 20.1 seconds with exit code zero. The [registered protocol](design.md) used Small Instant-only (SM205) with six-bit state. All 6,790 benchmark events from the three established public smoke histories matched the pinned reference. Both heads reproduced all per-user LogLoss values exactly at stored precision. Ahead predictions and ratings stayed bitwise identical.

At five seconds, 69 events moved below 85% and five moved back above relative to zero. Across the twelve fixed inputs, 138 events (2.03%) crossed at least once. All fixed inputs had higher pooled Instant LogLoss than the observed gap. Zero was worse for two of three users and five seconds was worse for all three.

| Gap (s) | Pooled Instant LogLoss | Mean recall | Below 85% | Down vs zero | Up vs zero | Mean absolute change vs zero (pp) |
|---|---:|---:|---:|---:|---:|---:|
| observed | 0.149788 | 86.20% | 1395 | 41 | 6 | 0.522 |
| 0 | 0.151369 | 86.50% | 1360 | 0 | 0 | 0.000 |
| 0.2 | 0.151277 | 86.45% | 1363 | 3 | 0 | 0.065 |
| 0.5 | 0.151157 | 86.37% | 1370 | 11 | 1 | 0.187 |
| 1 | 0.151103 | 86.26% | 1384 | 26 | 2 | 0.379 |
| 2 | 0.151292 | 86.12% | 1402 | 45 | 3 | 0.651 |
| 2.5 | 0.151448 | 86.07% | 1404 | 48 | 4 | 0.748 |
| 3 | 0.151600 | 86.03% | 1410 | 54 | 4 | 0.828 |
| 5 | 0.152105 | 85.93% | 1424 | 69 | 5 | 1.040 |
| 10 | 0.152752 | 85.80% | 1446 | 92 | 6 | 1.271 |
| 30 | 0.153571 | 85.63% | 1457 | 105 | 8 | 1.531 |
| 60 | 0.154053 | 85.54% | 1469 | 116 | 7 | 1.663 |
| 120 | 0.154519 | 85.47% | 1477 | 123 | 6 | 1.781 |

Observed recall was 86.36%. The events are recorded reviews with fixed history and unchanged other query inputs. They cannot establish prospective scheduling accuracy, identify causal effects, or estimate queue churn. Three histories are insufficient for a population claim. No fixed-gap recommendation. Inspect reconstructed timing, overlap, caps and session boundaries on the same histories before expanding. Keep all models and the app unchanged.
