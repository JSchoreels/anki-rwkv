# Filtered Tiny recipe comparison (SM226)

**Pass for review.** Keep 20% grade weight as the matched training control for future Tiny Instant experiments on the revised public inputs. The fixed pair reduced Instant LogLoss by **0.0855%** against the new stock pair. It scored **0.0090% worse** [0.0065%, 0.0115%] than the previous mixed-weight confirmation pair (SM223). No new leader, exploration credit, promotion, second seed, broader evaluation or release.

The [registered design](design.md) compares seed 2026 on identical training inputs. The control used four-grade cross-entropy throughout the two cool-down passes. The mixed arm weighted it at 20% and recall loss at 80%. Both then took the same recall-only extra pass. The starting checkpoint and two-head Tiny partner (SM217) predate the revised exclusion. This comparison cannot isolate the effect of excluding reviews. Curve was off.

## Instant results

Each absolute LogLoss cell shows the review-weighted mean followed by the mean across users. Changes use the ratio of summed losses and paired 95% intervals from 2,000 whole-user resamples with seed 0. Lower is better. The four final comparisons all cleared the required 0.02% reduction and negative upper limit.

| Comparison | Users | Stock | Mixed | Mixed vs stock, % [95% interval] |
|---|---:|---:|---:|---:|
| Standard reference before extra pass | 723 | 0.277305 / 0.270060 | 0.276855 / 0.269610 | −0.1626 [−0.1765, −0.1502] |
| Standard reference after extra pass | 723 | 0.277166 / 0.269854 | 0.276829 / 0.269521 | −0.1219 [−0.1351, −0.1106] |
| Decisive reference | 761 | 0.278352 / 0.268779 | 0.278007 / 0.268446 | −0.1242 [−0.1359, −0.1133] |
| Eight-bit factors (T24) | 723 | 0.277381 / 0.270042 | 0.277069 / 0.269730 | −0.1125 [−0.1253, −0.1012] |
| Fixed pair with eight-bit factors (T24) | 723 | 0.277182 / 0.269848 | 0.276945 / 0.269612 | −0.0855 [−0.0948, −0.0778] |

Both pairs used the same two-head partner with 68% weight on Instant-Only. Against the recall-weighted Tiny reference (SM217), the mixed pair gained 0.0946% [0.0868%, 0.1033%]. The stock pair gained only 0.0091% [0.0048%, 0.0130%]. The earlier mixed-weight pair remains ahead. The standard reference extra pass reduced loss by 0.0501% for stock and 0.0094% for mixed. The initial advantage narrowed.

## Grade safeguards and evidence

Against fresh stock before the extra pass, final mixed four-grade loss rose 0.2709% [0.2464%, 0.2967%] and conditional grade loss rose 0.7509% [0.6983%, 0.8143%]. Both stayed within the respective 0.5% and 1% limits. Against historical stock Tiny (SM204), the increases were 0.2676% and 0.7475%.

Training used BF16 computation and FP32 master weights. Each cool-down pass used one 32,768-review chunk per update, 579,585,986 presentations and 503,568,522 Instant labels. Each extra pass used 5,500 visits, 2,750 updates and 222,996,818 reviews. Both training arms matched on the 8,000 protocol rows, initial weights, order, chunks, seeds, learning rates and per-update label counts across 22,006 updates per pass. The pinned implementation constructs masks independently of grade weight. Training logs record counts only, so bitwise training mask equality remains unverified. Reference scoring matched counts. The paired T24 readout checked identical review IDs and labels across all five sets of 723 prediction files. Maximum absolute dump disagreement was below 0.0000005, within the 0.000002 tolerance.

| Training | Reviews | Seconds | Reviews/s |
|---|---:|---:|---:|
| Stock including extra pass | 1,382,168,790 | 20,392.42 | 67,779 |
| Mixed including extra pass | 1,382,168,790 | 20,522.56 | 67,349 |

These are descriptive training times. All 16 tickets including checks and scoring consumed 780.33 GPU minutes against 850 estimated and 1,000 maximum. See the [aggregate readout](gpu/readout-sm226.json) and [training checks](sm226_check.py). The previous mixed-weight confirmation (SM223) also has lower standalone standard reference loss on 723 users (0.276801 vs 0.276829). The display leaderboard uses a different 716-user common set. Compare the matched numbers above directly.
