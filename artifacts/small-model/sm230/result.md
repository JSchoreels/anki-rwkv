# Small scheduling at the answer boundary (SM230)

**Hold both new estimators.** Prior Small (SM113) had the lowest scheduling loss and the highest within-history AUC of the three scheduling options in this screen. The current model (SM205) stayed unchanged for live questions. Prior scheduling would require maintaining another recurrent state. Investigate that cost before considering a fallback. No production change.

The [registered screen](design.md) ran once on December 16. The timed scoring ticket (002659) finished in 30.1 seconds. All three histories matched after 1,000 warm-up answers per history. Both stock live paths reproduced their predictions bitwise after the experiment. The current stock reference matched at stored precision. Answer-update inputs and ahead predictions stayed fixed across controlled query interventions for each model.

## Recorded outcomes

LogLoss, bias (prediction minus actual), Brier and ten-bin calibration error pool 6,203 matched events. Mean AUC gives each history equal weight and awards half-credit for ties. Higher AUC means remembered cards tended to receive higher recall than forgotten cards. It compares recorded events within a history, with no labels for unreviewed alternatives at that time.

| Query | Instant LogLoss | Bias | Brier | Calibration error | Mean AUC | Tied pairs |
|---|---:|---:|---:|---:|---:|---:|
| Prior stock live | 0.160744 | -0.001856 | 0.047516 | 0.006104 | 0.91722 | 0 |
| Current stock live | 0.160851 | -0.001096 | 0.047681 | 0.006519 | 0.91482 | 0 |
| Prior controlled live | 0.160520 | -0.001054 | 0.047387 | 0.006811 | 0.91598 | 0 |
| Current controlled live | 0.160711 | -0.000262 | 0.047556 | 0.006834 | 0.91236 | 0 |
| Controlled live, gap zero | 0.162398 | +0.002824 | 0.048151 | 0.004229 | 0.91353 | 0 |
| Prior at boundary | 0.161797 | +0.000302 | 0.047955 | 0.004089 | 0.91622 | 0 |
| Current at boundary | 0.163285 | +0.003582 | 0.048528 | 0.004002 | 0.91410 | 0 |
| Past-gap mixture | 0.162851 | +0.001576 | 0.048304 | 0.005055 | 0.91489 | 0 |

The two scheduling candidates passed the pooled calibration guard but missed the required loss improvement. Absolute bias for current boundary scoring rose by 0.00572 on the third history alone. Both candidates lost on two histories. That third history supplied 855 of 921 lapses. The live comparison had no positive gain to use as a retention denominator. This small, selected screen cannot estimate the population gain.

| Paired loss difference | Pooled | 95% resampling interval | A | B | C |
|---|---:|---:|---:|---:|---:|
| Current stock live minus Prior stock live | +0.000107 | [-0.000349, +0.000456] | +0.000456 | +0.000383 | -0.000349 |
| Current controlled live minus Prior controlled live | +0.000191 | [-0.000107, +0.000827] | +0.000827 | +0.000056 | -0.000107 |
| Current at boundary minus Prior at boundary | +0.001488 | [-0.000238, +0.002827] | +0.001653 | -0.000238 | +0.002827 |
| Past-gap mixture minus Prior at boundary | +0.001054 | [-0.000199, +0.001849] | +0.001849 | -0.000199 | +0.001592 |
| Past-gap mixture minus Current at boundary | -0.000434 | [-0.001235, +0.000196] | +0.000196 | +0.000040 | -0.001235 |
| Current at boundary minus Current controlled live | +0.002574 | [+0.000215, +0.005945] | +0.000404 | +0.000215 | +0.005945 |
| Past-gap mixture minus Current controlled live | +0.002140 | [+0.000255, +0.004709] | +0.000599 | +0.000255 | +0.004709 |

Intervals are discrete empirical quantiles over all 27 ordered resamples of the three paired histories with replacement. Each resample pools events. Precision is limited.

| History | Remembered | Forgotten | Pairs | Prior AUC | Current boundary AUC | Mixture AUC |
|---|---:|---:|---:|---:|---:|---:|
| A | 1562 | 47 | 73414 | 0.94324 | 0.94321 | 0.94099 |
| B | 2074 | 19 | 39406 | 0.87596 | 0.87086 | 0.87479 |
| C | 1646 | 855 | 1407330 | 0.92947 | 0.92823 | 0.92889 |

## Ascending R without new answers

Each prefix supplied 128 recent distinct cards. Raw recall was sorted ascending with card ID breaking ties, then filtered below 85%. Only the query gap moved. Adjacent steps used 0, 0.2, 0.5, 1, 2, 2.5, 3, 5, 10, 30, 60 and 120 seconds. Changes can reverse even in this short range.

| Pool | Eligible counts in order | Cards crossing | Crossings | Reversals | Empty to nonempty | Raw top changes | Eligible top changes / comparable | Common swaps / pairs |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1 | 1 | 1 | 0 | 1 | 2 | 0 / 3 | 0 / 0 |
| B | 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 | 0 | 0 | 0 | 0 | 0 | 0 / 0 | 0 / 0 |
| C | 49, 50, 50, 51, 51, 51, 51, 49, 49, 50, 50, 50 | 5 | 7 | 2 | 0 | 0 | 0 / 11 | 154 / 13380 |

Pool A reopened at ten seconds. Minimum adjacent raw top-ten overlaps were 9, 8 and 9. Only pool C offered ten eligible cards, with minimum overlap 9 of 10 across 11 steps. The first eligible card stayed fixed whenever both adjacent lists were nonempty. The same held when restricted to their common cards. Holding mixture membership fixed and applying moving-gap ranks still reversed 153 of 12,936 comparable pairs in C. The other pools had no eligible hybrid cards. Freezing both order and membership prevents movement by construction. Prior, current and mixture frozen counts were 0, 0 and 0 in A and B, and 47, 49 and 49 in C. No conclusion about actual workload, due limits, full clock movement or outcomes of alternative cards follows.

## Cost and scope

| Scoring control | Evaluations | Offline replay seconds | History reviews/s |
|---|---:|---:|---:|
| Prior boundary | 1 | 0.1134 | 101,372 |
| Current boundary | 1 | 0.2729 | 42,103 |
| Past-gap mixture | 5 | 1.3449 | 8,544 |

These totals cover synchronized full-history GPU evaluations of 11,491 source reviews, including warm-up. They exclude preparation and transfers. They are single observations using different state codecs. Native queue latency, memory and throughput remain unknown. The mixture uses five predictions per candidate, while the current boundary estimator could reuse current model state. Prior scheduling alongside current live prediction needs separate state.

The stock inputs use the benchmark metadata. The controlled comparison uses one proxy note per card and a shared neutral deck and preset, preserving all actual answers. ID and day encodings are frozen after the prefix with deterministic codes for later IDs. The last recorded answer supplies the known day and clock. The five-point estimator averages over previously completed within-session gaps with all other features frozen. Recorded card identity selects the outcome for analysis. No next timing, duration or grade is supplied to that estimate. Logged overlaps can precede the reconstructed boundary. These outcomes do not show what would happen under a different schedule. No native replay, population validation, larger or smaller model, or separately trained head has been tested here.
