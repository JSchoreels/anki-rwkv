# Matched six-bit Small scheduling (SM231)

**NO-GO for using current Small (SM205) at the last answer boundary.** Prior Small (SM113) predicted the next recorded outcome better there. Current Small won at question time. Freezing both eligibility and rank removed churn in the test pools, but freezing the current model's answer-boundary score failed the [preregistered](design.md) accuracy and calibration gates. The strongest fallback to investigate is prior Small for scheduling alongside unchanged current Small for live prediction. That would require a second state and native cost checks. No change to production or release recommendation follows from this screen.

## Outcome prediction

All 23 blocks matched all 723 standard public histories, with no exclusions or timeouts. Both arms processed 42,811,256 reviews each. After the first 1,000 answers per history, the matched set contained 30,476,751 events, including 26,072,188 recalls. The recorded next card selects the outcome. The boundary query has that card's identity and prefix information through the last answer, including its recorded day. It receives no next presentation time, duration or grade. Controlled inputs use one note per card, a shared deck and preset, and prefix-derived codes. The zero diagnostic changes only the gap at the observed query and retains other show-time inputs.

| Instant query | Pooled LogLoss | Equal-history LogLoss | Bias | Brier | ECE | AUC | Tied pairs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prior stock live | 0.278142 | 0.270433 | −0.001520 | 0.085122 | 0.001520 | 0.844338 | 45,755 |
| Current stock live | 0.275715 | 0.268501 | +0.000632 | 0.084411 | 0.000632 | 0.847631 | 44,878 |
| Prior controlled live | 0.280141 | 0.272173 | −0.001526 | 0.085663 | 0.001526 | 0.841230 | 47,208 |
| Current controlled live | 0.277784 | 0.270267 | +0.000629 | 0.084969 | 0.000629 | 0.844274 | 45,858 |
| Current zero | 0.280774 | 0.272888 | +0.005852 | 0.085831 | 0.005863 | 0.840768 | 50,468 |
| Prior boundary | 0.280603 | 0.272964 | −0.001011 | 0.085781 | 0.001011 | 0.839865 | 47,679 |
| Current boundary | 0.281257 | 0.273703 | +0.006236 | 0.085944 | 0.006254 | 0.839402 | 50,708 |

Bias is pooled predicted minus observed recall. Brier and ten-bin expected calibration error (ECE) are pooled. At the boundary, absolute bias rose by 0.005225 and ECE by 0.005243, each beyond the 0.005 allowance. AUC averages 721 defined histories, with two single-class histories omitted. It credits a forgotten card with lower recall than a remembered one, counting ties as half across 426,196,003,020 within-history pairs. This measures discrimination on recorded events. Unseen alternatives have no observed outcome.

| Instant LogLoss difference | Pooled [95% interval] | Equal-history [95% interval] | Histories improved |
|---|---:|---:|---:|
| Current − prior boundary (primary) | +0.000653 [+0.000485, +0.000881] | +0.000739 [+0.000600, +0.000910] | 181 |
| Current − prior stock live | −0.002427 [−0.002914, −0.001998] | −0.001932 [−0.002161, −0.001709] | 633 |
| Current − prior controlled live | −0.002357 [−0.002843, −0.001931] | −0.001906 [−0.002143, −0.001679] | 613 |
| Current zero − prior boundary | +0.000170 [+0.000007, +0.000385] | −0.000076 [−0.000217, +0.000093] | 435 |
| Current boundary − controlled live | +0.003473 [+0.002905, +0.004172] | +0.003436 [+0.003081, +0.003820] | 26 |
| Prior boundary − controlled live | +0.000463 [+0.000413, +0.000518] | +0.000791 [+0.000710, +0.000878] | 78 |

Lower is better. Intervals use 10,000 paired history bootstrap draws with seed 20261216. No loss ties. Both primary intervals lie above zero. The pooled boundary gain divided by the controlled live gain was **−27.7%**, a reversal. Removing 459,828 overlaps (reconstructed show before preceding answer) left 30,016,923 events in all 723 histories. The primary difference remained +0.000661 [+0.000490, +0.000892] pooled and +0.000751 [+0.000607, +0.000924] equal-history, with 180 histories improved. Controlled live remained better by 0.002396 pooled. The comparison cannot identify why the gap predicts outcomes or estimate retention under another scheduling policy.

## Eligibility and Ascending R without new answers

The 91,766 candidate cards comprise up to 128 most recently answered distinct cards per prefix at answer 1,000. Only the current gap changes at 0, 0.2, 0.5, 1, 2, 2.5, 3, 5, 10, 30, 60 and 120 seconds. Sort by raw recall ascending, then card ID, and keep recall below 85%. Counts compare adjacent offsets starting at zero.

| Moving current score | Through 5 s | Through 120 s |
|---|---:|---:|
| Crossings / distinct cards / affected histories | 7,283 / 7,225 / 538 | 12,267 / 10,480 / 570 |
| Repeat crossings / affected histories | 58 / 29 | 1,787 / 316 |
| Empty to nonempty transitions / histories | 69 / 69 | 89 / 89 |
| Count range per history, median / p90 / max | 4 / 28 / 92 | 7 / 40 / 112 |
| First card changed, before eligibility | 228 / 5,061 | 405 / 7,953 |
| First eligible changed, both sets nonempty | 110 / 3,697 | 226 / 6,009 |
| First changed among common eligible cards | 108 / 3,697 | 221 / 6,008 |
| Mean top-ten overlap, eligible / common only | 9.798 / 9.802 | 9.750 / 9.756 |
| Common eligible pair inversions | 64,897 / 5,166,554 | 147,128 / 9,130,819 |

Top-ten means require ten cards on each side under the indicated restriction. Moving eligibility rose from 18,239 cards at zero to 25,212 at 5 s, peaked at 26,785 at 30 s and ended at 26,426. Empty pools numbered 221, 153, 138 and 140 respectively. These are prefix pools with fixed clocks. They do not measure app queue sizes or full idle refresh.

Freezing eligibility and order gave zero crossings, reopenings and rank changes by construction for prior boundary (19,399 eligible), current boundary (18,239) and the five-quantile past-gap mixture (19,136). With those same memberships and moving current rank, first eligible changed 93/3,654, 90/3,514 and 93/3,577 times through 5 s, then 174/5,742, 169/5,522 and 177/5,621 cumulatively through 120 s. Stable membership alone leaves ordering unstable. The mixture was a pool control only.

## Cost and reproducibility

Overnight scoring (002660-sm231) used one GPU lane, one CPU thread and one history per batch. It took 10,814.985 s of the eight-hour cap including preparation, transfers, repeated stock scoring, interventions, pools and writes, excluding the offline readout. That is 3,959 distinct source reviews/s for the entire comparison. Synchronized evaluation alone, excluding input preparation and upload, took 534.87/537.21 s for prior/current controlled live (80,040/79,692 reviews/s), 537.37/535.98 s for the boundaries (79,668/79,875 reviews/s) and 539.89 s for current zero (79,296 reviews/s). The five mixture pool passes took 193.94 s versus 39.67 s for one current boundary pool pass. Native rounding, memory and latency remain unverified.

Both frozen Instant-only checkpoints used eight-bit weights and six-bit low-rank state (`w8+lr2.16.4q6x8`). The stock scorer recorded a clean reference checkout (7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090) on all rows. Both arms preserved repeated stock outputs bitwise and held true answer inputs fixed. Current stock matched the stored reference (1ca81061a0464d1a017a66f064ad712fd90f69d6) within 0.0002 per history on both heads. That reference gate uses all 30,479,310 stock labels before the matched warm-up restriction. The auxiliary ahead outputs there gave prior/current pooled LogLoss 0.485766/0.485764 and equal-history 0.486762/0.486761. This was an Instant experiment with no trained Curve comparison.

The local preflight hashes match the [launcher](launch.py), [prefix](prefix.py) and [scoring](score.py) files from the study registration (b7d788e78f24513598514c43f223e7f902a8dc91). The wrapper did not independently record its launch checkout and dirty state. The [readout](readout.py) ran separately after completion. The local aggregate SHA-256 is `fc3fb7e300dd4d77b744503731bab731938ff294040d9e06b77e07da650502c1`. No training, independent final test, native deployment or inference for other sizes. The separate timing supplement cannot change the primary verdict.
