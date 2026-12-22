# Small session gap at two clocks (SM238)

**Keep the current models unchanged.** Adding the current gap to Small without sessions improved standard live Instant LogLoss by 0.6739% but increased previous-answer loss by 0.2821%. The same direction held with history and after removing overlapping timestamps. All three comparisons passed both grade checks. None passed all the [prespecified safeguards](GAP.md).

This is secondary screening on 723 reused public histories. The four six-bit arms were no session (SM238-NONE), history alone (SM238-HISTORY), gap alone (SM238-GAP) and both (SM238-BOTH). The [first pair](HANDOFF.md) supplied the unchanged controls. The two remaining arms used 176.50 GPU minutes. All 2,892 saved files matched their manifests, order and paired keys.

## Accuracy

Binary losses give each history equal weight. The controlled comparisons use identical known cards after 1,000 answers. The overlap sensitivity excludes 459,828 events. Grade costs pool all Instant labels. Conditional cost subtracts binary loss on those same labels from four-grade loss.

| Loss | Events | None | History | Gap | Both |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard live | 30,479,310 | 0.2703133 | 0.2702631 | 0.2684915 | 0.2685025 |
| Live after warm-up | 30,476,751 | 0.2703287 | 0.2702790 | 0.2685070 | 0.2685190 |
| Controlled question | 30,476,751 | 0.2721274 | 0.2720716 | 0.2702673 | 0.2702778 |
| Previous answer | 30,476,751 | 0.2729517 | 0.2729128 | 0.2737216 | 0.2736580 |
| Question without overlaps | 30,016,923 | 0.2719736 | 0.2719155 | 0.2700979 | 0.2701085 |
| Previous answer without overlaps | 30,016,923 | 0.2728150 | 0.2727741 | 0.2735963 | 0.2735319 |
| Four grades | 36,675,119 | 0.5349736 | 0.5348151 | 0.5310829 | 0.5310968 |
| Conditional | 36,675,119 | 0.2566470 | 0.2565361 | 0.2549414 | 0.2549472 |

Changes are relative percentages against the second arm in each column. Lower is better. Brackets give two-sided 97.5% paired intervals from 10,000 joint history draws with seed 20261221.

| Loss | Gap vs none | Both vs history | Both vs gap |
| --- | ---: | ---: | ---: |
| Standard live | −0.6739% [−0.7698, −0.5835] | −0.6514% [−0.7458, −0.5620] | +0.0041% [−0.0017, +0.0098] |
| Live after warm-up | −0.6739% [−0.7700, −0.5829] | −0.6512% [−0.7457, −0.5618] | +0.0045% [−0.0014, +0.0102] |
| Controlled question | −0.6836% [−0.7810, −0.5912] | −0.6593% [−0.7553, −0.5689] | +0.0039% [−0.0017, +0.0095] |
| Previous answer | +0.2821% [+0.2267, +0.3558] | +0.2731% [+0.2179, +0.3466] | −0.0232% [−0.0320, −0.0145] |
| Question without overlaps | −0.6896% [−0.7868, −0.5970] | −0.6645% [−0.7607, −0.5742] | +0.0039% [−0.0018, +0.0096] |
| Previous answer without overlaps | +0.2864% [+0.2298, +0.3609] | +0.2778% [+0.2212, +0.3527] | −0.0235% [−0.0324, −0.0148] |
| Four grades | −0.7273% [−0.8479, −0.6176] | −0.6953% [−0.8141, −0.5863] | +0.0026% [−0.0016, +0.0067] |
| Conditional | −0.6646% [−0.7829, −0.5611] | −0.6194% [−0.7366, −0.5184] | +0.0023% [−0.0030, +0.0075] |

Adding history to the gap failed to deliver the required 0.05% live gain. The interaction below is the change from adding history with gap minus the change from adding history without gap, in absolute binary LogLoss. The positive live interaction indicates less benefit from history when the gap was already available.

| Clock | Absolute loss interaction |
| --- | ---: |
| Standard live | +0.0000611 [+0.0000358, +0.0000868] |
| Live after warm-up | +0.0000617 [+0.0000364, +0.0000873] |
| Controlled question | +0.0000664 [+0.0000402, +0.0000936] |
| Previous answer | −0.0000247 [−0.0000538, +0.0000052] |
| Question without overlaps | +0.0000686 [+0.0000425, +0.0000963] |
| Previous answer without overlaps | −0.0000235 [−0.0000532, +0.0000062] |

## Calibration and ranking

Both comparisons that introduced gap worsened previous-answer absolute bias, ten-bin calibration error and mean within-history AUC. Adding history to gap worsened live and controlled calibration error and previous-answer AUC. The gap-only AUC difference against control includes zero. AUC uses histories with both outcomes, with half credit for ties.

| Clock | Model | Absolute bias | Ten-bin error | Mean AUC | Histories | Tied pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard live | None | 0.0017181 | 0.0017181 | 0.8446266 | 722 | 46,925 |
| Standard live | History | 0.0017193 | 0.0017193 | 0.8447804 | 722 | 45,217 |
| Standard live | Gap | 0.0007099 | 0.0007099 | 0.8478854 | 722 | 44,898 |
| Standard live | Both | 0.0003923 | 0.0007195 | 0.8476536 | 722 | 43,857 |
| Controlled question | None | 0.0017016 | 0.0017016 | 0.8410796 | 721 | 48,207 |
| Controlled question | History | 0.0018252 | 0.0018252 | 0.8413448 | 721 | 46,895 |
| Controlled question | Gap | 0.0006578 | 0.0006578 | 0.8443112 | 721 | 45,694 |
| Controlled question | Both | 0.0003817 | 0.0008275 | 0.8441245 | 721 | 45,545 |
| Previous answer | None | 0.0022058 | 0.0022058 | 0.8396410 | 721 | 48,680 |
| Previous answer | History | 0.0012982 | 0.0012982 | 0.8398721 | 721 | 47,121 |
| Previous answer | Gap | 0.0062734 | 0.0062965 | 0.8394517 | 721 | 50,565 |
| Previous answer | Both | 0.0051639 | 0.0051779 | 0.8392598 | 721 | 50,223 |

Absolute AUC changes use the same paired draws. Higher is better.

| Clock | Histories | Gap vs none | Both vs history | Both vs gap |
| --- | ---: | ---: | ---: | ---: |
| Previous answer | 721 | −0.0001893 [−0.0004992, +0.0002658] | −0.0006123 [−0.0009584, −0.0003712] | −0.0001919 [−0.0004918, −0.0000049] |
| Previous answer without overlaps | 720 | −0.0003179 [−0.0005382, +0.0000126] | −0.0005139 [−0.0007139, −0.0003479] | −0.0001379 [−0.0004133, +0.0000080] |

## Due counts and ascending recall

At 82%, idle counts changed in 537 pools for gap alone versus 257 without sessions. Adding history left 534 pools with a change. The 30-minute reset separately changed 319 counts for the combined arm and zero for gap alone.

The 723 fixed prefix pools contained 91,766 cards. Idle advances from zero through 600 seconds without answers. Reset compares 1,799 with 1,800 seconds. Study day stays fixed. Eligible cards have recall below target and sort by ascending recall with card ID breaking ties. Columns count pools with any change in count, membership, first choice, first among common eligible cards or order among those common cards. Reopened counts an empty-to-nonempty transition. Reversals count individual cards moving in both directions.

| Window | Target | Model | Count | Membership | First | Common first | Common order | Reopened | Reversals |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| idle | 82% | None | 257 | 260 | 60 | 47 | 304 | 11 | 54 |
| idle | 82% | History | 263 | 265 | 47 | 35 | 312 | 10 | 41 |
| idle | 82% | Gap | 537 | 537 | 234 | 162 | 472 | 81 | 3151 |
| idle | 82% | Both | 534 | 534 | 233 | 170 | 480 | 78 | 3114 |
| idle | 80% | None | 259 | 260 | 59 | 42 | 273 | 12 | 44 |
| idle | 80% | History | 247 | 247 | 48 | 31 | 290 | 11 | 32 |
| idle | 80% | Gap | 515 | 515 | 228 | 153 | 454 | 85 | 2820 |
| idle | 80% | Both | 514 | 514 | 223 | 158 | 460 | 80 | 2768 |
| idle | 85% | None | 296 | 299 | 73 | 52 | 342 | 14 | 60 |
| idle | 85% | History | 307 | 309 | 60 | 41 | 348 | 16 | 65 |
| idle | 85% | Gap | 562 | 562 | 238 | 183 | 504 | 76 | 3650 |
| idle | 85% | Both | 567 | 567 | 251 | 189 | 516 | 82 | 3742 |
| reset | 82% | None | 0 | 0 | 0 | 0 | 9 | 0 | 0 |
| reset | 82% | History | 401 | 414 | 111 | 78 | 393 | 21 | 0 |
| reset | 82% | Gap | 0 | 0 | 0 | 0 | 10 | 0 | 0 |
| reset | 82% | Both | 319 | 331 | 40 | 35 | 396 | 2 | 0 |
| reset | 80% | None | 1 | 1 | 0 | 0 | 7 | 0 | 0 |
| reset | 80% | History | 376 | 391 | 109 | 73 | 370 | 20 | 0 |
| reset | 80% | Gap | 0 | 0 | 0 | 0 | 10 | 0 | 0 |
| reset | 80% | Both | 293 | 301 | 40 | 35 | 379 | 3 | 0 |
| reset | 85% | None | 1 | 1 | 0 | 0 | 10 | 0 | 0 |
| reset | 85% | History | 438 | 447 | 113 | 86 | 428 | 20 | 0 |
| reset | 85% | Gap | 0 | 0 | 0 | 0 | 11 | 0 | 0 |
| reset | 85% | Both | 352 | 359 | 47 | 36 | 424 | 0 | 0 |

Only recorded events have observed outcomes. These results cannot establish causal effects, unobserved card outcomes, full-deck workload or retention. They confer no independent validation, exploration credit or release approval.
