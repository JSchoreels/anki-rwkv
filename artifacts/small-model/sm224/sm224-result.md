# Separate recall and grade gradients (SM224)

**NO GO.** Splitting the passing-logit gradient worsened both grade prediction and Instant recall. After the recall-only pass, conditional grade loss rose **0.6660%** and the fixed pair's Instant LogLoss rose **0.1219%** against the ordinary filtered arm. The split lost on 638 of 723 standard reference users. Stop this variant. No second seed, promotion, export, activation or exploration credit. Curve was off throughout.

The [registered design](design.md) fixed seed 2026 and a 20% grade weight for both Tiny Instant-Only arms. The split arm redistributed the passing-logit gradient equally across Hard, Good and Easy before restoring the conditional grade component. The forward objective and final recall-only pass were identical. The [aggregate readout](gpu/readout-sm224.json) calls ordinary and split `mix` and `split` before the extra pass, then `mixx` and `splitx`.

## Matched outcomes

All changes below are percentages of reference loss with paired 95% intervals. Positive values mean higher loss. Each absolute loss cell gives the review-weighted mean followed by the mean across users.

| Instant benchmark | Ordinary | Split | Split vs ordinary, % [95% CI] |
|---|---:|---:|---:|
| Standard REF before extra pass | 0.276850 / 0.269603 | 0.277453 / 0.270194 | +0.2177 [+0.1985, +0.2403] |
| Standard REF after extra pass | 0.276801 / 0.269505 | 0.277341 / 0.270017 | +0.1952 [+0.1763, +0.2164] |
| Decisive REF | 0.277987 / 0.268423 | 0.278528 / 0.268932 | +0.1948 [+0.1778, +0.2146] |
| Standard T24 | 0.277032 / 0.269703 | 0.277544 / 0.270193 | +0.1850 [+0.1664, +0.2057] |
| Standard T24 pair | 0.276918 / 0.269593 | 0.277255 / 0.269917 | +0.1219 [+0.1090, +0.1360] |

All four final changes exceeded zero and their upper limits exceeded the +0.02% protection threshold. The extra pass itself reduced standard REF Instant loss by 0.0176% [−0.0240, −0.0118] in the ordinary arm and 0.0401% [−0.0483, −0.0320] in the split arm.

| Standard REF grade loss | Ordinary | Split | Split vs ordinary, % [95% CI] |
|---|---:|---:|---:|
| Conditional before extra pass | 0.258497 / 0.281224 | 0.259831 / 0.282653 | +0.5163 [+0.4795, +0.5580] |
| Four-grade before extra pass | 0.535757 / 0.550125 | 0.537688 / 0.552137 | +0.3603 [+0.3421, +0.3788] |
| Conditional after extra pass | 0.259309 / 0.282087 | 0.261035 / 0.283812 | +0.6660 [+0.6220, +0.7147] |
| Four-grade after extra pass | 0.536512 / 0.550886 | 0.538770 / 0.553114 | +0.4210 [+0.4007, +0.4426] |

Conditional loss is the grade-given-pass contribution per labelled query, computed as four-grade cross-entropy minus binary query loss. It needed to fall by at least 0.05% with an upper bound below zero. Four-grade loss had to stay flat or fall. Both worsened before the extra pass and the gaps widened afterwards.

## Historical checks

The first four rows compare with next-family Tiny (SM217). Each needed at least 0.02% lower Instant loss with an upper bound below zero. The last two compare with stock Tiny (SM204) on standard REF using point limits. The ordinary control passed all six checks. The split failed all six.

| Check | Ordinary, % [95% CI] | Split, % [95% CI] |
|---|---:|---:|
| Standard REF Instant | −0.1400 [−0.1528, −0.1284] | +0.0549 [+0.0382, +0.0730] |
| Decisive REF Instant | −0.1366 [−0.1492, −0.1251] | +0.0580 [+0.0461, +0.0709] |
| Standard T24 Instant | −0.1423 [−0.1557, −0.1302] | +0.0424 [+0.0251, +0.0609] |
| Fixed T24 pair | −0.1045 [−0.1139, −0.0957] | +0.0172 [+0.0055, +0.0300] |
| Four-grade loss, limit +0.5% | +0.2826 [+0.2570, +0.3091] | +0.7048 [+0.6680, +0.7439] |
| Conditional loss, limit +1% | +0.7885 [+0.7362, +0.8503] | +1.4597 [+1.3710, +1.5611] |

Against the best prior same-size pair, Mixed-weight Tiny confirmation (SM223), the split pair changed by **+0.1209% [+0.1091, +0.1342]**. It missed the 0.05% gain required for exploration credit. The ordinary arm repeats the established recipe on filtered data. Its comparison with the older next-family pair gives no new credit or isolated estimate of the filtering effect.

## Coverage and verification

- The standard set supplied 723 of 723 eligible users from 732, with 30,479,310 benchmark decisions and 36,675,119 labelled queries. The decisive set supplied 761 of 761 eligible users from 765, with 37,996,005 decisions and 45,721,774 labelled queries. Counts matched per user. Eligible users were disjoint from the 8,000 training histories. These are existing comparison cohorts with repeated use. The sealed test was untouched.
- The unchanged session scorer used end-to-start queries, neighbour handling for deleted cards and one array-scoring lane. The reference codec (REF) was `w8+s8hx8` and the compact codec (T24) was `w8+lr2.16.4q8x8`. All pairs combined Instant-Only and the same next-family two-head Tiny (SM217) in logit space at 0.68 and 0.32. No weight search.
- Independent recomputation matched the [reporter](sm224_report.py) for all main effects and intervals. Each change uses 100 × (ratio of summed losses − 1), with 2,000 whole-user resamples in sorted user order, NumPy `default_rng(0)` and the 2.5th and 97.5th percentiles. Five models × 723 users had identical review order and labels across models. Maximum absolute dump-to-row LogLoss difference was below 0.0000005 against a 0.000002 tolerance.
- [Filtered GPU parity](gpu/check-parity-sm224.json) matched the original trainer with the switch off. The enabled hash changed and reproduced exactly on resume over 24,415 reviews. The [extra-pass and scoring smoke](gpu/check-gpu-sm224.json) reproduced both reference rows and dumps exactly.
- Both arms used the fixed training exclusion (DQ08), filtered revision `75299740cff05894ef42d7ad990666691efdd2da+dq08-v1`, matched session inputs and fresh preprocessing. The [lineage checks](sm224_check.py) verified the common padded start, fresh Muon state, actual pass-one master and optimizer hashes at pass two, and each extra pass's own input and output hashes. All four protocols matched regenerated row orders with second shuffle seed 2. Per-update seeds, offsets, learning rates, counts and label totals matched across arms. No interrupted training or scoring retry.

## Training and cost

Each arm used BF16 computation and FP32 master parameters on one GeForce RTX 5080. Each cool-down pass used one 32,768-review chunk per update at most, 581,442,724 reviews, 22,063 updates and 505,258,957 Instant labels. The schedule spanned both passes continuously. The unchanged recall-only pass used 500 then 5,000 user visits, a cap of 81,920 reviews each, two visits per update, 222,996,818 reviews, 2,750 updates and 186,745,172 Instant labels. Both models kept 185,825 parameters and 226,959 weight bytes.

| Stage | Ordinary seconds | Split seconds | Ordinary reviews/s | Split reviews/s | Peak MiB in each arm | GPU minutes ordinary / split |
|---|---:|---:|---:|---:|---:|---:|
| First pass | 8,882.92 | 8,878.17 | 65,456 | 65,491 | 4,130.2 | 148.315 / 148.308 |
| Second pass | 8,887.48 | 8,895.93 | 65,423 | 65,361 | 4,138.0 | 148.818 / 148.809 |
| Recall-only pass | 2,705.30 | 2,703.80 | 82,428 | 82,476 | 7,755 | 45.212 / 45.140 |
| All training | 20,475.70 | 20,477.90 | 67,684 | 67,677 | 7,755 | 342.345 / 342.257 |
| Standard REF scoring | — | — | — | — | — | 9.974 / 9.987 |
| Decisive REF scoring | — | — | — | — | — | 13.976 / 14.039 |
| Standard T24 scoring and capture | — | — | — | — | — | 13.389 / 13.435 |
| Pre-extra REF scoring | — | — | — | — | — | 9.946 / 9.861 |

Training rates use 1,385,882,266 raw presentations per arm divided by summed trainer seconds for the total. The 2.20-second gap on one run per arm supports no speed claim. GPU minutes use elapsed ticket time including startup, preparation and transfer within each step. The two shared proofs took 0.676 and 0.602 minutes. Including scoring and capture, 16 successful tickets used **780.488 of 1,000 minutes** against a 900-minute estimate. Launcher to final report took 13 h 01 min 24 s on 14 December 2026, 00:04:02–13:05:26 Brussels.

The launcher and registered files were clean at launch (28ab01eece92b9f5beae18512d7ba0a3be3d5256). The original trainer supplied the disabled-switch check (5bacb65424d4a5b2c7995c5e2138ad1836fb797c). All four cool-down runs recorded the clean switchable trainer (45be9f41f85a8895d8fee5b9969b89d0ecd6a34c). Extra passes and scoring recorded the clean session implementation (7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090). The reporter pins historical comparisons to next-family Tiny (d58f58a08b9f69fe5038256b47040399615c8f20), stock Tiny (d8dc7b5059e310cb003cb201e74a79163e924423) and Mixed-weight Tiny confirmation (d53c532f88f1822eee3ca47d1ac58976c3ea56a1).
