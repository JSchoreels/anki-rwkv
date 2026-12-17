# Causal Small (SM232) results

17 December 2026. **Past Only failed the preregistered accuracy screen.** Keep live session prediction separate from scheduling. No Gap also lost most of the live gain. Neither warrants promotion. Freezing both the due set and its order solves motion in a fixed pool by construction. It cannot repair an inaccurate estimate.

## Evidence

[Design](design.md) and [operating record](HANDOFF.md). Matched training (002663) used four independent cool-downs of the same historical starting weights on filtered training inputs, 400 histories, 31,962,943 reviews, 27,918,994 labels and 1,189 updates per arm. Historical pretraining predates the exclusion. Paired scoring (002668) matched all 128 public histories across four blocks after 1,000 answers each. All 5,672,294 recorded outcomes matched across arms, including keys, labels, prefix pool IDs, overlap flags and non-session inputs. No missed history. Training took 76.2 minutes and scoring 65.7, each within 120 minutes. Weights were int8 with six-bit low-rank state. These are exploratory Instant-only pilots. No Curve inference, production checkpoint comparison or release decision follows from this sample.

## Accuracy and discrimination

Boundary uses the last completed answer and known candidate. Controlled live uses recorded question time, retaining the same prefix-safe identities, one note per card and a shared neutral deck and preset. Stock live uses the ordinary evaluation features. Its predictions were restored bitwise after each sweep. Only compare arms within a row type. True historical updates were unchanged. LogLoss, Brier, signed prediction bias and ten-bin calibration error pool events. AUC averages all 128 within-history rankings, with half credit for ties.

| Timing | Model | LogLoss | Equal-history loss | Bias | Calibration error | Brier | AUC | Tied pairs |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| boundary | No sessions | 0.2886230 | 0.2753260 | 0.0024559 | 0.0026115 | 0.0892498 | 0.8303075 | 10,813 |
| boundary | Six session inputs | 0.2889088 | 0.2756509 | 0.0043254 | 0.0043742 | 0.0893255 | 0.8300052 | 10,777 |
| boundary | Past Only | 0.2886315 | 0.2753301 | 0.0028133 | 0.0028432 | 0.0892511 | 0.8302827 | 10,847 |
| boundary | No Gap | 0.2886219 | 0.2753411 | 0.0023154 | 0.0025171 | 0.0892469 | 0.8303495 | 10,876 |
| live | No sessions | 0.2881809 | 0.2744863 | 0.0020044 | 0.0022389 | 0.0891407 | 0.8318238 | 10,739 |
| live | Six session inputs | 0.2875715 | 0.2739062 | 0.0010848 | 0.0016726 | 0.0889759 | 0.8329862 | 10,560 |
| live | Past Only | 0.2881893 | 0.2744867 | 0.0023696 | 0.0024390 | 0.0891419 | 0.8318071 | 10,936 |
| live | No Gap | 0.2881654 | 0.2744767 | 0.0018573 | 0.0022009 | 0.0891345 | 0.8319046 | 10,779 |
| stock | No sessions | 0.2865589 | 0.2731066 | 0.0024832 | 0.0025198 | 0.0887290 | 0.8346577 | 10,310 |
| stock | Six session inputs | 0.2859690 | 0.2725768 | 0.0018112 | 0.0018330 | 0.0885675 | 0.8357343 | 10,064 |
| stock | Past Only | 0.2865703 | 0.2731112 | 0.0028723 | 0.0028861 | 0.0887325 | 0.8346627 | 10,354 |
| stock | No Gap | 0.2865368 | 0.2730869 | 0.0023549 | 0.0023998 | 0.0887206 | 0.8347376 | 10,441 |


Paired LogLoss differences subtract the matched no-session control. Negative favors the candidate. The intervals use 10,000 paired history bootstrap draws, seed 20261217.

| Timing | Model | Pooled difference [95%] | Equal-history difference [95%] | Histories improved |
|---|---|---:|---:|---:|
| boundary | Six session inputs | +0.0002859 [+0.0002065, +0.0003836] | +0.0003249 [+0.0002492, +0.0004066] | 28 |
| boundary | Past Only | +0.0000086 [-0.0000051, +0.0000223] | +0.0000041 [-0.0000148, +0.0000233] | 61 |
| boundary | No Gap | -0.0000011 [-0.0000287, +0.0000277] | +0.0000151 [-0.0000043, +0.0000351] | 66 |
| live | Six session inputs | -0.0006094 [-0.0008411, -0.0003998] | -0.0005802 [-0.0007868, -0.0003958] | 89 |
| live | Past Only | +0.0000085 [-0.0000053, +0.0000222] | +0.0000004 [-0.0000176, +0.0000186] | 65 |
| live | No Gap | -0.0000155 [-0.0000429, +0.0000134] | -0.0000096 [-0.0000287, +0.0000101] | 77 |
| stock | Six session inputs | -0.0005899 [-0.0008211, -0.0003780] | -0.0005298 [-0.0007343, -0.0003494] | 94 |
| stock | Past Only | +0.0000114 [-0.0000031, +0.0000272] | +0.0000046 [-0.0000133, +0.0000224] | 67 |
| stock | No Gap | -0.0000221 [-0.0000550, +0.0000088] | -0.0000198 [-0.0000417, +0.0000021] | 79 |

Past Only cleared both 0.005 calibration tolerances but missed the primary requirement of an upper interval below zero. Its boundary gain was −1.4% of the controlled live improvement of Six. No Gap retained 0.18%, indistinguishable from no gain. Six itself reversed 46.9% of that live gain at the boundary. Against Six at controlled live time, Past Only lost 0.0006179 [0.0004099, 0.0008468] and No Gap lost 0.0005939 [0.0003932, 0.0008156]. A stable alternative still needs accurate prospective estimates.

## Ascending retrievability with no new answers

Each prefix supplied up to 128 distinct recent cards. The 14 offsets in seconds were 0, 0.2, 0.5, 1, 2, 2.5, 3, 5, 10, 30, 60, 120, 300 and 600. Fixed inclusive thresholds, raw ascending probability and card-ID ties. Each row accumulates successive transitions through its endpoint. Count changes and first-card changes count histories. Range shows median, 90th percentile and maximum within-history count span. Crossings count membership flips, reversals count extra flips beyond each distinct changed card. Reopens count empty-to-nonempty transitions. First-card comparisons require both sets nonempty. Common first counts transitions restricted to shared cards. Top ten shows mean shared entries among eligible lists, then among common cards, requiring ten on both sides. Inversions are measured only on common pairs.

| Model | Target | Seconds | Count changes | Range | Crossings | Reversals | Reopens | First changed | Common first | Top ten | Inversions / pairs |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|---:|
| No sessions | 80% | 5 | 10 | 0/0/2 | 12 | 0 | 0 | 0 | 0 | 9.997/9.997 | 196 / 565901 |
| Six session inputs | 80% | 5 | 65 | 1/4/14 | 212 | 0 | 4 | 5 | 5 | 9.938/9.938 | 2272 / 587632 |
| Past Only | 80% | 5 | 11 | 0/0/2 | 12 | 0 | 1 | 1 | 1 | 9.995/9.997 | 178 / 564157 |
| No Gap | 80% | 5 | 11 | 0/0/2 | 14 | 1 | 0 | 0 | 0 | 9.989/9.989 | 237 / 570486 |
| No sessions | 80% | 120 | 29 | 0/1/4 | 60 | 9 | 3 | 4 | 4 | 9.965/9.965 | 963 / 889402 |
| Six session inputs | 80% | 120 | 83 | 2/10.3/33 | 614 | 14 | 12 | 18 | 19 | 9.866/9.866 | 6502 / 962943 |
| Past Only | 80% | 120 | 30 | 0/1/4 | 59 | 6 | 2 | 4 | 4 | 9.968/9.972 | 949 / 886744 |
| No Gap | 80% | 120 | 29 | 0/1/4 | 61 | 9 | 2 | 4 | 5 | 9.958/9.960 | 1057 / 897059 |
| No sessions | 80% | 600 | 41 | 0/2/10 | 119 | 10 | 3 | 6 | 7 | 9.949/9.951 | 1867 / 1051910 |
| Six session inputs | 80% | 600 | 84 | 2.5/14.3/37 | 788 | 62 | 12 | 25 | 29 | 9.852/9.853 | 9098 / 1169279 |
| Past Only | 80% | 600 | 42 | 0/2/12 | 123 | 10 | 2 | 6 | 7 | 9.954/9.958 | 1901 / 1048738 |
| No Gap | 80% | 600 | 51 | 0/2/10 | 146 | 13 | 2 | 8 | 9 | 9.947/9.950 | 2245 / 1060365 |
| No sessions | 82% | 5 | 10 | 0/0/1 | 10 | 0 | 1 | 0 | 0 | 9.995/9.995 | 221 / 637679 |
| Six session inputs | 82% | 5 | 67 | 1/5/16 | 233 | 0 | 7 | 5 | 5 | 9.935/9.938 | 2582 / 663850 |
| Past Only | 82% | 5 | 5 | 0/0/1 | 5 | 0 | 0 | 1 | 1 | 9.995/9.995 | 224 / 636850 |
| No Gap | 82% | 5 | 7 | 0/0/1 | 7 | 0 | 1 | 0 | 0 | 9.989/9.989 | 281 / 642354 |
| No sessions | 82% | 120 | 33 | 0/1/4 | 65 | 9 | 1 | 6 | 5 | 9.961/9.962 | 1136 / 1002382 |
| Six session inputs | 82% | 120 | 83 | 2/13/29 | 636 | 14 | 11 | 19 | 20 | 9.868/9.870 | 7406 / 1085533 |
| Past Only | 82% | 120 | 30 | 0/1/6 | 62 | 9 | 1 | 5 | 5 | 9.967/9.967 | 1124 / 1000590 |
| No Gap | 82% | 120 | 33 | 0/1/7 | 69 | 10 | 1 | 6 | 8 | 9.958/9.960 | 1235 / 1009219 |
| No sessions | 82% | 600 | 43 | 0/2/10 | 119 | 11 | 1 | 9 | 9 | 9.945/9.948 | 2199 / 1186523 |
| Six session inputs | 82% | 600 | 83 | 2/15.3/32 | 832 | 71 | 11 | 26 | 30 | 9.851/9.854 | 10361 / 1316109 |
| Past Only | 82% | 600 | 43 | 0/2/11 | 116 | 11 | 1 | 8 | 9 | 9.952/9.954 | 2231 / 1183837 |
| No Gap | 82% | 600 | 55 | 0/3/10 | 154 | 13 | 1 | 11 | 12 | 9.946/9.950 | 2613 / 1194108 |
| No sessions | 85% | 5 | 10 | 0/0/2 | 11 | 0 | 1 | 0 | 0 | 9.993/9.993 | 309 / 762877 |
| Six session inputs | 85% | 5 | 70 | 1/6/11 | 243 | 0 | 3 | 6 | 6 | 9.931/9.936 | 3028 / 788354 |
| Past Only | 85% | 5 | 14 | 0/1/2 | 15 | 0 | 1 | 1 | 1 | 9.993/9.993 | 275 / 761462 |
| No Gap | 85% | 5 | 16 | 0/1/1 | 16 | 0 | 1 | 0 | 0 | 9.988/9.988 | 340 / 761723 |
| No sessions | 85% | 120 | 38 | 0/1/6 | 72 | 4 | 2 | 6 | 7 | 9.960/9.962 | 1458 / 1199224 |
| Six session inputs | 85% | 120 | 95 | 2/15.3/30 | 713 | 13 | 5 | 21 | 22 | 9.864/9.873 | 8817 / 1285963 |
| Past Only | 85% | 120 | 40 | 0/1/7 | 77 | 7 | 2 | 5 | 5 | 9.967/9.967 | 1437 / 1196671 |
| No Gap | 85% | 120 | 42 | 0/1/6 | 83 | 4 | 1 | 6 | 8 | 9.958/9.958 | 1561 / 1196799 |
| No sessions | 85% | 600 | 55 | 0/3/9 | 149 | 13 | 2 | 9 | 11 | 9.945/9.946 | 2745 / 1419050 |
| Six session inputs | 85% | 600 | 99 | 3/18.3/33 | 955 | 84 | 6 | 28 | 33 | 9.849/9.857 | 12387 / 1558977 |
| Past Only | 85% | 600 | 56 | 0/2/10 | 143 | 12 | 2 | 8 | 9 | 9.950/9.952 | 2767 / 1416303 |
| No Gap | 85% | 600 | 63 | 0/3/9 | 190 | 11 | 1 | 11 | 13 | 9.945/9.946 | 3219 / 1416471 |

Anchoring both membership and rank produced zero changes on every tested threshold and horizon. With moving scores even Past Only and no sessions changed counts in 43 histories at 82% over ten minutes. Non-session elapsed clocks continued advancing. Moving from live to boundary also changed the day-related fields on 50,842 query rows, and elapsed-time fields on millions. These counts include all post-warmup query rows, beyond the scored labels. No Gap retains five reconstructed session fields. The idle sweep held the review day fixed. It cannot establish rollover behavior, actual workload, unobserved alternative outcomes, or native browser and reviewer parity.

## Runtime

Synchronized evaluation seconds summed over histories. Pool totals span all offsets with prefix replay. These are descriptive GPU costs, unsuitable as app latency estimates.

| Model | Controlled live | Boundary | Pool |
|---|---:|---:|---:|
| No sessions | 97.63 | 97.56 | 94.73 |
| Six session inputs | 97.44 | 97.22 | 93.79 |
| Past Only | 99.54 | 99.32 | 95.29 |
| No Gap | 98.02 | 97.94 | 95.22 |
