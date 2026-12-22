# Tiny session history at two clocks (SM239)

**Keep the current models unchanged.** Session history reduced standard live Instant LogLoss by 0.03210%. The interval excluded zero but fell short of the [required 0.05% improvement](TINY.md). Absolute bias and ten-bin calibration error increased at all three clocks. At the 30-minute reset, the 82% due count changed in 387 of 723 pools with history and none with the control.

The [matched pass-two models](../FACTORY_SESSION_RESERVE.md) were Tiny without sessions (SM239-NONE) and Tiny with session position and the recent Again fraction (SM239-HISTORY). Both masked the current gap and used eight-bit state (`w8+lr2.16.4q8x8`). The [paired screen](TINY-COST.md) reused 723 public histories. All 1,446 prediction files matched the manifest, with identical event keys, grades, overlap flags, cards and delay grids across arms. The replay kept query positions and true updates fixed and checked answered heads and repeated live predictions.

## Accuracy

Binary LogLoss weights histories equally. After 1,000 answers the matched live, controlled question and previous-answer comparisons use the same known cards. Removing 459,828 overlapping events preserved the direction of all three effects. Grade costs pool all Instant labels. Conditional cost subtracts binary loss on those labels from four-grade cross-entropy. Both passed their strict limits of less than +0.5% and +1%, respectively.

Changes compare history with control. Brackets give two-sided 97.5% percentile intervals from 10,000 paired history draws with seed 20261221. Lower loss is better.

| Loss | Events | Control | History | Relative change |
| --- | ---: | ---: | ---: | ---: |
| Standard live | 30,479,310 | 0.2720391 | 0.2719518 | −0.03210% [−0.04060, −0.02407] |
| Live after warm-up | 30,476,751 | 0.2720561 | 0.2719700 | −0.03164% [−0.04023, −0.02350] |
| Live after warm-up, no overlaps | 30,016,923 | 0.2719015 | 0.2718165 | −0.03126% [−0.03980, −0.02316] |
| Controlled question | 30,476,751 | 0.2734290 | 0.2733616 | −0.02462% [−0.03336, −0.01634] |
| Question, no overlaps | 30,016,923 | 0.2732692 | 0.2732023 | −0.02448% [−0.03321, −0.01613] |
| Previous answer | 30,476,751 | 0.2742090 | 0.2741874 | −0.00787% [−0.01499, −0.00077] |
| Previous answer, no overlaps | 30,016,923 | 0.2740640 | 0.2740429 | −0.00768% [−0.01487, −0.00057] |
| Four grades | 36,675,119 | 0.5390933 | 0.5388963 | −0.03655% [−0.04369, −0.03015] |
| Conditional | 36,675,119 | 0.2590399 | 0.2589074 | −0.05116% [−0.06037, −0.04257] |

## Calibration and ranking

Each cell below gives control / history. Pooled absolute bias and ten-bin error both had to stay level or fall at standard live, controlled question and previous answer. All six checks failed. Ties count remembered–forgotten pairs with equal scores within a history.

| Clock | Absolute bias | Ten-bin error | Tied pairs |
| --- | ---: | ---: | ---: |
| Standard live | 0.0004438 / 0.0010059 | 0.0006132 / 0.0015001 | 46,843 / 47,115 |
| Live after warm-up | 0.0004435 / 0.0010056 | 0.0006128 / 0.0014997 | 46,843 / 47,115 |
| Live after warm-up, no overlaps | 0.0004303 / 0.0009991 | 0.0006145 / 0.0015105 | 45,877 / 46,185 |
| Controlled question | 0.0000171 / 0.0007171 | 0.0008711 / 0.0014783 | 47,937 / 48,264 |
| Question, no overlaps | 0.0000419 / 0.0007035 | 0.0008978 / 0.0014997 | 46,949 / 47,314 |
| Previous answer | 0.0004772 / 0.0012204 | 0.0006513 / 0.0013219 | 48,142 / 48,896 |
| Previous answer, no overlaps | 0.0004639 / 0.0012183 | 0.0006473 / 0.0013381 | 47,139 / 47,883 |

Previous-answer loss and AUC both passed the no-regression checks on point estimates. The AUC interval includes zero, so a ranking improvement at that clock remains uncertain. AUC averages histories with both outcomes, giving ties half credit. Higher is better. Changes are absolute and use the same paired draws.

| Clock | Histories | Control AUC | History AUC | Change |
| --- | ---: | ---: | ---: | ---: |
| Standard live | 722 | 0.8423276 | 0.8424930 | +0.0001653 [+0.0000864, +0.0002438] |
| Live after warm-up | 721 | 0.8421166 | 0.8422822 | +0.0001656 [+0.0000881, +0.0002437] |
| Live after warm-up, no overlaps | 720 | 0.8420704 | 0.8422386 | +0.0001682 [+0.0000905, +0.0002456] |
| Controlled question | 721 | 0.8396203 | 0.8397504 | +0.0001301 [+0.0000461, +0.0002278] |
| Question, no overlaps | 720 | 0.8396068 | 0.8397103 | +0.0001035 [+0.0000344, +0.0001737] |
| Previous answer | 721 | 0.8383037 | 0.8383982 | +0.0000946 [−0.0000052, +0.0002236] |
| Previous answer, no overlaps | 720 | 0.8382600 | 0.8383172 | +0.0000573 [−0.0000191, +0.0001479] |

## Due counts and ascending recall

At 82%, history changed counts in slightly fewer pools during ten idle minutes, yet 13 pools reopened versus 11 for control. At the reset, history changed the first choice in 101 pools. In 71 pools the first card changed even among cards that remained eligible.

The 723 fixed prefix pools contained 91,766 cards. Idle covers 14 offsets from zero through 600 seconds without answers. Reset compares 1,799 with 1,800 seconds separately. Study day stays fixed. Cards with recall below target sort by ascending recall, then card ID.

Cells give control / history. The first seven measures count pools with at least one change. Common first, common order and top ten compare cards eligible at both adjacent offsets. Top ten counts changes in the set when at least ten such cards existed. Reopened counts an empty-to-nonempty transition. The final three columns total distinct cards crossing the threshold, cards crossing both ways and the sum of each pool’s maximum minus minimum count. A single reset step cannot show a reversal.

| Window | Target | Count | Members | First | Common first | Common order | Top ten | Reopened | Cards crossing | Reversals | Sum of ranges |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| idle | 82% | 225 / 221 | 227 / 222 | 50 / 45 | 37 / 33 | 294 / 291 | 105 / 109 | 11 / 13 | 601 / 571 | 24 / 16 | 546 / 515 |
| idle | 80% | 214 / 209 | 214 / 210 | 48 / 42 | 35 / 29 | 265 / 264 | 98 / 99 | 13 / 13 | 579 / 535 | 22 / 17 | 539 / 495 |
| idle | 85% | 258 / 241 | 259 / 245 | 55 / 46 | 45 / 37 | 335 / 327 | 123 / 121 | 9 / 7 | 727 / 697 | 27 / 22 | 648 / 614 |
| reset | 82% | 0 / 387 | 0 / 403 | 0 / 101 | 0 / 71 | 11 / 388 | 0 / 180 | 0 / 21 | 0 / 2,300 | 0 / 0 | 0 / 2,116 |
| reset | 80% | 0 / 351 | 0 / 368 | 0 / 94 | 0 / 66 | 11 / 366 | 0 / 164 | 0 / 17 | 0 / 2,122 | 0 / 0 | 0 / 1,910 |
| reset | 85% | 0 / 409 | 0 / 425 | 0 / 108 | 0 / 77 | 13 / 415 | 0 / 196 | 0 / 19 | 0 / 2,745 | 0 / 0 | 0 / 2,541 |

Only recorded reviews have observed outcomes. These fixed pools cannot establish outcomes for alternative choices, full-deck workload or achieved retention. This model-selection screen gives no independent validation, exploration credit or release approval. Curve was outside scope.

Paired scoring (003068) used 106.1 GPU minutes against a 300-minute cap. The ordered readout (003069) took 55.4 CPU seconds. Both arms used the clean [pinned scorer revision](https://github.com/JSchoreels/anki-rwkv/commit/7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090). Aggregate receipt SHA-256 `62c496a0e05d3cda72e6f51e54eb177b4065a9ab664cb27a16b7edaee376c824`.
