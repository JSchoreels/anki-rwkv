# Small history at two clocks (SM238-SCREEN)

**Do not promote.** Position in the session and the share of recent failures helped slightly. The benefit fell short of the required 0.05% at question time. Live calibration worsened. At the 30-minute reset, the history model changed due counts in 401 of 723 fixed pools at 82% even though nobody answered.

The [frozen protocol](SCREEN.md) compared Small history (SM238-HISTORY) with Small without session inputs (SM238-NONE). Both used the same six-bit state, preset mask, filtered training and full grade weight. This is a model-selection screen on **723 reused public histories**. It provides no independent confirmation, counterfactual retention or full-deck workload estimate.

## Prediction accuracy

Lower LogLoss is better. Changes are relative to the control, with two-sided 97.5% paired percentile intervals from 10,000 resamples of histories, seed 20261221. Each history has equal weight.

| Query and sample | Control | History | Relative change | Interval |
| --- | ---: | ---: | ---: | ---: |
| Standard live question, primary | 0.27031326 | 0.27026307 | −0.01857% | −0.02638 to −0.01084% |
| Standard live after warm-up | 0.27032869 | 0.27027896 | −0.01840% | −0.02625 to −0.01061% |
| Controlled question | 0.27212742 | 0.27207156 | −0.02053% | −0.02916 to −0.01223% |
| Previous answer | 0.27295168 | 0.27291281 | −0.01424% | −0.02164 to −0.00702% |

The standard comparison covered 30,479,310 events. The 1,000-answer warm-up excluded 2,559 events across 24 histories. Controlled question and previous-answer scores used the same 30,476,751 known-card events, neutral metadata and true updates. Removing 459,828 cases where inferred show preceded the previous answer left 30,016,923 events. The controlled question change was −0.02135% [−0.03009%, −0.01303%] and previous-answer change was −0.01498% [−0.02254%, −0.00765%].

Absolute pooled bias and ten-bin expected calibration error coincided to the precision shown. Both had to stay flat or fall. AUC gives tied pairs half credit and excludes histories with a single outcome.

| Query | Absolute bias, control → history | Calibration error, control → history | Mean within-history AUC | Histories | Tied pairs, control → history |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard live | 0.0017181 → 0.0017193 | 0.0017181 → 0.0017193 | 0.844627 → 0.844780 | 722 | 46,925 → 45,217 |
| Controlled question | 0.0017016 → 0.0018252 | 0.0017016 → 0.0018252 | 0.841080 → 0.841345 | 721 | 48,207 → 46,895 |
| Previous answer | 0.0022058 → 0.0012982 | 0.0022058 → 0.0012982 | 0.839641 → 0.839872 | 721 | 48,680 → 47,121 |

Previous-answer AUC increased by 0.000231 [0.000005, 0.000747]. Without overlaps, the change was 0.000058 [−0.000004, 0.000130] across 720 histories.

Both grade limits passed. On 36,675,119 matched Instant labels per arm in one scoring pass, pooled four-grade cross-entropy fell from 0.534974 to 0.534815, −0.02962% [−0.03617%, −0.02376%]. Subtracting binary loss on those labels gave conditional cost 0.256647 to 0.256536, −0.04320% [−0.05403%, −0.03318%]. The respective limits were +0.5% and +1%.

## Queue stability

Each cell counts pools out of 723, control → history. The 91,766 candidate cards across these pools came from the prefix. Membership uses recall below target. Order uses increasing recall, breaking ties by card ID. First choice includes empty-queue changes. Common first compares only cards eligible at both consecutive offsets. Reopen means empty to nonempty. The idle sweep covers 0 to 600 seconds with the study day fixed. Reset compares 1,799 with 1,800 seconds separately.

| Window | Target | Count changed | Membership changed | First choice changed | Common first changed | Reopened |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Idle | 82% | 257 → 263 | 260 → 265 | 60 → 47 | 47 → 35 | 11 → 10 |
| Idle | 80% | 259 → 247 | 260 → 247 | 59 → 48 | 42 → 31 | 12 → 11 |
| Idle | 85% | 296 → 307 | 299 → 309 | 73 → 60 | 52 → 41 | 14 → 16 |
| Reset | 82% | 0 → 401 | 0 → 414 | 0 → 111 | 0 → 78 | 0 → 21 |
| Reset | 80% | 1 → 376 | 1 → 391 | 0 → 109 | 0 → 73 | 0 → 20 |
| Reset | 85% | 1 → 438 | 1 → 447 | 0 → 113 | 0 → 86 | 0 → 20 |

At 82%, idle membership reversed for 54 control cards and 41 history cards. At reset, any change in ordering among common cards occurred in 9 control pools and 393 history pools. Freezing both membership and rank would prevent changes on these fixed candidates by construction. Real timers and new answers are separate. Unchosen alternatives lack observed outcomes.

The [scoring and readout records](HANDOFF.md#small-scoring-and-paired-readout-sm238-result) cover the 177.05 GPU minutes and the corrected CPU checksum order. All 1,446 files matched. No inference was repeated after the reader stopped. Further comparisons require their own costed admission.
