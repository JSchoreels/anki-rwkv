# Small history at two clocks (SM238-SCREEN)

Jonathan approved this [reused public model-selection screen (D-1221-06)](../decisions/DECISIONS-full.md#d-1221-06---measure-trained-arms-first-you) on December 21. Earlier comparisons influenced the choice of models and histories. Results cannot establish independent confirmation, achieved retention or real deck workload.

## Frozen first comparison

Use the 723 distinct histories in the 23 original blocks of the [matched six-bit comparison (SM231)](https://github.com/JSchoreels/anki-rwkv/blob/24338d802a2cba46c38eb7ba777d5504719d170b/artifacts/small-model/sm231/design.md). The roster SHA-256 is `fb64b4d65a6d8e6870b829bbe48d012984de6252a138a9b596e88c74fe8aa201`. Verify against the original public roster, training exclusions and source counts before model access. Require every history in both arms. Never substitute histories or drop failed blocks. No sealed or campaign data.

Use the two filtered pass-two Instant-only masters, seed 2026, full grade weight, before any extra pass. Verify the training receipts and file bytes independently. Preserve the preset mask in queries and updates. Apply the training masks after feature construction. Use six-bit Small state (`w8+lr2.16.4q6x8`) in both arms. No tuning.

| Arm | Disabled columns | Master SHA-256 |
| --- | --- | --- |
| Small control (SM238-NONE) | 22, 24–29 | `b2e8212feda4d2048c4e1619524b2c007a117988fd79514badb41f3260986447` |
| Small history (SM238-HISTORY) | 22, 24–27 | `a00d25320b76cc91db8bbf51f26090ace87b23b7a8477a0cee592ec57360c0a6` |

## Two clocks, one outcome

Use the pinned [Small scorer](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090/scripts/small_model_heldout.py) and the historical recorded query convention for live loss. Separately reproduce the matched six-bit controlled comparison with the same 1,000-answer warm-up, neutral metadata and frozen prefix. Recompute all clock-dependent query features at the preceding answer from information available then. Compare controlled question time and previous answer on identical known-card events. Report overlap exclusions separately. Keep every real answer update, even after an excluded query. Verify unchanged live outputs across interventions. Preserve independent event, card, grade, mask and clock alignment before reduction. Stop on any ambiguity in the source join.

## Decision and cost

Apply the [matched quality gates](COMPARISONS.md#denominators-and-gates). Use 10,000 paired history resamples with seed 20261221 and two-sided 97.5% percentile intervals. Require at least 0.05% relative improvement in equal-history live binary LogLoss with upper bound below zero. Require pooled four-grade and conditional costs below +0.5% and +1% respectively on identical labeled Instant queries. Keep previous-answer loss and within-history AUC at least as good as control. Report pooled absolute bias and ten-bin calibration error at each clock. For this screen require neither to increase versus control. Report membership and common-card order separately at 82%, then 80% and 85%. Missing evidence prevents a positive decision. No change to the exploration stopping rule.

The earlier two-arm run took 180.26 GPU minutes. Allow **210 estimated GPU minutes and 300 maximum total** for both arms including setup and verification. Reserve one exclusive timed ticket after preflight. Budget up to 90 CPU minutes for scorer preparation and 45 for the paired readout. Verify the source, masks, inputs, independent label stream, stop handling and packet before dispatch. Stop on mismatch, nonfinite output, missing coverage, expired authority or timeout. Preserve partial evidence without a verdict. No automatic retry. Cost and admit later arms separately.
