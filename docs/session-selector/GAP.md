# Small gap at two clocks (SM238-GAP-SCREEN)

This is an exploratory comparison on the same **723 reused public histories** under [the measurement decision](../decisions/DECISIONS-full.md#d-1221-06---measure-trained-arms-first-you). It cannot earn exploration credit, establish independent validation, or justify deployment. The [first screen](RESULT.md) found a small history effect and large reset changes. The remaining two trained cells isolate the delay between the last answer and the next question.

## Frozen comparisons

Score only these two filtered pass-two masters, seed 2026, full grade weight, before an extra pass. Use the same six-bit Small state, query and update masks and [first protocol](SCREEN.md). Keep the preset disabled.

| Arm | Disabled columns | Master SHA-256 |
| --- | --- | --- |
| Gap alone (SM238-GAP) | 22, 25–29 | `479823ae87a5e181356c439c30a3de970b19b3dc1627b7c7affb808b5895c108` |
| Gap with history (SM238-BOTH) | 22, 25–27 | `f36747ba887932252713ec4f5d5c87f06a9538dbd4e822d19d6852fbab2a36db` |

Reuse the authenticated control and history files from the first screen (003041-sm238score). Require the same roster, order, original study days, card mapping, input and grade keys, labels, true updates, overlap flags, prefix cards and offsets. Check all four cells against the first manifest after masking gap. Verify all result hashes in filename order before reduction.

Compare gap against control, both against history, and both against gap. Compute the interaction as (both minus gap) minus (history minus control) in absolute loss units. Preserve the [matched denominators](COMPARISONS.md#denominators-and-gates), 10,000 joint history draws, seed 20261221 and two-sided 97.5% intervals. Use equal-history live binary LogLoss, at least 0.05% improvement with upper bound below zero, pooled four-grade and conditional costs below +0.5% and +1%, no worsening of previous-answer loss or AUC, and no increase in absolute bias or ten-bin calibration error at any clock against the corresponding reference. These limits are descriptive safeguards for secondary comparisons. No automatic follow-up.

## Clock and cost checks

At question time use log(1 + nonnegative seconds since the previous answer), centered at 0.5174 and divided by 1.6065. Check stock and controlled questions independently, including overlaps. At the previous answer the raw gap is zero. Keep historical updates unchanged. Use identical known cards after 1,000 answers and report overlap sensitivity. Repeat live outputs to check invariance. Advance the fixed pool query gap with each original delay from 0 to 600 seconds and separately 1,799 to 1,800 seconds, resetting position and lapse history at 1,800 seconds. Preserve the day and real prefix. Report membership and common-card order separately at 82%, then 80% and 85%.

The previous pair took 177.05 GPU minutes. Allow 90 CPU minutes for input preparation and admission including a single 60-minute input check. Only after successful verification and separate packet admission allow a single exclusive timed ticket estimated at 210 GPU minutes, 300 maximum total, then 45 CPU minutes for readout. Stop on drift, missing coverage, nonfinite output, expiry, pause or timeout. Preserve evidence. No retry, new training, extra histories, sealed data or release.
