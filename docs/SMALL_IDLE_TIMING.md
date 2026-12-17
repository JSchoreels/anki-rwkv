# Idle refresh and timing (ISSUE40)

This diagnostic follows the final [matched six-bit Small comparison (SM231)](https://github.com/JSchoreels/anki-rwkv/blob/24338d802a2cba46c38eb7ba777d5504719d170b/artifacts/small-model/sm231/result.md). The primary verdict was fixed before this analysis. All 723 public histories and 30,476,751 outcomes matched the final receipt. Both input tables agreed on row identity, ratings and duration. The saved overlap flags and four loss totals also matched. No retraining, new scoring or tuning.

## What changes without an answer?

Holding every input except the session gap fixed lowered mean predicted recall by **3.178 percentage points** from zero to five seconds. These are 91,766 recently seen cards from fixed public prefixes, up to 128 per history. Each row sums over the same pools. The diagnostic uses inclusive float32 thresholds, while the registered primary screen used strict recall below 85%.

| Fixed target | Eligible at 0 s | Eligible at 5 s | Entered | Left | Pools changed | Empty to nonempty | First card changed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 80% | 14,256 | 19,508 | 5,369 | 117 | 473 | 55 of 262 initially empty | 78 of 459 nonempty at both times |
| 82% | 15,648 | 21,455 | 5,910 | 103 | 491 | 59 of 243 initially empty | 81 of 479 nonempty at both times |

The first card uses ascending raw recall with card-ID ties, followed by eligibility. Across all twelve offsets through 120 seconds, the 80% sweep produced a membership switch in 520 histories, a reversal in 282 and a reopening in 85. At 82% the counts were 530, 287 and 81. These counts describe the fixed pools. They cannot establish workload, outcomes for alternative cards or the behavior of session-aware Big (SM188) with dynamic targets in [the reported case (issue 40)](https://github.com/JSchoreels/anki/issues/40).

## What predicts a recorded answer?

Each percentage below is a relative change in pooled Instant LogLoss. Lower is better. The first contrast compares stock current Small (SM205) with prior Small (SM113). The second compares the controlled current model with its own query gap zeroed, all other recorded inputs held fixed. Neither comparison supplies a prospective forecast. Brackets give paired 95% history bootstrap intervals from 2,000 draws with seed 20261217.

Exactly 60-second durations accounted for **4.04% of outcomes and 27.65% of the total gap-only loss reduction**. The advantage persisted after removing these reviews and other questionable timings. A duration of 60 seconds alone cannot establish that a timer cap was applied. Selection, difficulty, device behavior and reconstructed timestamps can all influence these associations.

| Subset | Histories | Outcomes | Current vs prior (%) | Live vs zero gap (%) | Sum of gap loss differences |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 723 | 30,476,751 | -0.873 [-1.041, -0.725] | -1.065 [-1.296, -0.877] | -91,123.1 |
| Duration zero | 180 | 33,888 | -26.817 [-37.414, -14.822] | -29.101 [-39.814, -16.607] | -2,084.0 |
| Duration >0 and <60 s | 723 | 28,885,941 | -0.752 [-0.934, -0.592] | -0.771 [-1.004, -0.580] | -61,567.2 |
| Exactly 60 s | 700 | 1,230,911 | -2.904 [-3.414, -2.439] | -5.767 [-6.688, -4.941] | -25,196.3 |
| Over 60 s | 151 | 326,011 | -0.267 [-0.565, +0.022] | -1.783 [-2.407, -1.291] | -2,275.6 |
| Overlapping displays | 416 | 459,828 | +0.042 [-0.040, +0.126] | +0.000 [+0.000, +0.000] | +0.0 |
| Strict timing | 713 | 24,410,884 | -0.757 [-0.952, -0.592] | -0.781 [-1.060, -0.567] | -53,008.0 |
| Strict excluding round durations | 713 | 24,250,593 | -0.733 [-0.930, -0.570] | -0.728 [-0.996, -0.521] | -49,030.8 |
| Gap 3–10 s, shorter | 720 | 720,795 | -8.696 [-11.688, -6.212] | -11.338 [-15.170, -8.079] | -30,383.2 |
| Gap 3–10 s, longer | 705 | 125,255 | -2.440 [-3.247, -1.582] | -4.202 [-5.240, -3.144] | -1,954.6 |
| Gap 3–10 s, strict | 700 | 621,450 | -8.080 [-10.992, -5.795] | -10.857 [-14.915, -7.522] | -24,989.1 |
| Gap 0–0.5 s | 723 | 25,989,168 | -0.291 [-0.362, -0.239] | -0.001 [-0.001, -0.000] | -40.5 |
| Gap 0.5–3 s | 723 | 376,190 | -2.275 [-3.511, -1.117] | -3.735 [-5.261, -2.229] | -3,804.2 |
| Gap 3–5 s | 721 | 314,685 | -10.982 [-14.789, -7.669] | -13.832 [-18.199, -9.839] | -16,504.9 |
| Gap 5–10 s | 722 | 534,520 | -6.446 [-8.591, -4.570] | -8.775 [-11.829, -6.185] | -17,416.2 |
| Gap 10–30 s | 723 | 836,929 | -3.758 [-4.464, -3.150] | -6.008 [-7.374, -4.926] | -18,520.2 |
| Gap 30–60 s | 722 | 474,850 | -3.414 [-4.002, -2.844] | -6.045 [-7.081, -5.069] | -10,559.0 |
| Gap 60–300 s | 722 | 745,882 | -2.765 [-3.237, -2.326] | -5.672 [-6.627, -4.789] | -15,133.0 |
| Matched 3–10 s, shorter | 608 | 663,861 | -8.812 [-11.784, -6.025] | -11.516 [-15.584, -7.781] | -28,247.3 |
| Matched 3–10 s, longer | 608 | 123,524 | -2.444 [-3.295, -1.551] | -4.208 [-5.284, -3.119] | -1,930.3 |

Gap bins include the lower bound and exclude the upper bound. They omit overlaps and gaps at or above 300 seconds. Subsets overlap. Strict timing requires a positive duration under 60 seconds, no overlap and a display time off the whole second. The additional round-duration screen excludes exactly 10, 20, 30 and 45 seconds. Shorter and longer mean positive durations below 60 seconds and durations of at least 60 seconds, respectively. The matched rows require ten or more outcomes of each kind per history.

## Release implications

A fixed gap does not recover the accuracy of the observed live inputs. Keep the scheduling decision separate. Before drawing conclusions for Big, compare gap-only movement, advancing the other clocks with the gap fixed and normal clock advance out to five and ten minutes. Check the same cards, eligibility and rank across the deck browser and reviewer, with warm and cold caches and the reported dynamic target. No app, default or release changes follow from this diagnostic.

## Thursday readiness checks

**Hold a scheduling release.** These CPU checks use public build 125 source and synthetic inputs. They establish what needs to match before a native comparison can support a release.

### Big clock and rank checks (SM188-IDLE)

[Session inputs](https://github.com/JSchoreels/anki/blob/7b0f2dcd39e54594483816ebce10b86f70fbc268/rslib/src/rwkv/session_inputs.rs#L123-L171) use the latest answer for the gap, inclusive ten- and sixty-minute activity counts and a reset at 30 minutes. Holding the gap column fixed must still let the other clock features advance. At ten minutes the last answer still belongs to the ten-minute count. One millisecond later it leaves.

The [deck browser](https://github.com/JSchoreels/anki/blob/7b0f2dcd39e54594483816ebce10b86f70fbc268/rslib/src/decks/counts.rs#L75-L110) takes deck-count scores for the day. The [reviewer](https://github.com/JSchoreels/anki/blob/7b0f2dcd39e54594483816ebce10b86f70fbc268/rslib/src/scheduler/queue/builder/mod.rs#L295-L304) looks for deck-specific review scores first. They have [separate score stores](https://github.com/JSchoreels/anki/blob/7b0f2dcd39e54594483816ebce10b86f70fbc268/rslib/src/collection/rwkv_scores.rs#L657-L726). Ascending R uses [raw recall and card-ID ties](https://github.com/JSchoreels/anki/blob/7b0f2dcd39e54594483816ebce10b86f70fbc268/rslib/src/scheduler/queue/builder/gathering.rs#L131-L207). The [eligibility rule](https://github.com/JSchoreels/anki/blob/7b0f2dcd39e54594483816ebce10b86f70fbc268/rslib/src/scheduler/rwkv.rs#L973-L1028) uses a valid score-specific target or falls back to metadata. A due-step override and repeat-spacing checks can also affect eligibility. Preserve those guards and daily limits when comparing real queues.

The synthetic matrix exercised 360 cases. It crossed five-minute and four-hour histories, three clock treatments, four target fixtures and 15 offsets from zero through ten minutes. The treatments varied only the gap, advanced the other clocks with the gap held fixed, or advanced both. Targets included 80%, 82%, 85% and supplied per-card values. Separate fixtures checked a day transition, the ten-minute boundary and the 30-minute reset. The scores were fabricated. The dynamic target algorithm, actual model responses, cached versus full refresh, browser versus reviewer parity, and runtime still need a native test. Match card IDs, score timestamps and target sources before comparing counts and order.

### Frozen eligibility and order (SM230-ORDER)

On seven synthetic pools with zero to 128 cards, 336 refreshes across twelve delays, duplicate requests and restored snapshots preserved the complete expected order. There were 48 empty cases, 144 with fewer than ten eligible cards but at least one, and 144 with identical top tens. All 49 answer, day, session, model, target, spacing or candidate changes forced recomputation. Malformed, incomplete and duplicate-key snapshots were rejected. Float32 equality and adjacent values distinguished the strict 85% benchmark from inclusive application thresholds. Deliberately changing scores produced both reopening and rank-only changes. This policy test cannot show that the app currently invalidates snapshots correctly.

### Prior Small fallback cost (SM230-STATE)

Using prior Small (SM113) for scheduling alongside live current Small (SM205) would require an additional independent recurrent state. The [build 125 runtime](https://github.com/JSchoreels/anki/blob/7b0f2dcd39e54594483816ebce10b86f70fbc268/rslib/src/rwkv/runtime.rs#L1041-L1058) already handles a pair. It does not establish support for this additional path. The matched six-bit comparison supersedes the earlier mixed-precision pilot. Both checkpoint identities were verified against the release manifests.

The prior eight-bit weight file is 436,391 bytes. Synthetic framing assuming one note per card and a single deck, preset and user adds 44,251 shared bytes and 770, 1,106 or 1,778 bytes per card and note at rank one, two or four. At rank four the extra serialized state is 271,835 bytes for 128 cards, 1,822,251 for 1,000 and 17,824,251 for 10,000. A separate packed ID and float32 score list alone would add 1,536, 12,000 or 120,000 bytes for those pools, before maps, padding, scratch or caches. Each answer needs an additional update, with up to one additional query per candidate on a full refresh and another restore or history rebuild. These are storage and operation estimates. Actual resident memory, installed weight availability, native rounding and latency remain unresolved.

The [clock and snapshot fixtures](https://github.com/JSchoreels/anki-rwkv/blob/bf40393a3abb63667d654362c687393409423e02/artifacts/small-model/sm231/idle-contracts.py) and [separate scheduling head proposal](https://github.com/JSchoreels/anki-rwkv/blob/bf40393a3abb63667d654362c687393409423e02/artifacts/small-model/sm231/prospective.md) are available for inspection. Across 64 synthetic prefixes, the proposed interface isolated future fields. The candidate design would use 5,297 parameters. No training or native evaluation was performed.
