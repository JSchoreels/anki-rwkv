# Matched comparisons for session inputs (SESSION-SCOPE)

The [reused public screen (D-1221-06)](SCREEN.md) now takes priority. For that screen the frozen 723 histories replace the unused development cohort and historical roster exclusions below. Preserve all label, exposure, timing, verification and quality requirements. The original independent design below remains separate. Never select precision, cohort or contrasts after seeing scores.

## Checkpoints and contrasts

Use the end of the second filtered pass, before any extra training, at full grade weight. Authenticate each checkpoint against a successful ticket, both pass receipts and the approved [feature mask](../session-mask/HANDOFF.md). All references are the same size as the candidate. Keep Instant separate from Curve and from blends.

| Endpoint | Matched reference | Role |
| --- | --- | --- |
| Small control (SM238-NONE) | None | Baseline with all six session columns off |
| Small history (SM238-HISTORY) | Small control (SM238-NONE) | Primary history effect without gap |
| Small gap (SM238-GAP) | Small control (SM238-NONE) | Secondary gap effect without history |
| Small gap and history (SM238-BOTH) | Small history (SM238-HISTORY) and Small gap (SM238-GAP) | Secondary gap effect with history and history effect with gap |
| Tiny control (SM239-NONE) | None | Matched Tiny baseline |
| Tiny history (SM239-HISTORY) | Tiny control (SM239-NONE) | Primary history effect without gap |
| Full-input Small (SM234-STOCK) | Small gap and history (SM238-BOTH) | Descriptive effect of the remaining clocks |
| Full-input Tiny (SM226-STOCK) | Tiny history (SM239-HISTORY) | Descriptive effect of gap and remaining clocks together |

The two archived endpoint digests match the control pins in the [training launcher](../../scripts/factory_live_train.py). They cannot replace either no-session control. Require matched evidence before quoting even descriptive differences. Use the same four Small cells for the interaction, calculated as the history effect with the gap minus the history effect without it in absolute loss units.

## Denominators and gates

- **Live recall.** Compare actual question-time Instant predictions on the same eligible review keys, with identical deleted-card handling and show-time query intervals. Average binary LogLoss within each history and give every included history equal weight. Report 100 × (candidate mean − reference mean) / reference mean. Resample histories jointly across cells. For each primary contrast require a change of −0.05% or better and an upper two-sided 97.5% paired limit below zero. Keep secondary contrasts exploratory.
- **Grade costs.** Use the same-size no-session reference for each primary history comparison. Preserve [the previous pooled calculation](https://github.com/JSchoreels/anki-rwkv/blob/164ceed2/artifacts/small-model/sm226/sm226_report.py#L126-L140) on independently matched labeled Instant queries. Sum four-grade cross-entropy over labels. For the conditional component subtract summed binary loss on precisely those labels. Divide each change by the corresponding positive reference sum. Require increases below 0.5% and 1% respectively. Disclose total labels and passes. Benchmark coverage alone cannot establish this denominator.
- **Scheduling.** Re-query at the preceding answer on the same known cards with true updates intact. Compare each history arm to its no-session control at this endpoint. Require no increase in mean binary loss or decrease in equal-history within-user AUC. Give tied pairs half credit and disclose single-class exclusions. Report membership and common-card order separately at 82%, then 80% and 85%, including reset and timer effects. Keep fixed membership and rank as a separate policy. No counterfactual retention or workload inference.
- **Calibration.** Report pooled absolute bias and ten-bin expected calibration error on the matched rows at each endpoint. Freeze the permitted deterioration and applicable reference before scoring. The earlier pilot's 0.005 tolerance alone does not establish a full-pass rule.

## Required evidence

1. Authenticate the development roster, ordered event keys, [Instant label mask](HANDOFF.md), grades and benchmark intersection independently of candidate outputs. Reject missing or duplicated identities and unequal coverage. Retain the query-level evidence before dictionary reduction.
2. Freeze the format for each endpoint. The historical reference is `w8+s8hx8`. Low-rank Small uses `w8+lr2.16.4q6x8` and low-rank Tiny uses `w8+lr2.16.4q8x8`. Do not mix formats between arms or infer a low-rank result from a reference export. Bind the actual mask, state format, scorer revision and result files to the scoring packet.
3. Require completed authenticated training, the precision and calibration decisions, an agreed paired resampling protocol, and separate scoring admission. The synthetic checks verify calculations only. No validation expansion, scheduling change or release follows.

## Development eligibility (SESSION-ROSTER)

**Hold scoring.** The current [session protocol](../FACTORY_SESSION_RESERVE.md) specifies public development only. It does not bind an exact split revision, membership list, subset size or ordered digest to these six arms. The historical [default](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090/scripts/small_model_heldout.py) filters a screen tier before sorting by history length and ID and interleaving ten contiguous deciles. [Other pools](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090/scripts/eval_pools.py) use distinct split rules. Neither the default nor a past set of successful scores authorizes membership.

Before admission, bind the applicable public development split and exclusions, ordered identities and history counts, rule for missing coverage, subset size and authenticated digest independently of all model outputs. Reject protected overlaps, duplicate identities and missing counts. Compare both arms against the same manifest. Keep historical evaluation, campaign and final-test pools outside this work. The [synthetic ordering check](../../scripts/check_session_roster.py) reproduced ties and uneven deciles across reversed inputs, checked a subset and rejected five invalid rosters. No real roster was opened.

## Matched scheduling eligibility (SESSION-ENDPOINTS)

The [synthetic inclusion check](../../scripts/check_session_endpoints.py) freezes known cards and their last completed review before reading each next event. Only afterwards join that observed event, separately from the candidate pool. Require an Instant label and benchmark membership. Exclude an unavailable show or one preceding the most recent completed answer. Preserve input order for ties. True updates survive every exclusion. Require identical event order, predecessor, substitution flags and inclusion across arms in addition to the grade checks.

Eight invented events yielded two matched endpoints, two new cards, one overlap, one masked query, one outside the benchmark and one unknown show. The substituted match retained its original identity. Historical [neighbour handling](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090/scripts/sm71_leak.py) can replace deck and preset from export metadata. It cannot establish that the substitute was known at decision time. Report that stratum separately and require authenticated metadata for any causal claim. This check grants no roster or scoring permission.

## Effective state formats (SESSION-CODEC)

Source trace at [the historical scorer](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090/scripts/small_model_heldout.py#L370-L398). The eager GPU path installs [scoring hooks](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090/scripts/state_vq.py#L968-L1030) before [configuring the requested variant](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090/scripts/small_model_heldout.py#L725-L768). Card and note slots are 0 and 2. The [mixer](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090/expertium/model/rwkv_model.py#L420-L466) dispatches through the active slot. Stored shifts use the configured quantizer when a previous review is selected. Fused shift prevents hook installation.

| Format | Effective eager state path | Prospective coverage |
| --- | --- | --- |
| Reference (w8+s8hx8) | Integer codec, long recurrence, eight-bit state rows and shifts with half-precision scales | Requires a separately pinned boundary adapter |
| Small six-bit (w8+lr2.16.4q6x8) | Low-rank loop, factor limit 31 and eight-bit shifts | [Small paired scorer](https://github.com/JSchoreels/anki-rwkv/blob/bf40393a/artifacts/small-model/sm231/score.py) changes query inputs within the same evaluation route |
| Tiny eight-bit factors (w8+lr2.16.4q8x8) | Same tier logic, factor limit 127 and eight-bit shifts | The paired Small entry point pins the six-bit variant and cannot establish Tiny coverage |

The [tier selector](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090/scripts/state_lowrank.py#L346-L352) selects rank two at writes 1–15 and rank four from 16. The [loop](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090/scripts/state_lowrank.py#L453-L475) emits the update before reconstruction and only stores non-skipped rows. No format selected. Require actual mask and slot evidence for both endpoints and a separately verified route for the current arms. No model or scoring run.

## Recall before clipping (SESSION-RECALL)

The [historical Instant head](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090/expertium/model/variant_model.py#L548-L550) computes one minus the Again probability and clamps it before exposing p_imm. The original four probabilities remain in p_imm_all. The [collector](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090/scripts/heldout_fast_metrics.py#L56-L66) keeps the clamped value. Casting that result to double cannot restore lost distinctions. The [build 126 Instant engine](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/rslib/src/rwkv/engine.rs#L4668-L4674) uses one minus the Again probability at the head. This source comparison makes no claim about later policy transformations.

The [separate FP32 stream](../../scripts/session_recall.py) binds the Again probability, pre-clamp recall and reported recall to independently ordered event identities for each endpoint. Keep historical metrics on their original scale. For a raw-recall analysis, preserve the pre-clamp score and specify that choice before scoring. The [synthetic test](../../scripts/check_session_recall.py) preserved exact ties and both saturating tails across serialization. Each extreme pair of opposite outcomes went from an AUC of 1 to 0.5 after clamping. This illustrates information loss, without measuring its frequency or effect on real predictions. No scorer integration or release.

## Paired interval ranks (SESSION-INTERVAL)

The [synthetic reference](../../scripts/check_session_contrasts.py) computes empirical inverse-CDF ranks from exact decimal tail probabilities. For 2,000 draws and 97.5% coverage the one-based ranks are 25 and 1,975. Floating-point subtraction previously gave a lower rank of 26. At 95% they are 50 and 1,950. An upper limit equal to zero still fails the primary gate.

The test used seven invented histories of unequal lengths. With the same supplied seed and draw count, both sizes recovered the independent integer-sum reference. Identical cell pairs preserved a zero interaction. The seed and draw count are fixture inputs only. No historical measured result was recomputed.

## Roster positions (SESSION-ORDER)

The [roster mapping](../../scripts/session_order.py) assigns each original history ID its manifest position before passing rows to the sorted-key loss and AUC helpers. Keep the inverse mapping for reporting. Never sort original IDs to force a match. The [synthetic test](../../scripts/check_session_order.py) preserved the order 9, 3, 4 in all four cells and reproduced independently drawn original IDs for 2,000 samples. Both AUC endpoints reported the single-class exclusion against its original identity. Twelve incompatible inputs were rejected. Real membership and resampling choices remain open.

## Development split provenance (SESSION-SPLIT)

The [synthetic verifier](../../scripts/check_session_split.py) exercised isolated selectors at `7b7a86c7` using fabricated identifiers and counts only. The historical screen combines 300 quick-validation entries with 700 stratified additions before filtering IDs below 5,000 and interleaving by decile. Both historical list selectors and the independent ordering function agreed. All 17 incomplete or incompatible cases were rejected. The synthetic prefix length is a fixture choice.

Keep scoring on hold. Require an authenticated split revision and tier digest, a specifically approved ordered subset and counts, and independently supplied training-disjointness and protected-exclusion attestations bound to that subset. The fixture demonstrates binding fields. It neither issues nor authenticates those external attestations. Never infer eligibility from a historical pool name or open a tier file containing sealed identities.

## Subset exclusions (SESSION-ISSUER)

The [synthetic issuer](../../scripts/check_session_issuer.py) checks separate, independently pinned training and protected manifests for overlap with one ordered subset. Changing one source changed only its corresponding evidence binding. The fixture rejected 23 invalid inputs, including overlaps even after recomputing the manifest pin. Its 1,000 invented IDs isolate the issuer from sampling choices. No real identity was read or authorized. Source authentication and approval of the exact subset remain prerequisites.

## Calibration by metadata (SESSION-STRATA)

The [synthetic paired reader](../../scripts/check_session_strata.py) takes pre-clamp recall and the source flag from the same matched event. It reports absolute bias and ten-bin expected calibration error by source at both clocks. An empty group has count zero and undefined metrics. The input fixture preserves the separate clipped field at extreme probabilities.

In four invented live events the original group's three rows and the substituted group's one row had absolute bias of 1/6 and 1/2. Their signed errors canceled within the same bin, giving zero pooled absolute bias and zero pooled calibration error. At the two paired boundary rows, absolute bias was zero overall but ten-bin error was 0.25. Eight altered inputs were rejected. These are arithmetic examples only. Keep both groups visible and leave real format and tolerance decisions open.

## Calibration rules for full-pass comparisons (SESSION-CAL-SCOPE)

**December 20 source review.** The [full-pass requirement](../FACTORY_LIVE_RESERVE.md#L29) refers to an existing gate without specifying a number. The [matched session protocol](../FACTORY_SESSION_RESERVE.md#evaluation-is-separate) requires applicable bounds before scoring. The earlier Small scheduling limit of 0.005 applied to a different comparison and probability field. No numeric limit or equality rule was established here.

| Public development Instant comparison | Matched no-session reference | Pooled rows | Permitted increase in absolute bias and ten-bin error | Equality |
| --- | --- | --- | --- | --- |
| Small history (SM238-HISTORY), live | Small control (SM238-NONE) | Matched benchmark queries at show time | Unresolved for both | Unresolved |
| Small history (SM238-HISTORY), previous answer | Small control (SM238-NONE) | Matched known-card queries with an eligible previous-answer clock | Unresolved for both | Unresolved |
| Tiny history (SM239-HISTORY), live | Tiny control (SM239-NONE) | Matched benchmark queries at show time | Unresolved for both | Unresolved |
| Tiny history (SM239-HISTORY), previous answer | Tiny control (SM239-NONE) | Matched known-card queries with an eligible previous-answer clock | Unresolved for both | Unresolved |

The [matched contrasts](#checkpoints-and-contrasts) establish the same-size references. The exact ordered cohort, precision and applicability of calibration limits to each reference still need to be frozen. The [calibration reader](../../scripts/check_session_strata.py#L22-L36) uses raw FP32 recall before loss clipping for both arms on each clock. For N matched events, absolute bias is the absolute sum of predicted recall minus observed recall divided by N. Ten-bin error sums the absolute residual totals of ten equal-width bins and divides by N. Pool by event before taking absolute values. Keep the two clocks separate.

- The [filtered Tiny design](https://github.com/JSchoreels/anki-rwkv/blob/164ceed28849de5b962b81250e2d2fec668c91c0/artifacts/small-model/sm226/design.md) used 723 standard and 761 decisive histories. Its [pooled grade costs](https://github.com/JSchoreels/anki-rwkv/blob/164ceed28849de5b962b81250e2d2fec668c91c0/artifacts/small-model/sm226/sm226_report.py#L126-L140) supply no calibration tolerance.
- [Matched Small (SM231)](https://github.com/JSchoreels/anki-rwkv/blob/24338d802a2cba46c38eb7ba777d5504719d170b/artifacts/small-model/sm231/design.md#L15) compared current Small (SM205) to prior Small (SM113) on 723 histories at the previous answer. Its rule allowed increases up to and including 0.005 in each metric. The [reader](https://github.com/JSchoreels/anki-rwkv/blob/24338d802a2cba46c38eb7ba777d5504719d170b/artifacts/small-model/sm231/readout.py#L11-L23) bins the supplied probabilities.
- [Causal Small (SM232)](https://github.com/JSchoreels/anki-rwkv/blob/2019f562bb7b5ed1144868141263c65d339820b8/artifacts/small-model/sm232/design.md#L13-L15) used the first 128 histories for Past Only against no sessions. Its [archived readout](https://github.com/JSchoreels/anki-rwkv/blob/2019f562bb7b5ed1144868141263c65d339820b8/artifacts/small-model/sm232/HANDOFF.md#L11) applied the same inclusive 0.005 rule at the previous answer (local readout SHA256 prefix `93ae03ce6aaf8496`, lines 97–101).
- Both Small pilots retrieved Instant predictions from the [array evaluator](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090/scripts/heldout_fast_metrics.py#L58-L65). The [model](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090/rwkv/model/srs_model.py#L309-L391) had already clipped recall to [0.00001, 0.99999] before returning it.

Keep scoring on hold. Before seeing outcomes, establish the allowed absolute increases and treatment of equality for each metric, reference and clock. No histories or model outputs were opened in this review.

## Single-export clock feasibility (SESSION-ONE-SOURCE)

**December 20 source review.** The timestamped export can identify its own events. The first missing guarantee is the mapping from those events to the existing benchmark ordinals. Rebuilding membership on the timestamped export would define a new comparison unless independent evidence proves the same rows, histories and inputs. It cannot certify the original training alignment. No data was opened or substituted.

| Required field | Available source and remaining limit |
| --- | --- |
| Event, card and order | [Timestamp schema](../DATA_QUALITY.md#dq02-timestamped-review-identity-and-containment) supplies raw card ID and signed 64-bit show time plus duration for the stored ID, scoped to a collection. Preserve partition order and independently verify ties and retained predecessors. The [reader](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/rwkv/data_processing.py#L213-L230) assigns one-based positions anew. Raw IDs cannot be equated to remapped card IDs. |
| Group encoding and missing metadata | The same release provides separate cards and decks tables. The review partition alone lacks the joins. The [left joins and fallbacks](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/rwkv/data_processing.py#L222-L248) synthesize a distinct missing note per card and shared missing deck and preset IDs. Cards metadata is absent for 66 users. Verify grouping, missing flags and the [four independent code maps](HANDOFF.md#batched-entity-codes-session-id-batch) before assuming identical inputs. |
| Days and segment features | The [segment reader](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/rwkv/data_processing.py#L188-L195) rebases day offsets. [Durations, elapsed values and cumulative features](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/rwkv/data_processing.py#L248-L284) depend on retained order and export conventions. Require matching segment boundaries and field values. |
| Grades and session clocks | [Recall labels and next reviews](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/rwkv/data_processing.py#L248-L301) use ratings and per-card successors. [Session inputs](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/rwkv/extra_inputs.py#L68-L89) can use timestamps and duration from one release. Capping still limits actual show-time inference. |
| Benchmark membership | [Filtered positions](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/rwkv/find_equalize_test_reviews.py#L53-L93) are read from a [separate label store](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/scripts/small_model_heldout.py#L674-L685). Require the [independent event mapping](HANDOFF.md#clock-evidence-feasibility-session-clock-evidence) through filtering, eligibility, query and update order, or separate authorization for a newly defined benchmark. |

Keep clock-sensitive scoring on hold. A successful loader smoke check cannot resolve these dependencies.

## Native session mask compatibility (SESSION-NATIVE-MASK)

**December 20 source review.** Build 126 cannot infer which of these six masks to apply from input width. Whether a masked projection column has nonzero weights remains unknown. No checkpoint, export or native run was inspected for values.

| [Training arm](../../scripts/factory_live_train.py#L33-L42) | Session columns retained | Additional columns that must be inactive in all three native paths |
| --- | --- | --- |
| Small control (SM238-NONE) | None | 24–29 |
| Small history (SM238-HISTORY) | 28, 29 | 24–27 |
| Small gap (SM238-GAP) | 24 | 25–29 |
| Small gap and history (SM238-BOTH) | 24, 28, 29 | 25–27 |
| Tiny control (SM239-NONE) | None | 24–29 |
| Tiny history (SM239-HISTORY) | 28, 29 | 24–27 |

All six also mask column 22. The [training launcher](../../scripts/factory_live_train.py#L139-L150) verifies the padded starting master against a digest and sets the arm mask. The [encoder](https://github.com/JSchoreels/anki-rwkv/blob/5bacb654/expertium/model/variant_model.py#L445-L449) zeros inputs before projection. Neither check certifies that the corresponding weight columns start and remain exactly zero. The [historical exporter](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/scripts/small_model_export.py#L216-L238) serializes the supplied tensors without clearing those columns. Its [preset description](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/scripts/small_model_export.py#L160-L170) lists 92 inputs and cannot certify a custom 98-input path.

Build 126 [enables the session block by width](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/engine.rs#L4474-L4495). The same filter handles [bulk warm-up](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/engine.rs#L4608-L4616), [scalar review](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/engine.rs#L4677-L4686) and [retrievability](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/engine.rs#L4884-L4895). It clears column 22 for Small builds and selected missing-ID flags for leak-free models. It has no per-arm session mask.

Before any future native comparison require an authenticated 98-column mapping and either a verified explicit mask in every path or proof that the inactive columns have zero effect in the actual exported precision. Compare both query scores and subsequent state updates. No native test or change is authorized by this review.

## Native state precision by size (SESSION-NATIVE-STATE)

**December 20 source review.** Build 126's [profile default](https://github.com/JSchoreels/anki/blob/98489228f/qt/aqt/rwkv_precision.py#L26-L42) is `compact_lowrank`. The [engine](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/engine.rs#L1019-L1028) resolves the policy using the loaded card-layer count before assigning card and note precision. The [runtime mapping](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/precision.rs#L94-L158) selects eight-bit factors for a single card layer and six-bit factors for deeper models. The [Python formats](#effective-state-formats-session-codec) describe comparable layouts only.

| Loaded model and policy | Warm-up and resident card / note | Stored module code | Python comparison |
| --- | --- | --- | --- |
| Small, default | 6 / 6 bit factors | 0x26 | w8+lr2.16.4q6x8 |
| Tiny, default | 8 / 8 bit factors | 0x28 | w8+lr2.16.4q8x8 |
| Explicit compact_lowrank_int6 or compact_lowrank_int8 | Forces both modules to the requested width on either size | 0x26 or 0x28 | Matches the corresponding width only with the same rank schedule |
| Explicit compact_cards_int8 | 8 / 8 bit rows with half scales | 0x18 | w8+s8hx8 |
| Profile f32, int8 or compact_cards_int4 | Float, plain int8, or compact four-bit cards and eight-bit notes | Separate layouts | None of the three exact layouts above |

The explicit compact overrides are runtime controls outside the listed profile choices. An unresolved size policy passed straight to module resolution falls back to six bits, so that shortcut cannot represent default Tiny. Verify the policy and layer count on each loaded model. [Low-rank storage](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/lowrank.rs#L37-L47) caps rank at the number of answers, using rank one after one answer, two through 15 and four from 16 by default. Both compact policies use int8 shift codes with FP16 scales. Deck, preset and global state stay FP32.

During [restore](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/engine.rs#L1981-L2004), require the matching generation and inspect both module headers. The [decoder](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/precision.rs#L571-L584) checks magic, [precision byte](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/precision.rs#L225-L248) and layer count. A factor width does not authenticate the schedule for the next write, prior model or mask. Require independent provenance through warm-up, resident use and restore before any comparison. No profile, cache or weights opened. No format selected or numerical parity established.

## Shared grade evidence (SESSION-GRADE-SOURCE)

**December 20 source review.** For the historical Small and Tiny variant route, [model construction](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/scripts/small_model_heldout.py#L124-L137) reaches [VariantSrsRWKV](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/expertium/variants.py#L227-L236). The last common observation point is inside its loss function, immediately before [returning statistics](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/expertium/model/variant_model.py#L642-L673). The original logits, labels, query mask, unclipped probabilities and per-row costs still coexist there. The returned statistics retain the four probabilities, clipped recall and grade average, but lose the original logits and per-row grade costs.

1. Bind each [forward row and source label](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/expertium/model/variant_model.py#L504-L550) to its ordered event key, packed position, original grade, hard recall label, model, format and mask. Preserve the pre-clamp complement of Again separately from clipped recall. A clipped value cannot identify the original probability or logits.
2. Capture the [hard-label cost terms](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/expertium/model/variant_model.py#L559-L594) and the original reduction order and dtype. Use all labeled Instant queries for grade costs. Keep benchmark membership separate. Require the no-distillation branch and actual label counts. Preserve zero-based grade conversion and distinguish padding.
3. Reconcile against [the array evaluator](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/scripts/heldout_fast_metrics.py#L54-L98) before collection collapses duplicate keys. Compare grade average times count and its separate masked binary sum. Subtract the binary sum on those same labels for conditional cost. Reject duplicate identities before dictionary conversion, missing rows, nonfinite costs or mismatched sums.

A future implementation needs a common observation point plus an independent source manifest and a check of the evaluator totals. The [failed fixture](HANDOFF.md#live-cost-consistency-outcome-session-link) remains stopped. No instrumentation, retry or real grade verification occurred.

## Development admission decision (SESSION-ADMISSION)

**December 20 decision. Hold all four comparisons.** This is a readiness review. No scorer was invoked. The [training plan](../FACTORY_SESSION_RESERVE.md#evaluation-is-separate) authorizes training separately. A completed training ticket cannot authorize evaluation.

| Primary history comparison | Question time | Previous answer |
| --- | --- | --- |
| Small history (SM238-HISTORY) vs Small control (SM238-NONE) | Hold for matched endpoint receipts, ordered labels, live grade linkage and calibration | Hold for the same provenance plus known-card prefix, previous-answer clocks and a verified paired path for both masks |
| Tiny history (SM239-HISTORY) vs Tiny control (SM239-NONE) | Hold for independent Tiny receipts, ordered labels, live grade linkage and calibration | Hold for independent Tiny state-format coverage and paired clocks. The Small six-bit path cannot certify Tiny |

**Technical evidence still needed.** Authenticate both filtered passes and endpoint identity. Verify the [feature masks](../session-mask/HANDOFF.md), [effective state formats](#effective-state-formats-session-codec), [request and completion records](HANDOFF.md#scorer-request-integrity-session-request), and disjointness and exclusions against an independently issued ordered manifest. Bind event keys before filtering and through updates. The [clock mapping](#single-export-clock-feasibility-session-one-source) also matters at live time because session history uses reconstructed show time. Preserve [the grade stop](#shared-grade-evidence-session-grade-source). Synthetic checks cannot supply missing records.

**Decisions required before scoring.** Freeze the exact [public development cohort](#development-eligibility-session-roster), its size, exclusions and missing-coverage rule. Select the comparison format by size, the paired resampling protocol and [numerical calibration limits](#calibration-rules-for-full-pass-comparisons-session-cal-scope) with equality rules at each clock. Obtain separate scoring admission. The [sensitivity simulation](HANDOFF.md#sensitivity-of-the-live-accuracy-screen-session-power) showed a 52.39% pass probability with 32 histories under one zero-gain distribution with rare harm. This does not select a sample size or establish risk on actual histories.

Reopen each comparison only when its evidence and decisions are recorded. Keep the primary and descriptive contrasts separate, preserve existing thresholds and leave training, production defaults and release policy unchanged.

## Training and scoring revision compatibility (SESSION-REVISION)

**December 20 source review.** Keep two complete source trees isolated. Training at [5bacb654](https://github.com/JSchoreels/anki-rwkv/tree/5bacb654) and historical scoring at [7b7a86c7](https://github.com/JSchoreels/anki-rwkv/tree/7b7a86c7) have compatible hard-label loss expressions for these K=1 arms by inspection. They cannot safely share imported modules. No actual checkpoint was loaded.

| Group | Base | Retained session columns in order by arm |
| --- | --- | --- |
| Small session factorial (SM238) | w64 | None, 28 and 29, 24, or 24 and 28 and 29 |
| Tiny session history (SM239) | w64-c1-d2p1u1 | None, or 28 and 29 |

- **Training.** Keep the [launcher](../../scripts/factory_live_train.py), protocol, options, prefetch, trainer, variant and model together. The [training variant](https://github.com/JSchoreels/anki-rwkv/blob/5bacb654/expertium/model/variant_model.py#L594-L597) skips the mixed binary loss branch at K=1. The scorer revision lacks that option, including in its prefetch allowlist. Do not feed it the training options. Carry both pass receipts, master digest, explicit architecture and mask separately.
- **Loading.** Both revisions use the same [extra input order](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/rwkv/extra_inputs.py#L36-L65). Set SM179_INPUTS to session before import. All six arms require [92 plus six inputs](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/expertium/model/variant_model.py#L222-L232), including both controls. Clear column 22 and every unused session column. The [loader](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/scripts/small_model_heldout.py#L124-L137) checks tensor shapes but cannot recover the mask from the weights. Require the complete dictionary and verify the encoder.
- **Scoring.** Use the scorer revision's loader, variants, model, input code, compression helpers, metrics and both low-rank modules together. Keep SM189_WRITERS and [fallback labels](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/scripts/small_model_heldout.py#L673-L685) disabled. Fail on missing primary labels. Training's parser accepts q8 or f, whereas [the scorer](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/scripts/small_model_heldout.py#L370-L381) calls set_ref and also supports q6. Its [CUDA encoder](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/scripts/state_lowrank_cuda.py#L205-L248) takes a code maximum instead of a Boolean switch. An old wrapper could treat 31 as true and silently use the eight-bit grid.

Require import provenance for each path, effective state formats, label source, clock and live mask before any future admission. This review chooses no precision and does not resolve the four scoring holds.

## Tiny scheduling adapter feasibility (SESSION-TINY-PORT)

**December 20 source review.** The [paired Small runner](https://github.com/JSchoreels/anki-rwkv/blob/bf40393a/artifacts/small-model/sm231/score.py#L8-L51) cannot run the two Tiny session history arms (SM239) unchanged. The prior arm switches session inputs off entirely. Tiny needs all 98 input positions for both arms. Substituting a file path would also leave the Small model constructor, reference scores and outcome checks in place.

| Required interface | What must change or stay fixed |
| --- | --- |
| Arm specification | Bind the second-pass Tiny control or history master and digest to both pass receipts, the full w64-c1-d2p1u1 architecture and its exact mask. Both disable column 22. Disable 24–29 in the control and 24–27 in history. Keep session columns present before import. Reject the bare w64 constructor and inherited Small identifiers. |
| State and clocks | Require an independently approved format for weights, factors, shifts and rank schedule. Replace the [fixed six-bit assertion](https://github.com/JSchoreels/anki-rwkv/blob/bf40393a/artifacts/small-model/sm231/score.py#L234-L245). Verify the [query skip and shift checks](https://github.com/JSchoreels/anki-rwkv/blob/bf40393a/artifacts/small-model/sm231/score.py#L65-L85) on actual Tiny streams before any use. Preserve true updates and compare unmodified live outputs before and after each query change. |
| Query builder | Reconstruct the [previous-answer clock](https://github.com/JSchoreels/anki-rwkv/blob/bf40393a/artifacts/small-model/sm231/score.py#L178-L214) from the completed prefix, with verified timestamps and known cards. Keep session position and recent Again for the history arm only. Both mask the live gap. Moving column 24 or mixing prior gaps cannot establish a history effect. Verify resets and every other clock separately. |
| Roster and outputs | Require a newly authorized ordered public manifest, keys, labels, eligibility and matching pool identities. Replace the Small reference, 723-user register, preflight blocks, OOM allowances and [fixed output checks](https://github.com/JSchoreels/anki-rwkv/blob/bf40393a/artifacts/small-model/sm231/score.py#L337-L352). Enforce full paired coverage, overlap flags, identical real updates, independent live parity and both clocks. No inherited Curve reference for this Instant comparison. |

The historical scorer injects a sweep into the evaluator, rewrites selected query rows and saves separate arm files. A future adapter must bind those mutation points to a verified scorer revision and refuse stale output. No Tiny implementation, model access, cohort transfer or scoring. The comparison remains on hold.

## Masked projection through training (SESSION-MASK-INVARIANT)

**December 20 source review.** Under the documented finite training path, a disabled session column that starts at zero with zero momentum stays zero. The same conclusion does not follow for inherited column 22. This is a conditional argument about the training recipe, without reading any actual weights.

| Columns in the first projection | Small session factorial (SM238) | Tiny session history (SM239) | Consequence |
| --- | --- | --- | --- |
| 22 | All arms mask it | Both arms mask it | The padded starts copy this older weight column. An initial nonzero value can survive decay. Check actual weights or explicitly mask the input. |
| 24 | Disabled in control and history | Disabled in both | Zero invariant only in the disabled arms. |
| 25–27 | Disabled in all four | Disabled in both | Zero invariant in all six arms. |
| 28–29 | Disabled in control and gap | Disabled in control | Zero invariant only in the disabled arms. |

The [Small initialization](https://github.com/JSchoreels/anki-rwkv/blob/4e5c609f/artifacts/small-model/sm185/sm185_prepare.py#L82-L95) and [Tiny initialization](https://github.com/JSchoreels/anki-rwkv/blob/a85f8357/artifacts/small-model/sm183/sm183_prepare.py#L67-L80) insert six zeros starting at column 24. The [launcher](../../scripts/factory_live_train.py#L105-L150) pins the two source masters, masks and fresh first pass. The [encoder](https://github.com/JSchoreels/anki-rwkv/blob/5bacb654/expertium/model/variant_model.py#L445-L449) zeros disabled inputs before the first linear projection. Each gradient entry in a disabled column is a sum of upstream derivatives multiplied by zero.

The [encoder weight group](https://github.com/JSchoreels/anki-rwkv/blob/5bacb654/rwkv/train_rwkv.py#L65-L110) moves to Muon under [the iteration 53 configuration](https://github.com/JSchoreels/anki-rwkv/blob/5bacb654/scripts/muon_optimizer.py#L72-L107). The [reviewed Torch source](../../scripts/check_session_muon_rate.py) has SHA256 `74ebe39f3ba167cf9306ba4f5c44984b3de027ea4d74b35183cbf405b0c89599`. Fresh zero momentum and a zero gradient leave the corresponding update column zero after momentum interpolation and normalization. Newton–Schulz left multiplication preserves a zero column. If the matrix is transposed, the zero row makes its Gram row zero, so both polynomial terms preserve that row before transposing back. Multiplicative decay also preserves zero. This argument assumes finite intermediates, unchanged masks and no independent weight or gradient injection.

The [second pass](../../scripts/factory_live_train.py#L232-L248) checks and restores both files. The [optimizer loader](https://github.com/JSchoreels/anki-rwkv/blob/5bacb654/scripts/gpu_r01_training.py#L468-L471) needs the same parameter order, column map and state ownership. A swapped or nonzero buffer breaks the argument. Require evidence for actual initialization, optimizer settings, state restoration and exported layout before inferring native behavior. No checkpoint, optimizer run or export was used.

## Scoring lane isolation (SESSION-LANE-ISOLATION)

**December 20 source review.** The [historical scorer](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/scripts/small_model_heldout.py#L628-L666) explicitly rejects more than one lane for a grid containing the low-rank codec (SM148), including six-bit and eight-bit factors. The absence of a lock in that branch does not show concurrent use. No evidence of corrupted scores was found by this source inspection. No scoring is admitted here.

| State route | Isolation in the source | Minimum constraint for a future comparison |
| --- | --- | --- |
| Low-rank factors (SM148) | Rejects GPU emulation and multiple lanes. CPU uses shared [hooks](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/scripts/state_lowrank.py#L509-L516). GPU replaces [the process-wide codec table](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/scripts/state_vq.py#L1019-L1026) and sets module slots. | One lane, separate process per arm and format. No sharing a process between independent invocations. |
| Float truncation and spectrum (SM147) | CPU reference only. The scorer resets and tags a shared spectrum accumulator before each label. | Single CPU lane. Keep spectrum evidence separate from compressed state. |
| Integer state or vector quantization on the Expertium GPU route | Threads get separate model copies and streams. [Slot configuration](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/scripts/small_model_heldout.py#L757-L810) uses a shared lock for concurrent codec calls. Unquantized branches disable their own slots without clearing the global table when other lanes can run. | A lock serializes affected calls within one scorer invocation. Withhold parallel comparisons until cleanup and reference equality are demonstrated. |
| CPU lane test | Explicitly rejects state quantization. It can exercise the scheduler with weight-only formats. | No inference about parallel quantized scoring from that test. |

On the [successful locked path](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/scripts/small_model_heldout.py#L811-L857) the current stream synchronizes before the slots are disabled and the lock released. Setup occurs before the evaluation try block. A handled error can skip synchronization and the final diagnostic reset. Single-lane codec installation is not scoped to one call by the locked cleanup. [Returning a lane to the pool](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/scripts/small_model_heldout.py#L920-L929) does not verify its codec or diagnostic state. Require a clean process on a format change or failure, verified format and slot ownership before use, complete ordered coverage, and reject partial, nonfinite or out-of-memory rows. No runtime or throughput claim.

## Native projection weight compatibility (SESSION-W8-LOAD)

**December 20 source review.** An exact zero in a finite first projection survives the eight-bit route. The route cannot prove that a disabled column was zero to begin with. The [training analysis](#masked-projection-through-training-session-mask-invariant) still leaves inherited column 22 unresolved.

- The [scorer](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/scripts/small_model_heldout.py#L639-L647) uses [symmetric row quantization](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/scripts/compress_quant.py#L41-L65) for two-dimensional names ending in `.weight`. The [exporter](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/scripts/small_model_export.py#L70-L99) writes a positive float32 scale per output row and signed codes from −127 to 127. A row of zeros takes unit scale. A zero coefficient rounds to code zero. Biases, one-dimensional normalization parameters and matrices without that suffix remain float32 in the container. The [scorer converts back](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/scripts/compress_quant.py#L75-L80) to the original tensor dtype, so general parity also requires checking source precision.
- The [build 126 reader](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/engine.rs#L4012-L4079) multiplies each signed code by its row scale. The [transpose](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/engine.rs#L4089-L4122) sends coefficient (output r, input c) to c × output width + r. A zero column therefore contributes zero for finite inputs to the [first projection](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/engine.rs#L4423-L4441), including [batch](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/engine.rs#L4610-L4617) and [scalar](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/engine.rs#L4677-L4685) paths. This applies independently to each disabled column of [each mask](#native-session-mask-compatibility).
- The reader rejects invalid encodings, code −128, nonpositive or nonfinite row scales, trailing data and [wrong requested shapes](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/engine.rs#L4197-L4211). A repeated tensor name overwrites its earlier entry at line 4071. Independently require unique names, the exact inventory, expected encoding for every tensor, finite raw and decoded weights, the registered mask and every disabled coefficient zero after decoding. A positive finite scale alone does not exclude overflow. No actual file, model or native execution was examined. No scoring admission.

## Session history after replay (SESSION-REPLAY-HISTORY)

**December 20 source review.** Matching the [last timed answer](../cadence-pack/HANDOFF.md#recover-the-last-completed-answer-due-history) fixes the gap at the same next show. It leaves two other inputs dependent on the retained prefix. [Cold selection](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/storage/revlog/mod.rs#L796-L852) can remove earlier rows. [Replay](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/scheduler/rwkv/history.rs#L49-L59) reconstructs show time from the answer and duration. Compare ordered timed rows with the same nonnegative durations, ratings and no arithmetic overflow.

The [training features](https://github.com/JSchoreels/anki-rwkv/blob/5bacb654/rwkv/extra_inputs.py#L82-L116) and [native calculation](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/session_inputs.rs#L127-L170) both count earlier reviews since the most recent session start and count Again among the last ten or fewer in that session. Suppose a timed Again precedes nine shared Good answers without a break. Remove only that Again in cold replay. The next query sees positions 10 and 9 and Again shares 1/10 and 0. After the tenth shared Good the shares agree at zero while positions are 11 and 10. For arbitrary earlier differences, ten shared timed answers with the same ratings and no intervening break suffice for the rolling share. Nine cannot guarantee agreement. Position can remain different indefinitely.

At a shared show at least 1,800,000 ms after the common last answer, both raw positions and shares are zero. [Querying](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/session_inputs.rs#L143-L170) leaves the stored prefix untouched. A [timed update](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/engine.rs#L3633-L3640) at that shared reset [records a new session](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/session_inputs.rs#L176-L199), so subsequent positions and shares agree given matching further updates. A missing show yields zero feature inputs and no timed store. Neither a shared reset nor ten answers proves equality of other features or recurrent model state. This is a source comparison with an invented example only.

## Native low-rank state compatibility (SESSION-FACTOR-PARITY)

**December 20 source review.** Build 126 contains both a single-write comparison and an independent chain comparison. Neither establishes identical scheduling scores for the proposed arms.

Given identical update and basis inputs, the first clear precision difference in the factor solve occurs at basis normalization. The [scorer](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/scripts/state_lowrank.py#L398-L429) uses float32, including the Gram matrix. [Native code](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/lowrank.rs#L749-L779) promotes basis values to float64 before taking norms. Both use a relative eigenvalue cutoff of 10⁻⁵. A rounding difference can therefore precede [factor quantization](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/scripts/state_lowrank.py#L443-L450). This does not identify a particular first differing answer.

| [Default format](#native-state-precision-by-size-session-native-state) | Single-write mean / worst limit | Independent chain mean / worst limit |
| --- | --- | --- |
| Small six-bit | 0.0008 / 0.04 | 0.012 / 0.12 |
| Tiny eight-bit | 0.0002 / 0.01 | 0.003 / 0.03 |

These are test limits on relative matrix error, not measured errors or LogLoss limits. [Single writes](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/lowrank.rs#L1858-L1929) reuse scorer factors and require at least 95% exact comparisons for integer formats. The [chain test](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/lowrank.rs#L1932-L1983) feeds its own stored matrix and left factors forward, using supplied head inputs and the schedule at each supplied answer count. The [rank rule](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/lowrank.rs#L149-L159) includes the current answer. No fixture payloads were read, so coverage of an individual rank transition is unverified.

[Native restart tests](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/precision_tests.rs#L404-L459) compare restarted and uninterrupted native state on [test models](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/precision_tests.rs#L20-L52). The independent chain does not perform those restores. For either size, a future comparison would still need the same identified weights, mask, full feature stream and answer counts through the rank switch and restart, with independently advanced states and matched outputs. No model execution, new tolerance or scoring approval.

## Non-session clocks across engines (SESSION-NATIVE-CLOCK)

**December 20 source review.** Reproducing a last-answer query requires the time origins as well as a shared show timestamp. The historical matched Small scorer (SM231, source SHA256 `719c8c09d0436b66215bb0e2f9158ef0431ff3c9adeb573f3d56a5043ddf8892`, lines 143–150 and 180–198) uses the last completed answer and its day. The [synthetic encoder](../../scripts/check_session_encoder.py#L11-L29) treats that clock and day as independent inputs.

| Known-card query | Historical builder | Build 126 |
| --- | --- | --- |
| Seconds | Floor the difference from the previous card answer in milliseconds, then add the card's stored cumulative seconds. | [Cached input refresh](https://github.com/JSchoreels/anki/blob/98489228f/qt/aqt/rwkv/input_batches.py#L357-L389) subtracts a per-card seconds origin from whole wall seconds when supplied. [The engine](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/engine.rs#L3478-L3496) adds the result to its own stored total. |
| Days | Subtract the card's last day and use current day minus first card day minus one for the cumulative field. | [Explicit elapsed days take precedence](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/engine.rs#L3891-L3926). The stored sum includes each earlier update. The day offset is relative to the first retained raw day. |
| Daily counts | Day difference is zero at the last answer. Count prior reviews and new cards on that day. | [Query construction](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/engine.rs#L3514-L3556) resets daily counters when the normalized day differs. [Only a stored answer](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/engine.rs#L3594-L3627) commits them. |

For a card answered at 1,900 ms and a shared last answer at 2,100 ms, the historical difference is zero whole seconds. If the supplied origin is second 1 and the refresh clock second 2, the refreshed difference is one second. With stored total 12 the cumulative values are 12 and 13. At a separate rollover, suppose four answers including one new card occurred on day 6. A known-card query held at day 6 sees four and one. Switching only the scheduler day to 7 changes the offset difference to one, weekday to zero before scaling, and both counts to zero. A cached existing card can still retain its earlier elapsed days.

Stop at the unresolved per-card origin. [Input batches](https://github.com/JSchoreels/anki/blob/98489228f/qt/aqt/rwkv/input_batches.py#L695-L700) accept an optional backend value. The last answer alone cannot establish that origin, the stored cumulative fields, the first retained day or the scheduler rollover. The examples describe conditional differences, with no measured client mismatch.

## Native entity identity (SESSION-NATIVE-ID)

**December 20 source review.** Equal identifiers and dimensions do not fix the same random vectors. The historical [warm-up](https://github.com/JSchoreels/anki-rwkv/blob/24338d80/artifacts/small-model/sm231/prefix.py#L22-L58) seeds Torch and calls [add_encodings](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/rwkv/prepare_batch.py#L26-L54). It visits a set of unique keys per entity kind. The matched Small scorer (SM231, source SHA256 `719c8c09d0436b66215bb0e2f9158ef0431ff3c9adeb573f3d56a5043ddf8892`, lines 109 and 154–165) uses 2025 plus the user index and derives missing vectors from the prefix key, kind and value. The [batched known-card reader](../../scripts/session_identity_batch.py#L11-L29) instead requires every queried key to exist in its frozen table.

Build 126 [uses four typed keys](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/engine.rs#L3743-L3762). Missing notes take the [placeholder](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/engine.rs#L344-L349) plus card ID. Missing decks and presets each use the placeholder in their own namespace. Require exact integer conversion and [collision checks](../../scripts/check_session_meta_exact.py) before comparing. Both engines have widths 12, 12, 8 and 8. The native [preview](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/engine.rs#L3569-L3583) clones the current random stream when a key is unseen. [Storage](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/engine.rs#L3646-L3652) allocates only new keys in card, note, deck, preset order. The [cache](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/engine.rs#L3688-L3719) retains both the mapping and generator state.

For example, with two distinct cards each having a new note but sharing deck and preset, Python draws both card vectors before any note. Native assignment draws the first card, note, deck and preset before the second card. Even granting identical initial random words, the second native card starts at word 41 instead of either 1 or 13. Two separate previews of unseen cards from one unchanged state can reuse the same next draw. Stop at the unresolved stream mapping. The [native initial state](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/engine.rs#L3800-L3832) is fixed and no per-user equivalence follows. No model or client was run.

## Native layer routing (SESSION-NATIVE-LAYERS)

**December 20 source review.** Both requested presets have an unambiguous route in the Small engine of build 126 when given the complete expected inventory. The 98-column input selects session inputs independently of the layer plan. In card, deck, note, preset, user order the [training presets](https://github.com/JSchoreels/anki-rwkv/blob/5bacb654/expertium/variants.py#L71-L88) and [Tiny reduction](https://github.com/JSchoreels/anki-rwkv/blob/5bacb654/expertium/variants.py#L120-L133) imply these rounds.

| Preset | Depths | Active streams by round | Channel mixers retained |
| --- | --- | --- | --- |
| Small (SM238) | 2, 4, 1, 3, 3 | CDNPU, CDPU, DPU, D | C0, D0, N0, D3 |
| Tiny (SM239) | 1, 2, 1, 1, 1 | CDNPU, D | C0, D0, N0 |

The [round-major schedule](https://github.com/JSchoreels/anki-rwkv/blob/5bacb654/expertium/model/variant_model.py#L56-L68) agrees with [both native plans and the mixer predicate](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/architecture.rs#L6-L118). The [Small loader](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/engine.rs#L4403-L4480) requests the three GRU parameter pairs and four-grade projection present in [both definitions](https://github.com/JSchoreels/anki-rwkv/blob/5bacb654/expertium/model/variant_model.py#L266-L306). It skips the separate Big curve and ahead projections. Neither reviewed route implies an absent head.

**Limit.** The loader counts consecutive layer prefixes with any tensor, then falls back to the engine plan on an unknown count. It cannot infer sequential versus interleaved training from tensor names. Removing the entire second card layer alone from Small would select the older 1, 4, 1, 3, 3 plan. Require the exact external inventory and preset lineage before loading. No native run or weight inspection.

## Stored shift compatibility (SESSION-NATIVE-SHIFT)

**December 20 source review.** For finite FP32 vectors the [historical read](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/scripts/state_vq.py#L995-L1003) codes a previous answer and bypasses a self-selection. Both card and note [shift roles](HANDOFF.md#card-and-note-routes-verified-session-slots) use eight bits even with six-bit matrix factors. The [Python calculation](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/scripts/state_vq.py#L491-L509) and [native compact format](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/precision.rs#L461-L532) scale by the maximum absolute value divided by 127, cap at 65,504 and round the scale to FP16. A zero scale becomes one. Both round codes to nearest even and clamp to ±127. Native storage writes a length, then a half scale and signed bytes for a nonempty vector. It rejects invalid lengths, nonpositive or nonfinite scales and code −128. An integer zero loses the sign of a floating zero.

**A second encoding can change a value.** Let u = 2⁻²⁴, the smallest positive FP16 subnormal. Give a vector one positive FP32 peak of 190.75u and zeros elsewhere. The first scale rounds from 190.75u / 127 to 2u. Code 95 reconstructs 190u. Encoding that reconstruction again gives scale u because 190 / 127 is below 1.5. The code clips to 127, giving 127u. This is a constructed arithmetic example requiring subnormal scales, with no evidence of its frequency.

[Native bulk replay](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/bulk.rs#L1829-L1845) bypasses rounding for an already packed prefix with no prior in-chunk row. The [native round-trip test](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/precision.rs#L964-L978) compares one rounding with one write and read. The [earlier synthetic splits](HANDOFF.md#previous-answer-shift-storage-session-shift) restored raw FP32. Neither establishes that repacking decoded state is harmless. Preserve the original bytes or compare the actual number of encodings per path. No execution or observed restart defect.

## Native packed state ownership (SESSION-PACK-OWNER)

**December 20 source review.** Four source blobs match build 126 (98489228f). The [second encoding example](#stored-shift-compatibility-session-native-shift) needs a caller to write decoded, unchanged shifts back through the compact encoder. The paths below did not show that operation.

| Path | Ownership of card and note state |
| --- | --- |
| Answer | [Layer steps](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/engine.rs#L4745-L4754) construct and compact successor layers. [Serialization](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/engine.rs#L5925-L5929) clones packed bytes. A new answer on another card can legitimately update the same note. |
| Query | [Batched queries](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/engine.rs#L1147-L1164) read state. [Single queries](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/engine.rs#L1686-L1706) can return a computed successor but store it in the warm maps only on an answer. Do not treat returned bytes as persisted state. |
| Warm restore and checkpoint | [Restoring a packed module](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/engine.rs#L6625-L6637) decodes to validate and retains the original byte vector. [Writing a packed module](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/engine.rs#L5976-L5982) emits those bytes directly. |
| Undo and reopen | [Inference and cache restore](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/engine.rs#L2297-L2350) restore features and curves. [Warm restore](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/engine.rs#L5499-L5516) separately replaces serialized streams. The actual caller must supply the matching generation. |
| Bulk replay | [Streams](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/bulk.rs#L760-L844) are built from input rows. A packed prefix bypasses extra rounding on its first read. Participating streams take the last answer's [time](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/bulk.rs#L1596-L1606) and [channel](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/bulk.rs#L1705-L1712) shifts before final compaction. |

The unresolved boundary is which generation the caller installs after undo or reopen and whether it discards a hypothetical successor. No claim about application callback order or actual restart differences follows. No runtime execution.

## Session scoring cost (SESSION-SCORE-COST)

**December 20 review of historical public timing.** The [Small pilot (SM232)](https://github.com/JSchoreels/anki-rwkv/blob/2019f562bb7b5ed1144868141263c65d339820b8/artifacts/small-model/sm232/result.md#runtime) reported 65.7 minutes of scoring for 128 histories, four arms and 14 pool offsets. Its separate 76.2 minutes of training do not belong in this total. Summing the four rows gives 392.63 seconds of controlled live evaluation, 392.04 at the previous answer and 379.03 for pools with prefix replay. That accounts for 1,163.70 seconds of about 3,942. The other roughly 2,778 seconds cannot be assigned to any one operation from the reported totals.

The [overnight Small comparison (SM231)](https://github.com/JSchoreels/anki-rwkv/blob/24338d802a2cba46c38eb7ba777d5504719d170b/artifacts/small-model/sm231/result.md#cost-and-reproducibility) used 10,814.985 seconds for 723 histories. Its prior and current controlled live passes total 1,072.08 seconds, boundaries 1,073.35 and current zero 539.89. The listed mixture and single boundary pool passes add 193.94 and 39.67. The seven reported figures sum to 2,918.93 seconds. The 7,896.055-second difference includes unitemized work such as repeated stock runs, other interventions, preparation, transfer and writes. Offline analysis was separate.

Only the matched live and boundary pairs have directly comparable roles. At the original cohort sizes these took 194.66–198.86 seconds per pilot arm and 1,072.24–1,073.19 per overnight arm. Use the original totals only for planning the same schedules. No transferable time for Tiny, new grade capture, a different roster or extra reset probes. No ticket, new scores, app latency estimate or GPU allowance.

## Tiny scheduling precision (TINY-F8-ROUTE)

The [paired Small driver](https://github.com/JSchoreels/anki-rwkv/blob/bf40393a/artifacts/small-model/sm231/score.py#L11-L37) fixes the stock master, reference rows, codec and old-model branch. Its [preflight](https://github.com/JSchoreels/anki-rwkv/blob/bf40393a/artifacts/small-model/sm231/score.py#L234-L243) and [invocation and result checks](https://github.com/JSchoreels/anki-rwkv/blob/bf40393a/artifacts/small-model/sm231/score.py#L336-L350) bind a Small preset and six-bit factors. Changing the codec string alone would leave the wrong architecture, reference and output identity.

A Tiny comparison needs an explicit 98-column masked architecture with a single card layer and separately pinned Tiny control, input order and receipt. Require eight-bit factors (limit 127), eight-bit shifts with half scales and the 2.16.4 schedule in card and note streams. [The encoder](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/scripts/state_lowrank.py#L346-L379) caps rank at the number of writes. Test cold, 1, 2, 15 and 16 answers independently per stream. The effective ranks after the first write are 1, 2, 2 and 4 at those boundaries. A read may return an output but cannot advance counts, storage or the next shift source. Preserve actual updates under both clocks and compare against a no-probe stream.

**Resume limit.** The [historical loop](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/scripts/state_lowrank.py#L453-L490) initializes the matrix, left factors and counts from zero and explicitly rejects supplied state. Use an uninterrupted replay as the reference. Require a separate adapter with generation, both entity identities, per-stream counts, factors and shifts before a split can count as a resume. Reject six-bit references, mixed generations and silent cold starts. These are source requirements. No trained weight, inference, calibration or device evidence was collected.

## Grade extraction contract (SESSION-GRADE-AST)

December 20, syntax only. At revision 7b7a86c7 the [hard-label model](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/expertium/model/variant_model.py#L516-L646) has SHA256 starting cd375616 and the [metrics collector](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/scripts/heldout_fast_metrics.py#L83-L96) starts f89f9e24. Both selected fragments compiled as Python syntax trees without execution. Checks rejected a missing last node and a duplicate last node in each fragment.

- Select complete model statements starting at 516, 517, 529, 531, 548–550, 560, 571, 572, 581, 586, 594 and 646 in that order. Require 581 to be the sole else statement of the distillation test at 573. Binary loss at 586 is a sibling of the test. The count at 646 requires the synchronous branch at 643. Derive label dimensions and four-class width from the original statements.
- Select collector statements starting at 83, 84, 86, 89, 90 and 95. Include the loop body at 96 exactly once. Its key is local to the loop. The caller supplies the same batch labels, logits, statistics, initialized totals and functional library. Bind packed positions to original ordered review keys independently. Neither the aggregate grade average nor a matching count proves row identity.
- Preserve the two stopped numerical attempts. No generated model or collector code ran. A future numerical study needs separate admission, branch checks, packed-row provenance and independent fault controls.

## Development benchmark admission packet (SESSION-PACKET)

**December 20 proposal. Defer all four primary endpoints.** The first unresolved check is independent proof of a permitted development roster and the mapping of timestamped events to its benchmark positions. No current authorization supplies those records. The following choices are proposed for review before any inference. No numerical results or permissions follow from the dummy drivers.

| Issuer | Required immutable record | Acceptance rule |
| --- | --- | --- |
| Public split maintainer | Split revision, input partitions and digests, ordered history manifest, exclusions with counts, disjointness report and manifest digest | Use the entire independently designated public development split after exclusions, in stable history ID order. Freeze exact N before inspecting any model output. Exclude training overlap including known initialization exposure, protected validation, historical evaluation, campaign and final-test users. Unknown provenance stops admission. No substitute users or automatic 723-history roster. |
| Benchmark maintainer | Ordered crosswalk from export and collection to source row, review ID, card and benchmark ordinal, plus metadata and label masks | Prove a one-to-one mapping before filtering, including ties, segment offsets, deleted cards, card and note maps, predecessor, duration, show, answer and grade. Reject ambiguous remaps, missing partitions and reconstructed order based only on equal times. Keep source keys private. |
| Training operator | Per-arm approved manifest, released queue ticket and both verified pass receipts with order, mask, optimizer and final master hashes | Require matched training provenance and frozen second-pass exports. No substitute archived control. |
| Scoring operator | Pinned adapter, runtime, precision, mask trace, model digest, request and completion records, per-clock ordered key hashes and independent grade trace | Demonstrate uninterrupted writes and matching reference predictions at the selected precision. Reconcile every label before reduction. The [grade capture stop](#shared-grade-evidence-session-grade-source) remains in force. |
| Factory operator | Dated decision accepting a specific revision of this packet, actual manifest hashes, exclusions, sample sizes, calibration rules, seed, cost and wall cap | Require separate scoring admission and a verified resource slot. Reject changed inputs or any missing record. Preserve the independent test. |

**Proposed paired readout.** Compare history against no session separately for Small (SM238) and Tiny (SM239). Use the same format on both clocks within each size, Small `w8+lr2.16.4q6x8` and Tiny `w8+lr2.16.4q8x8`. Preserve raw FP32 recall before loss clipping for AUC and calibration. Keep the [existing loss and grade gates](#denominators-and-gates) and the separate grade denominator. Never substitute six-bit Tiny or use a different reference to fill a missing arm.

1. Precompute eligibility independently of predictions. Report matched live benchmark labels and the [known-card boundary subset](#matched-scheduling-eligibility-session-endpoints) separately. Retain all true updates. Report unavailable clocks, overlaps, metadata substitutions, new cards and single-class histories. Require exact ordered agreement for every eligible key, grade and predecessor across arms within each clock. Any missing expected prediction, duplicate or unaccounted history stops the comparison. Disclose histories with zero eligible rows before scoring. Do not compare clocks on unequal rows.
2. For each size and clock, require both pooled absolute bias and ten-bin error to increase by **at most zero** against that size's no-session control. Equality passes on unrounded values. This conservative proposal avoids borrowing a tolerance from a different probability field. Report bin counts and local behavior at 80%, 82% and 85%. Keep live and scheduling decisions separate.
3. Draw 2,000 paired history samples with replacement using Python Random(20261220) in frozen order, one index vector shared across cells per draw. Recompute the relative change of equal-history means each time. Use [inverse empirical CDF ranks](../../scripts/check_session_contrasts.py) 25 and 1,975 for each primary two-sided 97.5% interval. A live change of exactly −0.05% meets the point gate. An upper limit of zero fails. Report exploratory 95% limits separately. Reject nonfinite or undefined denominators. No post-hoc roster changes, tuning or promotion.

The missing roster and crosswalk prevent a coverage or runtime estimate. Even a verified roster would leave real adapter parity, grade evidence and a scoring budget to resolve. No scoring ticket was created.

## Development split feasibility (SESSION-SPLIT-MAP)

**December 20 source review. No independently designated development histories are established.** The [full-run builder](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/scripts/run_full_training.py) preserves the independent final set, fills the remaining test slots and stratifies the rest. The standard 10,000 histories are exhausted by 8,000 training, 1,500 validation and 500 sealed test histories. The quick and screen sets are subsets of validation in the [tier builder](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/scripts/accuracy_loop.py). Excluding all three roles leaves **zero**. Renaming a tier or taking the training remainder cannot create independent evidence.

Even if some validation histories could be separately designated, the [pool rules](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/scripts/eval_pools.py) bound the possible intersection. The 732 fork-unseen users and 768 other validation users partition the same 1,500. The [historical extension](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/artifacts/small-model/sm139/sm139-result.md) used 765 outside the 732. The [confirmation design](https://github.com/JSchoreels/anki-rwkv/blob/d53c532f/artifacts/small-model/sm223/design.md) required 723 and 761 matched histories respectively. On the same split, excluding just those scored histories leaves at most 16. Excluding the entire two historical candidate lists leaves at most three. Neither bound identifies eligible users. Failed coverage does not establish independence. No permission to use those sets follows.

The [training launcher](../../scripts/factory_live_train.py) pins the earlier Small and Tiny starts (50cfb643 and 9f850726) and the filtered two-pass plans. A master digest authenticates bytes. It does not enumerate every earlier training exposure. The larger historical pool of 2,225 explicitly adds 1,493 training histories and is invalid for these full-tier runs. The first missing record is a separately authorized split manifest with exclusions and exposure evidence for both starting lineages. Stop there. No roster or protected identities were opened.

**Event provenance is a second independent requirement.** The [timestamped export](../DATA_QUALITY.md#dq02-timestamped-review-identity-and-containment) permits recovery of a collection-scoped review ID from signed 64-bit review time plus duration. The [historical input builder](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/rwkv/data_processing.py#L213-L221) assigns one-based positions before filtering. The [five-fold generator](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/rwkv/find_equalize_test_reviews.py#L49-L90) returns selected original positions and bin indices. A verified source-row mapping across revisions, remapped cards, ties and retained predecessors is still needed. The planned invented crosswalk can test the join logic only. Keep both sizes on hold for real scoring.

## Starting checkpoint exposure (SESSION-START-LINEAGE)

**December 20 source review. Both starts inherit the same Small training branch.** The current [Small session factorial (SM238) and Tiny session history (SM239) launcher](../../scripts/factory_live_train.py#L104-L116) pins the two padded starting masters. The [filtered training recipe](../FACTORY_SESSION_RESERVE.md) uses hard labels on two passes over the public final training tier. Filtering those passes cannot remove earlier exposure from the starting weights. A digest identifies a file, not its training population.

| Link and role | Source evidence and exposure | Limit |
| --- | --- | --- |
| Common Small parent (SM98) | [Epoch builder](https://github.com/JSchoreels/anki-rwkv/blob/547d105b/artifacts/small-model/sm98/sm98_epoch.py) and [handoff](https://github.com/JSchoreels/anki-rwkv/blob/547d105b/artifacts/small-model/sm98/HANDOFF.md) continue the earlier Small epoch 31 (SM96, master prefix `f49c36fa5bff`) through epochs 32–35. The recipe shuffles the 8,000 training histories by split seed and epoch and uses replay distillation. | Treat both starts as exposed to the parent training tier. The [earlier recipe](https://github.com/JSchoreels/anki-rwkv/blob/547d105b/artifacts/small-model/sm96/HANDOFF.md) also continues prior weights. A recipe cannot certify exclusions for the inherited chain or its replay teacher. |
| Small session padding (SM185 → SM205) | [Small preparation](https://github.com/JSchoreels/anki-rwkv/blob/4e5c609f/artifacts/small-model/sm185/sm185_prepare.py) pins epoch 35 at `f7577d14ba102ab9ce1a4e995f9176854f1aa719a627209244d54ec02536ebd4` and inserts six zero columns at 24. [Labels-only preparation](https://github.com/JSchoreels/anki-rwkv/blob/1ca81061/artifacts/small-model/sm205/sm205_prepare.py) copies the padded start `50cfb643e034a4898c4a2f46b2cec867dfa687bf618a037e7a97384062338070`. | The new passes start before the historical cool-down. The later Instant teacher (SM99) used in that comparator is not evidence that these weights inherited its outputs. The first missing independent evidence is a parent and replay-teacher exposure manifest bound to epoch 35. |
| Tiny cuts and recovery (SM101 → SM130) | [First cut](https://github.com/JSchoreels/anki-rwkv/blob/f561e1c0/artifacts/small-model/sm101/HANDOFF.md) starts from Small epoch 35. The [second cut](https://github.com/JSchoreels/anki-rwkv/blob/be9a4929/artifacts/small-model/sm130/sm130_cut.py) pins Tiny epoch 38 at `e6ea69124af00a3dcf2325047ae34580aaf96051d963ff6130dd06bde02d396c`. [Recovery design](https://github.com/JSchoreels/anki-rwkv/blob/be9a4929/artifacts/small-model/sm130/design.md) keeps the earlier Big replay targets through epoch 41. The [readout](https://github.com/JSchoreels/anki-rwkv/blob/2ce266f0/artifacts/small-model/sm130/RESULT.md) records checks at epochs 39 and 41. | Layer removal cannot establish independence. Require both recovery histories, teacher exclusions and earlier evaluation coverage. |
| Tiny session padding (SM183 → SM204 → SM226) | [Tiny preparation](https://github.com/JSchoreels/anki-rwkv/blob/9c75b66a/artifacts/small-model/sm183/sm183_prepare.py) pads the Instant-only recovery start at epoch 41. [Labels-only preparation](https://github.com/JSchoreels/anki-rwkv/blob/d8dc7b50/artifacts/small-model/sm204/sm204_prepare.py) and [filtered preparation](https://github.com/JSchoreels/anki-rwkv/blob/164ceed2/artifacts/small-model/sm226/sm226_prepare.py) pin `9f85072659ae0ea3da56a3193ef210f56ad40f94e03f68cc50200bcd62613b91`. | The Tiny padding code checks the Instant-only source digest against its run record. Its separate constant is for the two-head start. Require the independently attested unpadded epoch 41 digest and transformation record linking it to the padded start. |

**Evaluation exclusions.** The [Small readout](https://github.com/JSchoreels/anki-rwkv/blob/1ca81061/artifacts/small-model/sm205/RESULT.md) and [Tiny readout](https://github.com/JSchoreels/anki-rwkv/blob/d8dc7b50/artifacts/small-model/sm204/RESULT.md) report historical standard and decisive comparisons. Those are model-selection exposures even when they contributed no training gradient. Keep all previously assigned roles and the sealed set excluded as described in [split feasibility](#development-split-feasibility-session-split-map). Require versioned split and exclusion attestations covering parent training, teacher training and replay, recovery, previous evaluation and the proposed development split, plus independent event keys. No eligible scoring population follows from these records. No roster, checkpoint or review data was opened.

## Fused factor cutoff semantics (SESSION-FACTOR-ROUTE)

[Dispatch](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/scripts/state_lowrank.py#L361-L370) selects the fused path for supported CUDA input with fusion enabled. The [tensor fallback](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/scripts/state_lowrank.py#L398-L434) in the FP32 comparison normalizes and forms the Gram matrix in FP32, calls torch.linalg.eigh and keeps only positive eigenvalues strictly above the top eigenvalue times 1e-5. The historical double configuration has a separate tolerance.

The [fused kernel](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/scripts/state_lowrank_cuda.py#L130-L175) uses sqrtf, warp XOR sums at offsets 16, 8, 4, 2 and 1, and Jacobi rotations. Its top and candidate eigenvalues are floats. The [source generator](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7/scripts/state_lowrank_cuda.py#L224-L235) inserts an unsuffixed 1e-05. Ordinary C++14 rules promote the product and comparison to double. Actual compiled arithmetic remains unverified. [Build 126](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/rwkv/lowrank.rs#L749-L797) promotes before normalization and uses a double Gram matrix and grouped Jacobi solve with the strict positive cutoff at 1e-5.

For an exactly representable top of 1.015625, the rounded FP32 product is 1.0156250027648639e-5. The double product is 1.0156250000000001e-5. Hold the input eigenvalues fixed to isolate the comparison.

| Candidate eigenvalue | FP32 threshold | Double threshold |
| --- | --- | --- |
| 1.0156249118153937e-5 | Drop | Drop |
| 1.0156250027648639e-5 | Drop | Keep |
| 1.015625093714334e-5 | Keep | Keep |

Exact equality to either route's own threshold drops the direction. The 17 disagreements in 401 targeted CPU cases cannot establish a fused or native disagreement rate. The solvers may already supply different eigenvalues. Stop at source semantics. No compilation or data access.


## Public event identity across exports (SESSION-INDEX-PROVENANCE)

The [original export specification](https://huggingface.co/datasets/open-spaced-repetition/anki-revlogs-10k/blob/75299740cff05894ef42d7ad990666691efdd2da/README.md) describes chronological records and unique card identifiers. It supplies neither an authenticated mapping to original Anki IDs nor a shared pre-filter event index. The [timestamped specification](https://huggingface.co/datasets/open-spaced-repetition/anki-revlogs-10k-id/blob/93a7e8242690022d75943f67943901f81c556b0e/README.md) preserves raw card IDs and sorts on estimated show time. Subtracting duration can reorder adjacent reviews. Neither physical position nor an index copied from a proposed match establishes identity.

[Learning restarts and deleted cards](../DATA_QUALITY.md) also prevent reconstructing the required map from current metadata. The producer retains the last learning sequence and logs can outlive cards. Require an independent producer record binding both revisions to a common pre-filter event key, the retained sequences and the card remapping including deleted cards. No such binding appears in these specifications. Keep all 3,724 ambiguous signatures from the [cross-export check](HANDOFF.md#cross-export-card-mapping-session-card-map) unresolved. No review rows opened or scoring admitted.
