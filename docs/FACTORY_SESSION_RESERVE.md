# Session inputs and stable due counts

## What survives without the live gap?

The [matched six-bit comparison (SM231)](https://github.com/JSchoreels/anki-rwkv/blob/24338d802a2cba46c38eb7ba777d5504719d170b/artifacts/small-model/sm231/result.md) favored session inputs at presentation and the previous model for scheduling. The [four-arm pilot (SM232)](https://github.com/JSchoreels/anki-rwkv/blob/2019f562bb7b5ed1144868141263c65d339820b8/artifacts/small-model/sm232/result.md) did not isolate the effect of the gap from the other clocks. A [periodic refresh (SESSION-CADENCE)](session-cadence/HANDOFF.md) every ten answers retained about half the measured improvement and still moved due counts. The next comparison asks how much of the gain is available from the number of earlier reviews in this session and the fraction rated Again among the previous ten.

The [19 December ranking](decisions/DECISIONS-full.md#d-1219-02---refill-the-session-research-reserve-agent) uses the [existing training protocol](FACTORY_LIVE_RESERVE.md) and [launcher](../scripts/factory_live_train.py). The six new arms are independent training runs. No evaluation, release or change to the Anki fork follows from a training exit.

| Study and arm | Gap | Session position and recent Again | Masked columns including the preset | Estimated GPU minutes | Maximum |
| --- | --- | --- | --- | ---: | ---: |
| Small control (SM238-NONE) | Off | Off | 22, 24–29 | 674 | 840 |
| Small history (SM238-HISTORY) | Off | On | 22, 24–27 | 674 | 840 |
| Small gap (SM238-GAP) | On | Off | 22, 25–29 | 674 | 840 |
| Small gap and history (SM238-BOTH) | On | On | 22, 25–27 | 674 | 840 |
| Tiny control (SM239-NONE) | Off | Off | 22, 24–29 | 296 | 380 |
| Tiny history (SM239-HISTORY) | Off | On | 22, 24–27 | 296 | 380 |

The four Small arms form a two-by-two factorial comparison. Drop the rolling 10- and 60-minute counts and elapsed session minutes in all four. Keep column 22 disabled as in the original presets. Apply masks to query and update rows during training and recurrent inference. These are zeros in normalized input space. Session history still resets after a 30-minute break. Other clock inputs can advance. No model is assumed to keep the queue fixed by itself.

## Controls and resource limits

Use the two public filtered partitions (DQ08 v2) with the existing historical padded starts, Instant-only hard labels, conditional grade weight 1, seed 2026, fresh Muon, BF16 computation and FP32 master. Historical initialization predates the exclusion. Each arm uses two full passes of 8,000 public histories, 579,585,986 presentations, 503,568,522 Instant labels and 22,006 updates per pass. Keep the 32,768-review strided carry chunks and the continuous learning-rate schedule. Check the first checkpoint and optimizer, then continue with the original second-pass shuffle. Pin the planned input and option digests before changing only the feature mask. Check both pass orders against the archived digests and verify the active architecture reported by the trainer. Run the [CPU input checks](../scripts/check_factory_session.py) before admission. Reject missing controls, pre-existing outputs, altered feature columns, nonfinite updates, changed counts, failed checks and budget overruns. Never retry a partial arm automatically.

Reuse full-input Small (SM234-STOCK) and Tiny (SM226-STOCK) for descriptive contrasts. Do not retrain those arms or use either as the no-session control. Small estimates use 672–675 measured training minutes on the three matched full-pass runs. The latest Tiny run took about 297 minutes. One ticket per arm, 3,288 estimated GPU minutes in total, 4,120 maximum across all six. Count only verified unstarted packets with permits valid through their projected slot. A failure holds the other arms of its study for review. Respect quiet windows, stops and the exploration rule.

## Evaluation is separate

The [matched comparison specification](session-selector/COMPARISONS.md) maps all eight endpoints and the distinct recall and grade denominators. The [synthetic label trace](session-selector/HANDOFF.md) preserved all repeat-review labels across a split. The [refresh consistency protocol](cadence-pack/HANDOFF.md) addresses a different question about inserting additional queries on a fixed history.

For each size the primary contrast is history against its matched no-session control. For Small also report both gap contrasts, both history contrasts and their interaction. Compare the three-input Small model against the saved six-input control to estimate the incremental value of the rolling clocks. Keep these secondary comparisons exploratory. No arm selection based on interim quality.

Before any scoring decision, independently authenticate the ordered review keys, label masks, four-grade labels, checkpoint identity, feature masks, precision and the applicable calibration bounds. Keep evaluation restricted to the registered public development scope. No campaign, private, wider validation or sealed test data. Report paired per-history intervals, matched coverage and precision. Require at least 0.05% relative live Instant LogLoss improvement and an upper paired bound below zero with two-sided 97.5% intervals for the two primary comparisons. Preserve the existing four-grade and conditional costs below 0.5% and 1% respectively. Do not infer model quality from training receipts.

Report the previous-answer endpoint separately. Require no increase in boundary loss, no reduction in within-history AUC and compliance with the registered calibration limits before considering scheduling use. Compare changes to due membership, count, first eligible card and Ascending R through idle offsets at 82%, then 80% and 85%. Check 30-minute session resets separately. Include the fixed membership and rank policy, expire legitimate timers independently and keep achieved retention and real workloads outside these claims. The rollback stays in force.

## Operator handoff

Only the existing dispatcher launches reviewed packets. For each ID verify the private approval, launch receipt, unique ticket, exit, input receipt, both pass receipts and completion record under the operator's approved directory. Training outputs are in the filtered training checkout under `artifacts/small-model/<lowercase-ID>-p1/` and `-p2/`. Follow the [operating rules](FACTORY_GRAPH.md#rolling-reserve-and-automatic-dispatch). Recheck unstarted coverage at each start. The earlier packet readers for other studies do not certify these feature masks.

The Small control without session inputs (SM238-NONE, 002750-sm238) started automatically on December 19. Its launch receipt selected the expected seven masked columns at full grade weight and seed 2026. Five unstarted permits remained, worth 2,614 estimated GPU minutes. Recheck the live reserve before relying on this historical count.

## CPU priorities for session comparisons

The [December 20 review](decisions/DECISIONS-full.md#d-1220-03---trace-clock-ownership-agent) follows two synthetic findings. The [integer prototype](session-selector/HANDOFF.md#exact-metadata-joins-session-meta-exact) preserved distinct notes across 720 orders. The [clock check](session-selector/HANDOFF.md#review-clock-identity-session-time-join) missed 552 deliberately reassigned arrangements when it relied on grades and durations. No real exports were tested.

The [reader test](session-selector/HANDOFF.md#reader-eligibility-session-meta-admit) isolated precision loss to the historical mixed join. All three complete rows kept their keys. Four of five mixed rows lost identity.

The [clock provenance test](session-selector/HANDOFF.md#clock-provenance-session-time-source) matched all 2,304 positions with a supplied independent map. The [preprocessing trace](session-selector/HANDOFF.md#clock-ownership-through-preprocessing-session-time-frame) preserved normal order. An injected swap and regenerated row numbers silently moved a session break. The [optimizer layout check](session-selector/HANDOFF.md#optimizer-ownership-session-muon-map) matched 12 storage-free layouts. The [carry test](session-selector/HANDOFF.md#state-ownership-across-chunks-session-carry-key) matched 340 synthetic lookups, including 16 after a gap. The [effective optimizer rates](session-selector/HANDOFF.md#effective-optimizer-rates-session-muon-rate) matched at 44,012 synthetic positions. The [factor arithmetic check](session-selector/HANDOFF.md#low-rank-factor-arithmetic-session-factor-codec) matched 24 vectors and ten matrices on CPU, including the rank change at write 16. Device parity remains untested. The [endpoint binder](session-selector/HANDOFF.md#matched-endpoint-provenance-session-pair-pins) kept all six required roles intact and rejected 114 invalid inputs. [Clock evidence](session-selector/HANDOFF.md#clock-evidence-feasibility-session-clock-evidence) stops at the original export. Matching repeated ratings and durations by index cannot independently prove event identity. The [queue requirements](cadence-pack/HANDOFF.md#stable-queue-requirements-due-contract) cover five transitions. Runtime parity is unverified.

[Training cost collection](session-selector/HANDOFF.md#training-cost-collection-session-pass-cost) kept waiting and residual occupancy separate and rejected 25 faults on invented receipts. [Receipt handoff](session-selector/HANDOFF.md#receipt-handoff-session-receipt-bridge) preserved all six invented roles and rejected 48 faulty handoffs. The [primary recall comparison](session-selector/HANDOFF.md#primary-recall-comparison-session-primary) matched both synthetic reports across 2,000 paired draws. Grade linkage remains unresolved. [Stateful factor storage](session-selector/HANDOFF.md#stateful-factor-storage-session-factor-chain) matched uninterrupted CPU storage at all 74 split points across both widths. [Tiny backward memory layout](w03-parity/HANDOFF.md#tiny-backward-memory-layout-w05-layout) found 8 MiB of checkpoints at 65,516 rows. A single padded FP32 gradient copy could cost nearly 16 MiB. The [Tiny snapshot comparison](live-training/HANDOFF.md#tiny-snapshot-retention-t24-retention) now counts retained bases and replacement peaks at identical recovery points. The [next priorities](decisions/DECISIONS-full.md#d-1220-12---compare-four-tiny-heads-within-the-capture-limit-agent) each use zero GPU minutes.

1. Four-head Tiny collector (W03-STREAM) tests whether comparisons can fit within the 128 MiB storage limit by reading blocks in order.
2. Mixed metadata through encoding (SESSION-META-PIPE) checks that exact joins preserve all 68 identity and day features.
3. Streaming paired recall (SESSION-REPORT-STREAM) checks whether both clocks can be reported while retaining only the current history and summary statistics.

The [build 126 traces](cadence-pack/HANDOFF.md) found two moving clocks and limited refresh coverage at fixed ranks. A queue read can reuse installed scores. The [streamed rank check](session-selector/HANDOFF.md) matched the small exhaustive reference at both clocks. These results do not establish desktop behavior or accuracy.

[Restored identities](session-selector/HANDOFF.md) matched replay through an undo and a new branch in a fresh interpreter. The test covered synthetic identity and day features only. [Prior metadata](session-selector/HANDOFF.md) flagged two later paired rows after excluded updates lacked supporting evidence in an invented history. Keep descriptive comparisons separate from causal claims.

The [four-cell Small collector](session-selector/HANDOFF.md) matched the full-table reference across six comparisons on invented histories. Both paths use the same contrast and interval helpers. The [idle comparison](session-selector/HANDOFF.md) caught a replacement at a constant count of 12 in an invented queue. Separate fixtures distinguished reopening from scores and from timers.

[Batched identities](session-selector/HANDOFF.md) matched the scalar reference on all 68 features. The [metadata trace](session-selector/HANDOFF.md) showed an export-only change can alter earlier inputs. Keep causal interpretation closed without evidence from the decision time.

[Scalable paired discrimination](session-selector/HANDOFF.md) matched the ten billion constructed pairs. [Live cost consistency](session-selector/HANDOFF.md) stopped at an incorrect fixture assumption. Keep the failure closed without a retry. [Calibration by metadata](session-selector/COMPARISONS.md) showed why separate groups matter.

The [paired report](session-selector/HANDOFF.md) kept the three populations separate. [Exclusion evidence](session-selector/COMPARISONS.md) rejected 23 corruptions. Real membership, calibration tolerance and precision remain open. The [Tiny speed budget review](w01-device/HANDOFF.md) found no transferable allowance.

The [query writer](session-selector/HANDOFF.md) reconstructed pooled grade costs on invented logits. The [development roster](session-selector/COMPARISONS.md) remains unbound. The [long Tiny dry run](w03-parity/HANDOFF.md) checks the comparator only.

## Evidence checks before scoring

The [synthetic reload check](session-mask/HANDOFF.md) confirmed that strict weight loading can succeed with the wrong mask. All six bare presets retained only column 22 in their mask. Explicit architecture dictionaries restored the intended columns at the encoder input. No deployed model or historical score was tested.

The separate session training receipt reader accepted six synthetic two-pass packets and rejected 138 corruptions. It checks ticket and budget, packet hashes, architecture, order, update totals, continuation and final digests. Verify actual receipts only after each terminal success. The [Instant label trace](session-selector/HANDOFF.md) addresses review identity and selection independently of training completion.

The [session history reference](session-prefix/HANDOFF.md) passed on 196,659 invented rows. The [learning guard table](../scripts/check_session_guards.py) separates eligibility from visibility at fixed scores in 14 synthetic cases. The [build 126 queue](https://github.com/JSchoreels/anki/blob/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97/rslib/src/scheduler/queue/rwkv.rs#L18-L115) protects the already shown card. If no other card can be selected, relaxing the intervening-review minimum still leaves the elapsed-time guard. These are source-based expectations pending native verification.

The [paired discrimination check](../scripts/check_session_auc.py) matched rank calculations to explicit pair counts at both endpoints. In an invented example, pooling events reversed the direction of the within-history comparison. Report the same histories in both arms, give ties half credit and disclose single-class exclusions. With no defined histories, withhold the verdict. The [mask reload protocol](session-mask/HANDOFF.md) tests historical scorer construction separately.

The [paired contrast reference](../scripts/check_session_contrasts.py) enumerated 256 draws of four invented histories per size. Each draw uses the same history indices across arms and equal history weight. The primary change is the relative difference between mean losses. Small's interaction is the history effect with the gap minus the history effect without it, in absolute loss units. The synthetic primary intervals use 97.5% coverage and the exploratory interaction uses 95%. Twelve invalid comparisons were rejected.

The [format and ranking checks](../scripts/check_session_evidence.py) accepted 12 synthetic format bindings and rejected 84 incompatible variants. The earlier Small scorer takes a preset string. The training export stores parameters, while the feature mask is a separate architecture setting. Require [mask reconstruction](decisions/DECISIONS-full.md#d-1219-04---require-session-masks-on-reload-agent) before any scoring. No precision was selected. At all three thresholds, the ranking reference distinguished a constant count with a membership change from reordering among common cards. Empty queues have no first-card comparison. These checks cover accounting only. The [session history protocol](session-prefix/HANDOFF.md) separately tests the 30-minute reset.

The [CPU reference checks](../scripts/check_session_evidence.py) used only invented records. The checkpoint check (SESSION-RELOAD) accepted 12 arm and pass combinations and rejected 144 altered cases. The grade join (LABEL-BIND) rejected 11 corruptions including a swap between passing grades and a mask swap preserving the eligible count. The calibration check (SESSION-CAL) rejected 14 incompatible comparisons and distinguished pooled absolute bias from ten-bin calibration error on unequal histories with empty bins.

For each endpoint, match ordered keys, labels and precision before comparing pooled absolute bias and ten equal-width bins. Keep live and previous-answer comparisons separate. The earlier Small scheduling pilots used a maximum deterioration of 0.005 against their own controls. The full-pass live tolerance and precision still require a decision before scoring. A successful synthetic check supplies no prediction evidence.
