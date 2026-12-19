# Big layer order and carry regularization

[PR #8](https://github.com/JSchoreels/anki-rwkv/pull/8) proposes two changes to Big. The first changes the order in which the model reads the same review history. The second penalizes unstable recurrent transitions during training. We want to know whether each change helps recall prediction and whether it is safe on long histories.

The [Factory plan](https://jschoreels.github.io/anki-rwkv/factory.html#jobs) reserves four experimental arms. At registration on 19 December 2026, none had a queue ticket or an approved GPU budget. The [first CPU review (SM218)](https://github.com/JSchoreels/anki-rwkv/pull/8#issuecomment-7638288390) and [revised CPU review (SM218b)](https://github.com/JSchoreels/anki-rwkv/pull/8#issuecomment-7640959754) tested code behavior. The accuracy results in the PR belong to the contributor. See the [Factory reply](https://github.com/JSchoreels/anki-rwkv/pull/8#issuecomment-7865166606).

## Comparisons

| Study | Reference | Treatment | What stays fixed |
| --- | --- | --- | --- |
| Big layer order (SM236) | Sequential Big (SM236-SEQ), `fork` | Round-robin Big (SM236-INT), `fork-interleaved` | One named FP32 initialization, 16 layers, identical training exposure, session inputs, monotone two-head configuration and no penalty |
| Big carry regularization (SM237) | Interleaved control (SM237-OFF), scale 0 | Interleaved penalty (SM237-ON), scale 0.1 | One interleaved checkpoint from before decay and any penalty, identical 2 × 8,192 cool-down, actual carried shifts and FP32 WKV carry for deck, preset and user |

For layer order, compare both arms at the same endpoint. Keep lane count, chunk length, state precision and decay schedule identical. The reference design uses 16 × 2,048 chunks. For the penalty comparison, fork both arms from the same pre-decay checkpoint and reset the optimizer identically. Vary only the penalty during the long cool-down. A direct comparison between these two studies confounds training exposure, context length and order. The contributor's full training schedules have no automatic budget here.

## Static source check

The six files changed by the [reviewed PR revision (67ad894c)](https://github.com/JSchoreels/anki-rwkv/pull/8/commits/67ad894cb61aba87a8f930266ab4c56ca3c7041a) applied as text to the [Factory reference (94ca49b0)](https://github.com/JSchoreels/anki-rwkv/tree/94ca49b077f16f52dc9fe25af57a223d5c09a189). All six resulting Git blobs matched the PR head and parsed as Python. That tree lacks the carry trainer. The [BF16 trainer](https://github.com/JSchoreels/anki-rwkv/blob/94ca49b077f16f52dc9fe25af57a223d5c09a189/scripts/gpu_r01_training.py#L380-L383) configures the monotone head on `base`, while [evaluation](https://github.com/JSchoreels/anki-rwkv/blob/94ca49b077f16f52dc9fe25af57a223d5c09a189/scripts/gpu_r01_training.py#L878-L919) uses `master`. This predates the PR.

The [two additional carry diffs](https://github.com/JSchoreels/anki-rwkv/pull/8#issuecomment-7851298975) target the [historical Big trainer (cd220759)](https://github.com/JSchoreels/anki-rwkv/tree/cd22075923ab092adec4abf06cac141b235c0b1e). In a temporary copy, the first diff required restoring one unchanged blank context line at the end of its final hunk. The carry file matched both advertised blob prefixes in order, `abaea3da` then `d0ad8e9e`.

On December 19, the [contributor confirmed the intended trainer](https://github.com/JSchoreels/anki-rwkv/pull/8#issuecomment-7869624465). The original diff cited `a5945fe7` and `e98261c9` from a local checkout with extra changes. All six trainer hunks in the clarified diff match the previously checked edits. Reconstructing the file in memory from `98ae29ff` reproduced `cab21e3e4ed2a2a87af340b457e195133322494e`. This resolves the source discrepancy. No candidate code ran. Review and pin the combined implementation and obtain permission before running synthetic checks.

## Required controls

**Architecture and head checks (SM236-GUARD).** Bind each checkpoint digest to its architecture, ordered layer sequence, feature schema, head options including reentry weight, and precision. Refuse missing or conflicting metadata before scoring. The weight keys alone admit the wrong layer order. Trace actual execution on synthetic histories with stream depths 3, 4, 2, 3 and 4 for card, deck, note, preset and user. Verify the 16 calls in stream order or round order, as appropriate. Forcing sequential execution on the interleaved arm must fail even when the configuration still requests interleaving.

Apply the head options explicitly to the training copy, FP32 master and scoring reload. Compare predictions before and after reload at each precision, check non-increasing Curve predictions over an ordered time grid and verify Instant outputs independently. A missing head option, swapped checkpoint or unexpected execution order fails the check. Test eager and scripted paths. Inject a failed forward and require collection to be inactive and buffers empty before a subsequent direct forward.

**Carried state and stability (SM237-CARRY).** Check a second chunk with nonzero carried shifts against an independent calculation on the actual WKV transition tensors. Verify all 11 targeted layers separately across deck, preset and user. Exclude skipped positions, card and note. A user-only penalty or zeroed shift must fail. Prove disabled and zero-scale paths preserve loss and gradients, and apply the positive penalty exactly once. Verify FP32 recurrent state, FP16 shifts, unchanged compressed streams, reset boundaries and restart equivalence. If the order comparison uses this port, require these carry checks before either order arm runs too.

Stress an invented single-preset history of at least 65,536 active updates, including padding and restarts at chunk boundaries. Inspect every layer before a storage cast. Record the first crossing of 65,504, maximum absolute state, high quantiles, nonfinite values, loss and gradient norms. Stop on nonfinite state or gradients, or values outside the chosen storage range. A finite FP32 result above the FP16 limit rules out an FP16 safety claim.

## Admission and reporting

Before any run, pin a reviewed implementation, exact data and checkpoint digests, ordered batches and masks, optimizer, seeds, exposure, precision, scoring cohort, pass criteria and a hard time and memory budget for each pair. Require the same filtered public training inputs and matched eligible development histories within each comparison. Exclude private and campaign data. Keep the final test sealed. A failed gate leaves the comparison unscored. Factory Log owns admission and queue tickets.

Report Instant and Curve LogLoss separately with paired user resampling, 95% intervals, outcome counts and exclusions. Compare state growth, peak allocated and reserved GPU memory, carry storage, reviews per second and total GPU minutes at equal exposure. Record interruptions and overlap before making a speed claim. A reduced screen cannot establish the full training result or justify deployment.

## Combined trainer review (SM237-PORT)

The available sources require a port. Neither source tree can run the matched comparison as supplied. This is a text review of the six PR blobs and two carry diffs. No contributor code ran.

| Binding | Finding | Requirement before execution |
| --- | --- | --- |
| Layer order | The [carry base](https://github.com/JSchoreels/anki-rwkv/blob/cd220759/expertium/variants.py) already declares `fork` with `stream_major=True`. The [PR version](https://github.com/JSchoreels/anki-rwkv/blob/67ad894c/expertium/variants.py) introduces its own `fork` and `fork-interleaved`. The carry base uses [explicit stream-major steps](https://github.com/JSchoreels/anki-rwkv/blob/cd220759/expertium/model/variant_model.py#L214-L220) to enter the carry path even for sequential order. | Keep that dispatch for the sequential reference. Require round-robin only for the interleaved arm. Compare identical block identities and initialization. |
| Heads | The carry base lacks the PR tree's monotone and reentry configuration. The PR trainer configures the child while evaluation reads the master. | Bind monotone settings, reentry coefficient and curve terms to training, master, reload and evaluation. Check option allowlists before either arm. |
| Penalty | The PR trainer adds top-level `contractive`. The clarified trainer patch adds a separate `state_carry.contractive` to the backward loss. | Reject simultaneous configuration. Require exactly one contribution, off and zero-scale equivalence and active-position masking. |
| Carry | The [16 layers](https://github.com/JSchoreels/anki-rwkv/blob/cd220759/rwkv/architecture.py) split into 3 card, 4 deck, 2 note, 3 preset and 4 user. The carry patch targets the latter long-lived streams by stream and layer, preserving FP16 shifts alongside FP32 recurrence. | Require all 11 deck, preset and user keys and exclude card and note. Bind the real previous shift on the second chunk and verify restart before any stability claim. |

Keep both studies on hold. The next prerequisite is one reviewed combined source revision with a single options contract and matching head settings. The previously confirmed individual blobs are insufficient. Synthetic execution still needs permission. No GPU budget, merge or external reply follows.
