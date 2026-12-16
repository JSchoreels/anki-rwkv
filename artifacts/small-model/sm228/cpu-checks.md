# CPU checks after full Tiny timing (SM228)

**Keep the current trainer unchanged.** [The timing run](sm228-result.md) narrowed the question to the backward pass. These CPU checks establish which alternatives need more evidence. No new GPU work, measured speed gain, quality comparison or model change.

## Tiny backward path (W05)

Four ordinary filtered Tiny passes (SM226) and the timing run used the same saved options apart from grade weight. The Tiny model has four heads of width 16, BF16 computation and FP32 master weights. It carries state across single 32,768-review chunks with exact shifts. Concurrent split joins were disabled. The backward interval includes a stream query.

| Family | Active binding | Alternative and available evidence | Remaining gap |
|---|---|---|---|
| Row selection (W01) | Standard index selection and copy in [carried streams](../../../scripts/state_carry_train.py). Padding maps to source zero. | Ordered selection and exact copy. [Wide tests](../../wide-kernels/check-parity.json) include 64-channel ordered BF16 cases up to 9,000 entries. | The CPU order check below cannot establish duplicate gradient rounding or bitwise device results on long splits. |
| Normalization (W02) | Standard GroupNorm on 64 channels in four groups. | Exact GroupNorm. The saved BF16 cases use 100, 129, 4,096 and 70,001 rows. | The synthetic padded layout below needs 72,000 rows. Verify contiguous layout, input gradients and both parameter gradients before considering it. |
| Recurrence (W03) | Generic NVRTC with initial and final state. | Exact row tiling. [Stateful checks](../check-state-carry-kernels-gpu.json) include 64 BF16 width-16 cases across both paths, four skip patterns and eight lengths through 700. [Long recurrence](../check-long-wkv.json) separately covers 2,100 steps without carried state. | The stateful suite checks bitwise zero-state and chain properties and uses tolerances against a numerical reference. It does not prove exact equivalence between implementations on long carried inputs. |

The wide, stateful and long suites recorded 312, 256 and 35 passing cases respectively. The [carried trainer](../check-state-carry-trainer-merged.json) and [strided lane checks](../check-state-carry-lanes-gpu.json) also exercised all three switches together on the earlier 64-wide architecture at 2,048 reviews per chunk. This is separate evidence from isolated matrix lengths. The active Tiny recipe differs in architecture and chunk length. No historical run was repeated.

### Shape bounds and proposed cases

The [query constructor](../../../scripts/gpu_r01_samples.py) adds at most one query per review with the current options. The user stream can therefore reach 65,536 positions in one chunk. The runtime limit of 131,072 is a guard. It does not describe the observed distribution. With a single sample and padding factor 0.9, the sum of padded rows in an entity stream is bounded by 124,518. The [actual split function](../../../rwkv/prepare_batch.py) groups synthetic lengths 36,000 and 29,536 into two rows of length 36,000. The resulting 72,000 positions exceed the standalone normalization examples. No actual user shape distribution was read.

A minimal recurrence case just beyond the stateful matrix suite would use 701 timesteps, a nonzero detached state, four width-16 heads, BF16, skip rows and a partial 32-step tile. Compare output, final state and every input gradient bitwise across generic and tiled paths. A pass there would still leave the long case open. For row selection check a duplicate group with a padded source and 9,001 entries before the long layout. For normalization include the 72,000-row example. These are specifications only. No device test or candidate comparison is scheduled.

## Carried row order (ROW-ORDER)

On CPU the pinned stream assembly and stable sort agreed with an independent loop for two streams and padded sizes 10, 9,001, 72,000 and 706. The fixture covered multiple splits, a partial tail, source zero repeated by padding, and the alternative that omits padded sources. It rejected a swapped duplicate and a duplicated kept destination. Only the ordering prerequisite passed. See the [synthetic check](row-order.py).

## Answer-time worker guard (TIME-WORKER)

An isolated adapter around the pinned answer-time code (32dd779e) checked both mock views before planning and before the loader's catch-and-skip block. One spawned DataLoader worker returned all five synthetic rows with both eligible time labels. The planner and worker rejected a stale revision, a substituted secondary path, a stale secondary marker, held-out overlap, an original timestamp path and an original training path. Every invalid binding failed before feature entry. A deliberately broken feature call propagated to the parent instead of silently skipping the sample. The original scoring default stayed intact.

The [fixture](time-worker.py) used a sentinel in place of real features. The production loader still needs verified receipts and worker bindings before any fit. No actual scoring, private records, time-head training or deployment. The mock paths and user numbers exist only for this check.
