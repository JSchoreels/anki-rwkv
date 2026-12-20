# Long Tiny recurrence fixtures (W03-PARITY)

Completed on December 19 under 002752-w03fixture. All 30 lengths from 745 to 65,516 passed in 120 seconds. Full and resumed CPU runs matched on BF16 outputs and final FP32 state. The explicit skip check covered six gradients in the final window only. The aggregate SHA256 was `7a9d564b939aadf09d984e97870897b750c3fed308fbe97c05b2254e8886223a`. No rerun.

The [speed review](../decisions/DECISIONS-full.md#d-1219-03---keep-the-tiny-training-control-agent) selected CPU preparation for long sequences. Factory Log owns the one detached CPU-heavy ticket. The private w03-parity folder contains protocol.md, fixtures.py, queue.log with the full ticket ID, the individual length receipts and either passed.json or STOP. Check the queue history and actual release. No automatic retry.

Use the [Tiny reference](https://github.com/JSchoreels/anki-rwkv/blob/bf5c05cd15f21cb2c03c694f453fd78987e96621/rwkv/model/wkv_state.py) and synthetic inputs. Exercise the longest saved length for each of 30 tile remainders with one 16-channel head. The final window includes the last full tile before the tail, leaving an active position even if the last tile contains only one row. Check mixed-precision input digests, skipped updates, retained output, restored FP32 state, cold reset, and all six input gradients in that final window. Compare against an explicit skip branch.

One CPU thread, no GPU use, no model files, a ten-minute reservation and a 575-second child limit. Stop on pause, unexpected code, mismatched state or gradients, nonfinite values or a timeout. These checks cannot establish CUDA equivalence, speed or suitability for promotion.

## Full-length comparison harness (W03-HARNESS)

Use the existing authenticated CPU receipts solely for shape, padding, split and input identities. Do not rerun the recurrence. Prepare a reusable comparator for independent reference and candidate streams. Bind all 30 cases, BF16 full and retained output, FP32 split and final state, and all six input gradients over the **entire sequence** in their input dtypes. Require finite values and bitwise agreement, zero padding gradients, correct order, shape and precision. Test with invented tensors only, including single-bit corruption near the start and end. A dry run proves only how comparisons are collected. No actual kernel, gradients, model or device evidence.

One detached CPU-heavy ticket. One numerical thread. Reserve five minutes with a 275-second worker limit. Stream one case at a time with a 128 MiB tensor storage ceiling for the pair. Check the original receipt digest, per-case bindings and script hashes. Stop at changed inputs, unexpected mismatch, missed fault, timeout or pause. No retry. Inspect the private w03-harness queue.log, passed.json or STOP and verify exit and release via `.venv/Scripts/python.exe -B scripts/r01_queue.py status --read-only`. No timing, GPU access, real inputs or scoring.

### Comparator outcome

Long Tiny comparison harness (002766-w03harness) exited successfully after 12 seconds. The [collector](../../scripts/check_w03_harness.py) detected all 838 injected faults across the 30 lengths. Independently reconstructed byte patterns matched all 300 field digests. Peak storage for the two sets of tensors was 37,741,184 bytes. This is a storage bound for the synthetic captures, excluding temporaries. No recurrence, actual gradient calculation or speed measurement ran. Receipt SHA256 `991f74a7880592218ec567c7f5c65b43f19a9f72058f3689e61367f01a8cee20`. Preserve the evidence and do not repeat.

## Tiny recurrence routes (W03-ROUTE)

The [dispatch check](../../scripts/check_w03_route.py) isolated the trainer branches and module selectors at `bf5c05cd` using synthetic stubs. For head size 16, the generic control and exact four-row tiles with checkpoint length 32 selected distinct forward and backward modules. Six mismatched comparisons failed, including mixed implementations and changed gradient contracts. The original bindings were restored.

Use the six-gradient harness only with detached starts. Learned starts additionally require the initial-state gradient in the original dtype. Both mark the final state as detached. These checks cover routing only. No kernel, speed or numerical parity was measured. Keep device work parked pending a separate budget and complete parity checks.

## Initial-state gradients for Tiny (W03-START)

The five archived Tiny configurations used `w64-c1-d2p1u1` with strided carry. The [session launcher](../../scripts/factory_live_train.py) checks this base and changes only the feature mask. In the [pinned presets](https://github.com/JSchoreels/anki-rwkv/blob/bf5c05cd15f21cb2c03c694f453fd78987e96621/expertium/variants.py#L42-L47), the list of streams with learned starts is empty. The Tiny cut changes depths and channel-mixer omissions on the width-64 parent. Neither it nor the session mask enables learned starts or extra keys. The [layer constructor](https://github.com/JSchoreels/anki-rwkv/blob/bf5c05cd15f21cb2c03c694f453fd78987e96621/expertium/model/variant_model.py#L245-L248) therefore keeps ordinary mixers on all six blocks.

For the [carried path](https://github.com/JSchoreels/anki-rwkv/blob/bf5c05cd15f21cb2c03c694f453fd78987e96621/scripts/state_carry_train.py#L492-L507), a fresh row starts at zero and a resumed row takes the previous state. With state quantization off, both use the detached recurrence. The six input gradients suffice for this comparison. Keep the existing harness and reopen the initial-state gradient requirement if a learned start is enabled. No further fixture, kernel or timing work.

## Tiny backward memory layout (W05-LAYOUT)

Use the [layout check](../../scripts/check_w05_layout.py) with the pinned training source at `bf5c05cd`. Compare generic recurrence and exact four-row tiles at checkpoint length 32. Both use the same Python allocations. One row of 64 channels splits into four heads of 16. At batch size one each checkpoint costs 4,096 bytes. Distinguish the stateless call from the detached carry call, which has a 4,096-byte initial state and a separate final state even for a zero start. The six returned gradients have five activation arrays plus FP32 decay. Compare FP32 and BF16 with synthetic padded and packed CPU views. A padded gradient requires a contiguous copy. Padded activations violate the input contract.

Count explicit storage with shape-only tensors at 128, 129 and 65,516 rows. Exact normalization should switch from native gradients to a 16,384-byte partial buffer above 128. Ordinary normalization leaves scratch allocation to the backend. The long shape assumes the trainer raised the length limit and ends in 12 rows of a 32-row tile. These counts exclude native workspaces and cannot establish peak memory, device parity or timing.

Run once under the detached cpu-heavy lane, one numerical thread, five minutes reserved with a 275-second worker limit. The local wrapper `artifacts/factory-page/codex/w05-layout/fixtures.py` records the generated ticket and terminal status in `queue.log` and the receipt in `passed.json` in the same directory. Check both pins, queue history and release. Stop on pause, discrepancy, unexpected allocation behavior or timeout. No retry.

**Outcome, December 20.** Tiny backward memory layout (002849-w05layout) passed all six CPU cases. The Python allocations for recurrence checkpoints match across generic and tiled paths. For 128, 129 and 65,516 rows the checkpoints occupy 16,384, 20,480 and 8,388,608 bytes respectively. Exact normalization adds an explicit 16,384-byte partial buffer above 128. At the longest shape, a single padded gradient copy would cost 8,386,048 bytes in BF16 or 16,772,096 in FP32. Packed CPU views shared storage. This inventory does not establish that either copy occurs in training or that these allocations overlap. Receipt SHA256 `b1df38a4c34c13671bac778ad67d95bd775d2eb4b3baf746e662a48574ac480f`.

## Four-head Tiny collector (W03-STREAM)

Use the [streaming comparator](../../scripts/check_w03_stream.py) on invented CPU captures only. Bind the 30 archived case identities, lengths, split and padding counts without rerunning the one-head test. Compare four distinct heads in blocks of at most 4,096 rows. Preserve the ten field digests in canonical order, including retained output, FP32 split and final state and all six input gradients. Require exact bits, finiteness, independent contiguous backing storage and zero padding gradients. Compare three block widths against an independent scalar digest on a small fixture. Require 24 rejected faults including head swaps, seam corruption, repeated or dropped blocks and oversized backing allocations.

Keep paired capture storage at or below 128 MiB. Count simultaneous capture tensors, excluding generator temporaries and interpreter overhead. No inference about native captures or speed. The private runbook `artifacts/factory-page/codex/w03-stream/fixtures.py` records the generated ticket and terminal status in `queue.log` and the receipt in `passed.json`. One detached cpu-heavy ticket from main, one numerical thread, five minutes reserved with a 275-second worker limit. Verify script, prior and receipt pins plus actual exit and release. Stop on pause, discrepancy, missed fault, timeout or device dependence. No retry.
