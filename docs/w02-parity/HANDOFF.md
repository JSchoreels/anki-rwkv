# Wide Tiny normalization fixtures (W02-PARITY)

Completed December 19 under 002754-w02fixture in 76.4 seconds. The 225 receipts matched all 450 aggregate cases. The three gradients agreed in both precisions and the omitted final contribution was detected in every case. Aggregate SHA256 `0eb249d97232481d332a41005667282db022013f711f9e9fc1dd203f2bc0f828`. No rerun.

Factory Log owns one detached CPU-heavy reservation under D-1219-03. The private operator folder `w02-parity/` contains the protocol, fixtures.py, queue.log with the full ticket, per-size receipts and either passed.json or STOP. Check actual exit and release with `.venv/Scripts/python.exe -B scripts/r01_queue.py status --read-only` and queue history. Verify the source and expected size count with `.venv/Scripts/python.exe -B artifacts/factory-page/codex/w02-parity/fixtures.py source`. Compare the aggregate with every receipt and the runner digest. Preserve any failure. No retry.

Use the [pinned wide implementation](https://github.com/JSchoreels/anki-rwkv/blob/bf5c05cd15f21cb2c03c694f453fd78987e96621/rwkv/model/exact_group_norm.py) to define the test domain. The CPU reference uses synthetic tensors at 64 channels, four groups and epsilon 0.00064. Cover all 219 wide reduction tails, four native lengths and the 128/129 switch in FP32 and BF16. Check forward results for shape and finite values, compare all three explicit gradients against autograd and detect a missing last-row bias contribution. Require 225 sizes and 450 cases.

One CPU thread, six minutes reserved with a 335-second child limit. A pause, source change, invalid result or timeout stops the check. No GPU work, timing or training. Any future CUDA check needs native and candidate kernels on the same device with bitwise checks on the output and all three gradients.

## Wide Tiny result collection (W02-HARNESS)

The pinned implementation uses native forward and input gradients. At 64 channels and more than 128 rows it routes the two affine gradients through the wide chain and tree reductions. The comparator must distinguish this route from the native reference and the native fallback for shorter inputs. The prior fixtures verified CPU math without collecting matched captures for the two device routes.

Dry-run collection on independent invented CPU buffers only, one case at a time. Bind all 450 prior input identities, sizes and precisions to the authenticated receipt. Compare the output, input gradient and two affine gradients with exact byte, shape, dtype, finite and route checks. Require single-bit faults to fail in each field. Cover 219 wide tail patterns, all four short lengths and the 128/129 switch. No kernel calls, original fixture replay, model access, timing or GPU. Keep a maximum of 128 MiB of paired result storage. This cannot prove CUDA parity.

One detached CPU-heavy ticket with one numerical thread, five minutes reserved and a 275-second worker limit. Stop on pause, missing or duplicate evidence, altered source, unexpected mismatch, missed fault or overrun. Never retry. Verify release with `.venv/Scripts/python.exe -B scripts/r01_queue.py status --read-only`, terminal history, private w02-harness queue.log, passed.json, source hashes and individual receipts, or preserve STOP.

### Comparator outcome

Wide Tiny comparison harness (002768-w02harness) exited successfully after 22.4 seconds. All 225 per-size receipts matched their aggregate. Independently reconstructed bytes agreed with all 1,800 field digests in 450 cases, including 10 native and 440 wide route declarations. The [collector](../../scripts/check_w02_harness.py) rejected 6,750 injected faults. Peak paired tensor storage was 105,063,424 bytes, excluding temporary allocations. Receipt SHA256 `f3c6fe6782219df5cbef96647f322478b72e7c724853e8ecbcdcffc6e9eb70b7`. These captures were invented. No kernel correctness, speed or device memory result follows. Preserve the evidence and do not repeat.

## Effective wide normalization routes (W02-ROUTE)

The [dispatch check](../../scripts/check_w02_route.py) isolated the pinned trainer option, fresh and carried paths, and backward branches at `bf5c05cd`. Both FP32 and BF16 controls entered ordinary GroupNorm at 64 channels. With exact normalization enabled, 128 rows still used native gradients for all three outputs. At 129 the native backward provided the input gradient only and the two wide reductions handled weight and bias. A future device comparison must separate the native fallback from actual wide cases. All calls were stubs. Numerical equality, memory use and speed remain unmeasured.

## Wide Tiny normalization addresses (W02-ADDRESS)

Run the [CPU address check](../../scripts/check_w02_address.py) once under the detached cpu-heavy lane, one numerical thread, five minutes reserved with a 275-second worker limit. The private runbook `artifacts/factory-page/codex/w02-address/fixtures.py` records the generated ticket and terminal status in `queue.log` and the receipt in `passed.json`. Check the wrapper, two script pins, historical source hash, queue history and release. Stop on pause, discrepancy, missed control, ambiguous extraction, source drift or timeout. Preserve any STOP. No retry.

Use the [pinned wide source](https://github.com/JSchoreels/anki-rwkv/blob/bf5c05cd15f21cb2c03c694f453fd78987e96621/rwkv/model/exact_group_norm.py) only. Check 64 channels and four groups at 128, 129, 511, 512, 513 and 102,600 rows. The 128-row case is a synthetic boundary because the real dispatch there uses native gradients. Require 4,096 unique partial slots and 32 ordered reads per output across 128 outputs in each layout. Check both row paths and all channel and group indices. Require six effective faults. No compilation, CUDA, timing or device admission. This checks address arithmetic in the pinned candidate only.

**Outcome, December 20.** Wide Tiny normalization addresses (002879-w02address) matched all 4,096 distinct partial slots and 32 ordered reads per output for 128 outputs in each of six synthetic layouts. Both row paths matched the channel and group references. All six injected faults were rejected. Receipt SHA256 `50fa44bf0e19cfe703797dbf221b6d989cae0be49c7a4a1da4679ce17a1aff79`. This verifies the pinned address expressions only. Numerical equality, memory use and speed remain unmeasured. Keep device work on hold.

## Wide Tiny normalization launch arguments (W02-ABI)

Run the [host argument check](../../scripts/check_w02_abi.py) once under the detached cpu-heavy lane, one numerical thread, five minutes reserved with a 275-second worker limit. The private runbook `artifacts/factory-page/codex/w02-abi/fixtures.py` records the generated ticket and terminal status in `queue.log` and the receipt in `passed.json`. Check the wrapper digest, two scripts, prior address receipt, historical source hash, terminal history and release. Stop on pause, discrepancy, missed control, source drift or timeout. Preserve any STOP. No retry.

Use distinct inert pointers above 32 bits for the host backward path at bf5c05cd with four groups and 64 channels. Verify FP32 and BF16 at 128, 129, 511, 512, 513 and 102,600 rows. Require two native fallbacks and 20 intercepted wide calls over 12 cases. Check both signatures, contiguous gradient ownership, FP32 scratch, scalar widths and separate affine outputs. Reject 80 injected faults. This decides whether host binding repairs are needed before future device review. No compilation, GPU work, timing or numerical claim.

**Outcome, December 20.** Wide Tiny normalization launch arguments (002907-w02abi) passed all 12 FP32 and BF16 host cases. Both 128-row cases took the native fallback. All 20 intercepted wide calls used the expected arguments and scratch ownership. All 80 injected faults were detected. Retain the host path for future review. No compilation, device, timing or numerical agreement claim. Receipt `5c6b82d6b8eff02bb9d0961bde0d79206761362df3d16f45f917be0daf05ee6f`. No rerun.
