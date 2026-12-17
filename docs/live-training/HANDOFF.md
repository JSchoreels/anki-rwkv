# Public Instant training

Use the [registered protocol](../FACTORY_LIVE_RESERVE.md) and [operating rules](../FACTORY_GRAPH.md#rolling-reserve-and-automatic-dispatch). The operator activated one local watchdog on December 17. Only the automatic dispatcher can start these packets. A stop, incomplete output or ambiguous launch requires reconciliation before further action. Never manually start a second copy.

## Ticket and output checks

Each private packet is in the operator directory under `approved/<ID>/`. The dispatcher launches the pinned `run.py`. Read the FIFO ticket from `queue.log`. Compare it with the unique start receipt, `admitted`, `executed`, `inputs.json`, queue exit and `complete.json`. Check the payload against the approved protocol, source and starting weights. Preserve every diagnostic artifact locally. The paths below for full passes are relative to the isolated filtered training checkout.

- **Tiny grade retention (SM233-EXTRA, 002701-sm233)** started automatically on December 17 at 18:58 Brussels. The operator verified the reservation and guard. Require the saved mixed two-pass Tiny weights, K=0.2, seed 2026, 5,500 visits, 2,750 steps, 222,996,818 reviews and 186,745,172 Instant labels. Check `extra/result.json` and `extra/master.pth` in the packet. Estimate 45 GPU minutes, cap 65.
- **Small live grade weighting (SM234)** consists of full grade weight (SM234-STOCK), 20% (SM234-MIX) and 50% (SM234-MID). Estimate 674 GPU minutes each, cap 840 each. Verify the matched starting point, full order, masks and optimizer continuation on both passes. A failure holds related arms.
- **Tiny lower grade weight (SM235-LIGHT)** uses 10% and the matched filtered order. Estimate 296 GPU minutes, cap 380. Preserve the earlier controls.

For each two-pass arm read `artifacts/small-model/<lowercase-ID>-p1/` and the matching `-p2/`. Compare `protocol.json`, `decay.json`, and the files `result.json`, `updates.jsonl`, `master.pth` and `optimizer.pth` under `expertium/E89-F65e-F77a/`. Require 22,006 updates and 579,585,986 presentations per pass. Check both digests before continuing from the first pass. Do not treat training completion as an accuracy result.

## Recovery

Check live claims, packet hashes, heartbeat and work identity before touching a service. A missing pulse alone never justifies a new job. Keep existing completion events and the hourly fallback. The [watchdog procedure](../FACTORY_GRAPH.md#rolling-reserve-and-automatic-dispatch) describes pauses, stops and incident handling. Do not admit scoring without separate review. No release, donor training or scheduling change.

## Independent CPU reserve

The answer-time loader memory check (TIME-PEAK) uses the detached runbook `artifacts/factory-page/codex/timepeak.py launch` from main. Read its one queue ticket in `timepeak/queue.log` beside the runbook. The runbook reserves the heavy CPU lane for an estimated three minutes, hides the GPU and runs one isolated synthetic case at a time. Compare ordinary and verified reads at 9, 512, 8,192, 65,536 and 262,144 rows. Accept `timepeak/receipt.json` only with matching masks, plans, priors, features and labels at every size and release of every verified bundle. Report Python allocation and process memory separately. No real inputs, training, speed measurements or changes to the active packets. Preserve failures and check the queue before any recovery.

The loader check (002705) passed all five comparisons and released all five bundles. At 262,144 synthetic rows, the verified payload occupied 25,192,628 bytes. Peak traced Python allocations increased from 411,123,909 to 436,320,507 bytes. Traced allocations after dropping the output were 18,797 and 23,171 bytes respectively. Arrow pool growth was zero. These observations cover the isolated worker only. Allocator reuse makes process memory changes inconclusive.

The lossless Tiny snapshot replay (T24-SNAPSHOT-REPLAY) uses the detached `artifacts/factory-page/codex/tinyreplay.py launch` runbook from main. Read the CPU ticket and output in `tinyreplay/queue.log` and `tinyreplay/receipt.json` beside it. Estimate three minutes in the heavy CPU lane. Check 12 synthetic cases across 64, 256 and 1,024 entities. Vary changed counts through full replacement, membership, base identity and corruption. Verify exact reconstruction and fallback. An existing base is required for incremental writes. Do not infer net storage savings, native performance or real churn. No format edits or real collection access.

The Tiny replay (002707) passed 8,130 synthetic round trips and rejected 96 invalid changes. With an existing base, equal-size replacements and no change in membership, the difference between incremental and full bytes was 64 minus the bytes of unchanged records. One unchanged record was enough to save write bytes at all tested sizes. Fall back to the full map on complete replacement. Keeping both the base and edits costs more storage.

The wide Tiny normalization gradient reference (W02-GRAD) runs via detached `artifacts/factory-page/codex/widegrad.py launch` from main. Read the CPU ticket and output in `widegrad/queue.log` and `widegrad/receipt.json` beside it. Estimate four minutes on one CPU thread in the heavy CPU lane. Require 16 synthetic row counts including the native boundary and both saved extremes, 64 channels in four groups, both FP32 and BF16, exact parameter gradient bits and rejection of reversed accumulation and omitted tails where applicable. Stop at the first mismatch. This is a CPU arithmetic check only. No timing, GPU run or source change is authorized by this check.

Wide Tiny gradients (002709) matched across all 32 synthetic FP32 and BF16 cases through 102,600 rows. All 32 order reversals and 22 applicable tail omissions were detected. Device behavior remains untested.

The invented live contrast checks used paired user draws, pooled losses and the four-grade minus binary sum for the conditional component. A simulated upper bound of −0.005% at 95% became +0.005% at 97.5%. The full-pass rule still requires the source of the calibration threshold. Keep scoring closed. Independent compatibility work covers the saved Tiny control, without new scoring.

The independent two-pass receipt check (LIVE-LINEAGE) uses the detached `artifacts/factory-page/codex/lineage.py launch` runbook from main. Read the CPU ticket and output in `lineage/queue.log` and `lineage/receipt.json` beside it. Estimate three minutes in the heavy CPU lane. Use fabricated receipts for all four full-pass arms and two 22,006-update streams per arm. Require matching order across arms and rejection of all 47 injected faults per arm, including master and optimizer changes, incorrect arm, broken offsets and changed updates. This tests the checker only. No live outputs, launcher changes or scoring.
