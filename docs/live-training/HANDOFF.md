# Public Instant training

Use the [registered protocol](../FACTORY_LIVE_RESERVE.md) and [operating rules](../FACTORY_GRAPH.md#rolling-reserve-and-automatic-dispatch). The operator activated one local watchdog on December 17. Only the automatic dispatcher can start these packets. A stop, incomplete output or ambiguous launch requires reconciliation before further action. Never manually start a second copy.

## Ticket and output checks

Each private packet is in the operator directory under `approved/<ID>/`. The dispatcher launches the pinned `run.py`. Read the FIFO ticket from `queue.log`. Compare it with the unique start receipt, `admitted`, `executed`, `inputs.json`, queue exit and `complete.json`. Check the payload against the approved protocol, source and starting weights. Preserve every diagnostic artifact locally. The paths below for full passes are relative to the isolated filtered training checkout.

- **Tiny grade retention (SM233-EXTRA, 002701-sm233)** started automatically on December 17 at 18:58 Brussels. The operator verified the reservation and guard. Require the saved mixed two-pass Tiny weights, K=0.2, seed 2026, 5,500 visits, 2,750 steps, 222,996,818 reviews and 186,745,172 Instant labels. Check `extra/result.json` and `extra/master.pth` in the packet. Estimate 45 GPU minutes, cap 65.
- **Small live grade weighting (SM234)** consists of full grade weight (SM234-STOCK), 20% (SM234-MIX) and 50% (SM234-MID). Estimate 674 GPU minutes each, cap 840 each. Verify the matched starting point, full order, masks and optimizer continuation on both passes. A failure holds related arms.
- **Tiny lower grade weight (SM235-LIGHT)** uses 10% and the matched filtered order. Estimate 296 GPU minutes, cap 380. Preserve the earlier controls.

For each two-pass arm read `artifacts/small-model/<lowercase-ID>-p1/` and the matching `-p2/`. Compare `protocol.json`, `decay.json`, and the files `result.json`, `updates.jsonl`, `master.pth` and `optimizer.pth` under `expertium/E89-F65e-F77a/`. Require 22,006 updates and 579,585,986 presentations per pass. Check both digests before continuing from the first pass. Do not treat training completion as an accuracy result.

## Archived order reference (LIVE-ORDER)

On December 17 both archived Filtered Tiny (SM226) arms matched the public training schedule across 88,024 update records. Each pass had 8,000 histories, 22,006 updates, 579,585,986 presentations and 503,568,522 Instant labels. Both archives agreed on the seven order fields in the launcher. Independent checks reconstructed the second shuffle, chunk starts and lengths, seeds and continuous learning rates.

Before accepting each finished arm, recompute each pass order from its update log and compare with both the frozen local reference and the launcher receipt. Stop on a changed reference or mismatch. Agreement only covers the logged fields. Verify checkpoint and optimizer continuity separately. Label counts cannot establish mask identity.

Use the template update counter when checking continuation. Small starts at 772,730 and should finish its passes at 794,736 and 816,742. Tiny starts at 905,198 and should finish at 927,204 and 949,210. The per-pass log numbers steps from one. The archived Tiny run confirms these conventions. The local receipt reader requires a unique successful queue exit before opening training outputs. It accepted four temporary packet layouts and rejected 96 injected faults including offset resets. Actual outputs still require review.

## Tiny grade retention review · December 17

Tiny grade retention (SM233-EXTRA, 002701-sm233) completed in 46m57s. The automatic dispatcher started the Small full-grade control (SM234-STOCK, 002717-sm234) at 19:45 Brussels. The GPU and training-source reservation, launch pins, start, admission, execution and input receipts match the Small packet. Read its pass-one and pass-two artifacts using the paths above. Estimate 674 GPU minutes with an 840-minute cap. Preserve ordinary automatic dispatch and separate score admission.

For Tiny the base, wrapper and output digests matched, with fresh AdamW on the pinned extra-pass source, seed 2026 and 55 ordered progress marks. The saved K=0 control and K=0.2 candidate had 500 then 5,000 training visits, 2,750 updates, 222,996,818 presentations and 186,745,172 labels each. The recorded counts do not prove equality of training masks. The grade alignment check demonstrates why saved binary labels alone cannot authenticate grade loss. Hold scoring pending authenticated per-event grade evidence and a separate scoring decision. No final accuracy comparison, promotion or control rerun.

The parallel-window planner (SM23-LANES, 002716) preserved all indices across 176 invented lengths. Eight lanes of 8,192 versus one of 32,768 introduce another carry boundary at 8,193, change update membership at 32,769 and reorder indices at 73,729. Four lanes preserve update counts but first change membership at 40,961. These layouts cannot serve as drop-in speed comparisons.

## Small grade weighting · December 18

The Small full-grade control (SM234-STOCK, 002717-sm234) completed in 11h15m09s. Both passes matched the archived update order and counts above. The source, initial weights, Muon continuation and recorded checkpoint hashes passed verification. The logs do not establish per-event mask identity or model quality.

Small with 20% grade weight (SM234-MIX, 002728-sm234) finished at 18:13:24 Brussels after 11h12m59s. Both passes matched the full-grade control on starting parameters for the arm, trainer revision, input protocol, 34 common options and update order. Each arm continued from its own first-pass weights and Muon state. Both checkpoint pairs matched the recorded hashes. A dashboard check briefly retired the live ticket in error. The same process continued with restored claims and exited successfully, releasing both claims. No restart or second run was needed. Event-level mask identity remains unverified. No scoring or accuracy conclusion.

Small with 50% grade weight (SM234-MID, 002737-sm234) completed at 05:26:39 Brussels on December 19 after 11h13m16s. Both passes matched the frozen order and counts. Across the three arms, starting parameters, protocol, trainer revision, runtime configuration and all 34 shared options agreed. Each arm resumed its own parameters and Muon state. The final update counter reached 816,742.

The Small training review (SM234-REVIEW) is complete. Hold scoring. The logged counts cannot establish which individual reviews contributed to the loss. Require matched event masks, authenticated four-grade labels, a fixed scoring precision and an applicable calibration limit before separate scoring approval. No accuracy or speed conclusion.

## Tiny 10% training · December 19

Tiny with 10% grade weight (SM235-LIGHT, 002744-sm235) ran from 05:26:40 to 10:24:08 Brussels on December 19. It used 297.48 GPU minutes against an estimate of 296 and a cap of 380. The start, admission, execution and input receipts matched the approved packet. Both passes matched the archived full-grade and 20% Tiny controls on starting parameters for the arm, runtime configuration, update order and label counts. The only intended option change was grade weight.

The second pass started from the first pass’s trained parameters. Checkpoint and optimizer file hashes matched the receipts. Both saved models reproduced their reported parameter hashes. The 210 model tensors, 97 AdamW states and 77 Muon states matched the control layouts. AdamW counters reached 22,006 then 44,012. These checks cannot independently prove restoration of every optimizer value.

The Tiny training review (SM235-REVIEW) is complete. Hold scoring. Counts alone cannot identify the reviews used for training or authenticate four-grade labels. A comparison would need matched event evidence and a separately approved scoring protocol for all three endpoints before the extra pass. Existing exports cover later endpoints. No accuracy, speed or release verdict. All five approved training packets have finished.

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

All four invented lineage arms (002711) rejected 47 faults each. Historical Tiny extra-pass dumps contain review identities and binary labels in the eight-bit low-rank format. A binary match cannot authenticate four grades. Prior Small scheduling protocols used a 0.005 tolerance for absolute bias and ten-bin calibration error at the answer boundary. Its applicability to live Instant comparisons has not been established. Keep actual scoring separate.

The synthetic grade alignment check (SM233-ALIGN) uses the detached `artifacts/factory-page/codex/gradejoin.py launch` runbook from main. Read the CPU ticket and output in `gradejoin/queue.log` and `gradejoin/receipt.json` beside it. Estimate three minutes in the heavy CPU lane. Exercise the historical benchmark selector at 7b7a86c7 using only invented rows, constant placeholder probabilities and in-memory exports. Across 723 artificial streams with non-contiguous keys, require exact reference joins, rejection of ten invalid cases each, and evidence that swapping a passing grade leaves the binary projection identical. These artificial streams convey no model quality evidence. Never read a real prediction or change the scorer under this check.

The synthetic grade join (002714) aligned 8,036,802 fabricated events. All 723 passing-grade swaps left binary exports unchanged. The independent grade reference rejected all 7,230 invalid cases. Do not use a binary match as evidence for grade alignment.

The parallel window feasibility check (SM23-LANES) uses the detached `artifacts/factory-page/codex/windowcheck.py launch` runbook from main. Read the CPU ticket and outputs in `windowcheck/queue.log` and `windowcheck/receipt.json` beside it. Estimate one minute in the heavy CPU lane. Exercise the pinned strided planner at 5bacb654 on 176 synthetic lengths. Compare one window of 32,768 reviews with four or eight windows of 8,192. Require every invented index exactly once, continuous ordering within each lane, correct update offsets and seeds. Report changes to carry boundaries, update membership and ordering separately. No training, GPU use, timing or speed inference.

## Tiny snapshot retention (T24-RETENTION)

Run the [rolling storage check](../../scripts/check_t24_retention.py) once under the detached cpu-heavy lane, one numerical thread, five minutes reserved with a 275-second worker limit. The private wrapper `artifacts/factory-page/codex/t24-retention/fixtures.py` records the generated ticket and terminal status in `queue.log` and the receipt in `passed.json` in the same directory. Check the source pin, earlier replay receipt, queue history and release. Stop on pause, unexpected recovery, missing rejection, discrepancy or timeout. No retry.

Compare 25 synthetic snapshots of 16 cards and eight shared notes, including a deletion, reappearance and rank changes. Use opaque equal-rank paired payloads sized against the three earlier 64-entry controls. Update either a small subset or every remaining card. Keep the latest one, four or eight recovery points. Compare full copies with complete bases every four or eight points and patches from each previous point, falling back to full copies when a patch is no smaller. Include dependencies older than the recovery window. Verify each retained point byte for byte after pruning and inject missing and damaged base and patch records.

Count serialized bytes after pruning and at replacement before reclaiming old objects. Report maximum replay depth and how often the chain is smaller than the full copies. Exclude external indexes, reference copies, temporary encodings, native workspaces and filesystem overhead. No real histories, native format changes, timing or device use.

**Outcome, December 20.** Tiny snapshot retention (002851-t24retention) passed 1,746 byte comparisons and rejected 468 missing or corrupt links across 18 cases. The table shows maxima in serialized bytes for sparse updates over 25 steps. Each entry gives retained bytes after pruning and replacement bytes before pruning, respectively.

| Recovery points | Full copies | Base every four | Base every eight |
| ---: | ---: | ---: | ---: |
| 1 | 29,116 / 58,232 | 38,398 / 67,514 | 50,774 / 79,890 |
| 4 | 116,464 / 145,580 | 73,702 / 76,796 | 82,407 / 85,501 |
| 8 | 232,928 / 262,044 | 109,796 / 112,890 | 94,783 / 97,877 |

Both patch strategies used fewer retained bytes on 24 of 25 sparse steps when keeping four or eight recovery points. Maximum replay depth was three or seven patches. With just the latest point, neither saved space. Dense updates always fell back to full copies. Keep full copies for those cases. The sparse eight-point saving of 59.3% concerns maximum retained bytes only. No native storage, workload or performance inference. Receipt SHA256 `c093b78fa058f78909d6b70195e5a7387021a91fcb20dfcf080f3bba03ac7f38`.

## Newest-first Tiny snapshots (T24-REVERSE)

Run the [newest-first comparison](../../scripts/check_t24_reverse.py) once under the detached cpu-heavy lane, one numerical thread, five minutes reserved with a 275-second worker limit. The private runbook `artifacts/factory-page/codex/t24-reverse/fixtures.py` records the generated ticket and terminal status in `queue.log` and the receipt in `passed.json`. Check the wrapper, two sources, prior receipt, queue history and release. Stop on pause, discrepancy, missed fault, timeout or dependency on native changes. No retry.

Compare 25 synthetic snapshots under sparse, dense and alternating updates. Keep four or eight recovery points. Periods one, four and eight denote full copies and two forward intervals. Period zero keeps the latest point complete and patches backward, reusing an existing full point when a patch is no smaller. Use the earlier sparse and dense control receipts for recovery evidence. Account for all bytes written, including the initial base and reverse patches. Count old and newly written objects together until commit. Exclude indexes, temporary encoding buffers and filesystem costs. Report replay depth for the latest point and the worst retained point separately.

Require 24 cases, 1,596 new byte-exact restores and rejection of missing, damaged and orphaned dependencies. No timing, real histories, native edits or deployment.

**Stopped, December 20.** Newest-first Tiny snapshots (002859-t24reverse) exited 1. The [original injector](https://github.com/JSchoreels/anki-rwkv/blob/ac7937357180bbf6ea806d5cd83fd80dde989675/scripts/check_t24_reverse.py#L86-L93) tried to remove key `1-oldest`. That key is outside the retained range. The newer dependency is `-(oldest+1)`. The unchanged chain recovered correctly, triggering the test stop. Preserve STOP and the original log, SHA256 `f3c0abdb1e32d9f87c7469dd7b2ee5d810a5b56c5e660428b5eea0db5518c39a`. The source correction checks that the key exists and deletion reduces the map size. No retry or recovery verdict. The earlier forward results stand.

## Shared Tiny records (T24-SHARED)

Run the [direct recovery check](../../scripts/check_t24_shared.py) once under the detached cpu-heavy lane, one numerical thread, five minutes reserved with a 275-second worker limit. The private runbook `artifacts/factory-page/codex/t24-shared/fixtures.py` records the generated ticket and terminal status in `queue.log` and the receipt in `passed.json`. Check the wrapper, two script pins, earlier forward receipt, queue history and release. Stop on pause, unexpected recovery, missed or ineffective fault, source drift, disagreement or timeout. Preserve any STOP. No retry. Leave the failed newest-first check closed.

Compare independent manifests containing ordered record hashes against full copies and the published forward costs on 25 sparse and 25 dense synthetic states with four or eight recovery points. Verify 532 byte-exact restores with no prior manifest access and no unreachable records after pruning. Delete, damage and exchange live records at each restore. Require 1,596 effective rejections. Compare maximum serialized bytes after pruning and during replacement before reclamation, plus replay depth. Count writes for shared and full copies only. Include key, length, payload and manifest bytes, excluding external indexes, temporary buffers and filesystem costs. Park if neither sparse window improves over full copies on both byte measures. No timing, model use, native change or device work.

**Outcome, December 20.** Shared Tiny records (002885-t24shared) restored all 532 synthetic states byte for byte with no prior manifest or patch reads. All 1,596 effective deletions, mutations and exchanges were rejected. After pruning, only referenced records remained. Receipt SHA256 `eafe2d9c04df64d05741efce6b42d6b83b119529f23d5aee8898227a63403cb2`.

Each cell shows maximum retained bytes after pruning and maximum bytes during replacement before reclamation. The [forward controls](#tiny-snapshot-retention-t24-retention) come from the earlier receipt. A base every four or eight steps took up to three or seven patch reads respectively for sparse updates. Dense patches fell back to full copies.

| Updates | Points | Full copies | Base every four | Base every eight | Shared records |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sparse | 4 | 116,464 / 145,580 | 73,702 / 76,796 | 82,407 / 85,501 | 41,278 / 45,076 |
| Sparse | 8 | 232,928 / 262,044 | 109,796 / 112,890 | 94,783 / 97,877 | 56,470 / 60,268 |
| Dense | 4 | 145,264 / 180,067 | 145,264 / 180,067 | 145,264 / 180,067 | 148,336 / 183,875 |
| Dense | 8 | 285,920 / 321,660 | 285,920 / 321,660 | 285,920 / 321,660 | 292,064 / 328,572 |

Across 25 sparse snapshots, records used 89,786 written bytes and manifests used 19,140, totaling 108,926 versus 657,263 for full copies. Dense updates wrote 868,843 record bytes plus 19,140 manifest bytes, totaling 887,983 versus 868,943 for full copies. Both window sizes had the same write totals. At eight points, sparse maximum retained storage fell 75.76% and replacement storage fell 77.00%. Dense maximum retained storage rose 2.15%. Keep full copies for dense updates. Shared records pass the sparse screen pending [interruption testing](../decisions/DECISIONS-full.md#d-1220-30---test-safe-replacement-of-shared-tiny-snapshots-agent). These deterministic serialized sizes exclude external indexes, temporary buffers and filesystem costs. No native implementation or speed claim.

## Safe replacement of shared Tiny snapshots (T24-COMMIT)

Run the [interruption simulation](../../scripts/check_t24_commit.py) once under the detached cpu-heavy lane, one numerical thread, five minutes reserved with a 275-second worker limit. The private runbook `artifacts/factory-page/codex/t24-commit/fixtures.py` records the generated ticket and terminal status in `queue.log` and the receipt in `passed.json`. Check the wrapper digest, three script pins, queue history and release. Stop on pause, discrepancy, missed control, source drift, timeout or lost sparse savings. Preserve any STOP. No retry. Keep the stopped newest-first comparison closed.

Simulate 25 updates each for sparse, dense and alternating changes at four and eight retained snapshots. Alternating changes splice synthetic payloads from independent streams to test storage churn. Both full and shared copies use an atomic root switch and a staging journal. Recover from the committed root alone after each simulated interruption. Require exact old or new windows, repeatable cleanup and no unreachable records after reclamation. Expect 7,796 interruption checks across the six comparisons and 600 rejected faults. Include object keys, lengths, payloads, roots and journal space in maximum retained and replacement bytes. Require shared records to reduce both sparse measures at both windows. Report dense and alternating costs separately. No filesystem durability, native persistence, device or timing claim.

**Outcome, December 20.** Safe replacement of shared Tiny snapshots (002893-t24commit) recovered the exact committed window at all 7,796 simulated interruptions. Cleanup was repeatable and left no unreferenced objects. Both policies rejected every injected fault, 600 in total. Receipt `c069411a642732881ed8eadd7396d50dd576fbf2f243c554dde48e2911f55473`. No rerun.

The first number is maximum retained bytes after cleanup. The second is maximum bytes during replacement. Both policies include object keys, lengths, payloads, the committed root and any staged journal.

| Changes | Points | Protected full copies | Protected shared records |
| --- | ---: | ---: | ---: |
| Sparse | 4 | 116,904 / 146,384 | 42,798 / 47,032 |
| Sparse | 8 | 233,768 / 263,504 | 58,678 / 63,168 |
| Dense | 4 | 145,704 / 180,871 | 152,232 / 188,963 |
| Dense | 8 | 286,760 / 323,120 | 299,816 / 337,808 |
| Alternating | 4 | 143,400 / 179,504 | 116,426 / 121,313 |
| Alternating | 8 | 286,760 / 323,120 | 199,310 / 204,453 |

With eight recovery points, shared records reduced retained and peak bytes by 74.90% and 76.03% for sparse changes and by 30.50% and 36.73% for alternating changes. Dense changes increased both by about 4.55%. Keep full copies for dense updates. Test [targeted reads](../decisions/DECISIONS-full.md#d-1220-34---test-targeted-tiny-snapshot-reads-agent) next. These deterministic storage comparisons assume one atomic root switch in memory. They establish no filesystem durability or performance result.

## Targeted Tiny snapshot reads (T24-LOOKUP)

Run the [synthetic lookup check](../../scripts/check_t24_lookup.py) once under the detached cpu-heavy lane, one numerical thread, five minutes reserved with a 275-second worker limit. The private runbook `artifacts/factory-page/codex/t24-lookup/fixtures.py` records the generated ticket and terminal status in `queue.log` and the receipt in `passed.json`. Check the wrapper digest, four script pins, prior replacement receipt, queue history and release. Stop on pause, discrepancy, missed control, timeout, lost sparse savings or source drift. Preserve any STOP. No retry. Keep the newest-first stop closed.

Use the six [replacement cases](#safe-replacement-of-shared-tiny-snapshots-t24-commit). Compare signed owner lookup against full recovery across every retained generation, including siblings, deleted and reused IDs, absent and duplicate requests. Require 3,192 queries, 750 fault rejections and 114 evicted points rejected. Count root, journal, index and record storage, lookup and payload bytes and object requests. Separate sparse, alternating and dense cases. A targeted read can miss corruption outside the request. The test assumes a trusted root identity and an in-memory object store. No filesystem, latency or native claim.

**Outcome, December 20.** Targeted Tiny snapshot reads (002901-t24lookup) passed 3,192 queries, 750 fault rejections and 114 eviction checks. With eight sparse recovery points, a single card and note used 84.04% fewer bytes than full copies but doubled the number of object requests. The index saved bytes on partial reads across both sparse windows. Full reads cost more. Keep full copies for dense updates.

Maximum retained and replacement bytes include object keys and lengths, root, index and journal where present. The [full-copy and shared controls](#safe-replacement-of-shared-tiny-snapshots-t24-commit) use the same six windows.

| Updates | Points | Indexed retained / peak | Retained change vs full | Peak change vs full |
| --- | ---: | ---: | ---: | ---: |
| Sparse | 4 | 43,566 / 47,992 | −62.73% | −67.21% |
| Sparse | 8 | 60,214 / 64,896 | −74.24% | −75.37% |
| Dense | 4 | 153,000 / 189,915 | +5.01% | +5.00% |
| Dense | 8 | 301,352 / 339,536 | +5.09% | +5.08% |
| Alternating | 4 | 117,194 / 122,265 | −18.27% | −31.89% |
| Alternating | 8 | 200,846 / 206,173 | −29.96% | −36.19% |

Across 172 queries per request type at eight sparse points, full copies read 4,532,424 bytes in 344 requests. Shared copies without an owner index read 4,663,240 in 4,432 requests. Indexed totals below include 253,776 bytes for root and index per row, plus the requested payloads.

| Request | Payload bytes | Total bytes | Requests | Change vs full copies |
| --- | ---: | ---: | ---: | ---: |
| Card and note | 469,784 | 723,560 | 688 | −84.04% |
| Siblings | 683,940 | 937,716 | 860 | −79.31% |
| Scattered | 1,121,888 | 1,375,664 | 1,336 | −69.65% |
| Complete | 4,442,168 | 4,695,944 | 4,432 | +3.61% |

The synthetic reader assumes a trusted current root identity. A partial read missed deliberately damaged untouched records that full recovery rejected. Keep a separate full integrity check. No latency, filesystem durability or native performance claim. Receipt `9de5efb976348c3c8005edad27eefd0c256544d9d2e7034839c5f0c6d8abd67e`. No rerun.

## Tiny snapshot read economics (T24-BREAKEVEN)

**December 20 aggregate review.** For the [eight-point sparse workload](#targeted-tiny-snapshot-reads-t24-lookup), indexed partial reads can save bytes even after paying for extra requests. Complete reads cannot. This is a cost model using the published 172-query totals, with no timing measurement.

Let C be the per-request overhead expressed in equivalent transferred bytes. For example, multiply latency in seconds by effective bytes per second for a serial reader. The full-copy reference costs 4,532,424 + 344C. For each partial workload the saving equals bytes avoided minus extra requests × C. The break-even overhead is the ratio of those two counts.

| Indexed request | Bytes avoided | Extra requests | Break-even C | Extra complete checks at C = 0 | At C = 1,024 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Card and note | 3,808,864 | 344 | 11,072.28 | 81.11% | 37.43% |
| Siblings | 3,594,708 | 516 | 6,966.49 | 76.55% | 33.21% |
| Scattered | 3,156,760 | 992 | 3,182.22 | 67.22% | 23.18% |
| Complete | −163,520 | 4,088 | None | None | None |

The final columns are break-even ratios of additional complete reads to partial reads, assuming the same query mix and no cache reuse. Divide the remaining saving by 4,695,944 + 4,432C, the cost of a complete indexed workload. One extra complete read per partial read erases every saving even at zero overhead. Keep integrity verification independent. Neither example prescribes its frequency. Shared copies without an index also lose on both bytes and requests for complete reads.

For dense changes, the [eight-point full copies](#safe-replacement-of-shared-tiny-snapshots-t24-commit) retain 286,760 bytes against 301,352 indexed, a 14,592-byte disadvantage before read costs. Keep full copies for dense storage. Dense partial and complete read totals are absent from the published table, so neither dense request threshold can be estimated. Do not substitute retained bytes for read traffic. Native latency, caching and concurrency remain unmeasured.

## Tiny storage crossover (T24-STORAGE-CROSSOVER)

**December 20 arithmetic review.** For minimum retained bytes after cleanup, compare protected full copies and shared records. Adding owner IDs to the shared manifest always adds bytes. Its benefit is [targeted reads](#tiny-snapshot-read-economics-t24-breakeven), which have a separate cost.

Use the [committed root and object overhead](../../scripts/check_t24_commit.py), [full record encoding](../../scripts/check_t24_retention.py), [shared manifest](../../scripts/check_t24_shared.py) and [owner index](../../scripts/check_t24_lookup.py). Assume collision-free object keys. For W retained generations, count each distinct snapshot only once in the store. Let S be the number of such snapshots, N their total owner entries and U their distinct records. For each distinct record j, let mⱼ count appearances across distinct snapshots and Bⱼ equal 12 plus its payload length. A length or content change creates a different record even for the same owner.

| Format | Retained bytes after cleanup |
| --- | --- |
| Common overhead H | 40 + 64W + 40S |
| Full | H + Σ mⱼBⱼ |
| Shared | H + 32N + 36U + Σ Bⱼ |
| Indexed | H + 40N + 36U + Σ Bⱼ |

One repeated snapshot adds a 64-byte root entry when extending the window, with no new objects. The record bytes saved by reuse, Σ (mⱼ − 1)Bⱼ, must exceed 32N + 36U for shared to beat full. For indexed the threshold is 40N + 36U. Equality is a tie. Use actual record lengths, especially across a rank change.

| Synthetic changes | Retained points | Full minus shared | Indexed minus shared | Full minus indexed |
| --- | ---: | ---: | ---: | ---: |
| Sparse | 4 | 74,106 | 768 | 73,338 |
| Sparse | 8 | 175,090 | 1,536 | 173,554 |
| Dense | 4 | −6,528 | 768 | −7,296 |
| Dense | 8 | −13,056 | 1,536 | −14,592 |
| Alternating | 4 | 26,974 | 768 | 26,206 |
| Alternating | 8 | 87,450 | 1,536 | 85,914 |

Differences are between the published maxima for [protected snapshots](#safe-replacement-of-shared-tiny-snapshots-t24-commit) and [indexed snapshots](#targeted-tiny-snapshot-reads-t24-lookup). Each index premium matches eight bytes times 24 owners per point. At eight points the dense premium for shared is exactly 192 × (32 + 36), the no-reuse cost. At eight sparse points the protected shared maximum is 74.90% smaller than full. Separate maxima need not occur at the same generation. Without a particular window's multiplicities and lengths, stop at the formula. No population frequency, latency, migration or peak-space conclusion.

## Tiny replacement peak space (T24-PEAK)

For each [atomic switch](../../scripts/check_t24_commit.py#L79-L106), let O and P be the old and planned roots, each 40 bytes plus 64 per entry. Hold the union of old and proposed objects, charging 36 bytes plus payload once per distinct object. Add max(len(O), len(P)) for the committed slot and 32 + len(P) for the staging journal. This covers both sides of the switch before reclamation. The [indexed version](../../scripts/check_t24_lookup.py#L82-L98) includes eight bytes per owner entry beyond the shared manifest. Reused records and duplicate manifests count once in the union. A reclaimable object still occupies space until cleanup.

The first three columns of differences below give the excess of maximum replacement bytes over maximum retained bytes for each policy. The final column compares the two peak maxima. All use the [six published windows](#targeted-tiny-snapshot-reads-t24-lookup).

| Changes | Points | Full excess | Shared excess | Indexed excess | Indexed peak minus shared peak |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sparse | 4 | 29480 | 4234 | 4426 | 960 |
| Sparse | 8 | 29736 | 4490 | 4682 | 1728 |
| Dense | 4 | 35167 | 36731 | 36915 | 952 |
| Dense | 8 | 36360 | 37992 | 38184 | 1728 |
| Alternating | 4 | 36104 | 4887 | 5071 | 952 |
| Alternating | 8 | 36360 | 5143 | 5327 | 1720 |

A capacity between maximum retained (inclusive) and peak (exclusive) fits every cleaned window but fails at least one replacement. At eight sparse points the indexed version needs 60,214 bytes retained and 64,896 at peak. A 64,000-byte store falls short by 896. Differences of maxima cannot identify a particular generation's temporary allocation. The four-point premiums vary by eight bytes, so assuming five full 24-owner manifests at every switch would be unsafe. Stop at these bounds without per-generation inventories. No rerun, migration or filesystem claim.
