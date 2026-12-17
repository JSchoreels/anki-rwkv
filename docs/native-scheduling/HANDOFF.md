# Isolated scheduling checks for build 126

Scope follows [the synthetic authorization (D-1217-06)](../decisions/DECISIONS-full.md#d-1217-06---test-big-and-small-in-isolated-scratch-you). Only invented inputs are permitted. Test copies use the locked offline toolchain and separate build targets. Never modify or run the baseline. No production, collection, donor, training or release work.

## Session inputs and stable due counts · December 17

The [scheduling priority](../decisions/DECISIONS-full.md#d-1217-11---put-session-inputs-and-stable-due-counts-first-you) takes precedence. No new GPU study, fitting, deployment or scoring of new examples.

- Near-threshold accuracy (DUE-NEAR, 002723) used the closed Causal Small (SM232) scores. In the 80–84% band chosen by no-session last-answer recall, six inputs versus none changed controlled question-time LogLoss by −0.001136 [−0.001638, −0.000637] and last-answer loss by +0.000480 [+0.000308, +0.000727]. The 289,367 events came from 127 histories. We resampled all 128 histories in pairs 2,000 times with seed 20261217. Both signs persisted after excluding overlapping timestamps.
- Idle movement (DUE-MOTION, 002724) used the same saved prefix pools. With six inputs, 12 refreshes swapped members without changing the count, and 15 changed the first card without changing membership. The earlier [gap-only diagnostic](../SMALL_IDLE_TIMING.md) isolated one feature on a different checkpoint. Moving clocks here change multiple features.
- Small anchored queue (DUE-SMALL, 002725) uses the offline isolated test target. Under the local operator directory use due-small/queue.log and queue.err. Under the build 126 scratch directory inspect ds1/report.json, passed.json, test.log and trace.json. Verify queue exit and all pins before reading outcomes. Compare the three thresholds, 14 offsets, six candidates and four recovery paths. Keep actual guard expiry separate. Big dynamic targets and the policy decision remain pending.

## Receipts

All paths below are relative to the private scratch root recorded in the operator handoff. The labels identify artifacts without disclosing machine paths. The queue is authoritative. Check for an existing ticket before any transition.

- **Big baseline (002682-big-binary)** ran the build-only launcher `big-binary.py` under the heavy CPU claim. Check `queue.log`, `queue.err`, `b/start.json`, `b/cargo.log`, `b/messages.jsonl` and `b/report.json`. The unmodified Big test executable compiled offline in 189 seconds. All 2,918 copied blobs matched, the descriptor matched and the Small feature was absent. The executable was never invoked. The initial local handoff was missing from the tracked record. This entry corrects that omission.
- **Big synthetic adapter (002684-big1)** runs the isolated compile launcher `big1.py` under the heavy CPU claim. Check `big1-queue.log`, `big1-queue.err`, `big1/start.json`, `big1/cargo.log`, `big1/messages.jsonl` and `big1/report.json`. Require a clean exit and unchanged baseline digest, descriptor and model identity before testing. Verify the copied adapter hash and no Small feature. No test execution as part of compilation.

## Native synthetic results on December 17

The Big connection check (002687-bigprobe) passed all 16 traces. The Big clock sweep (002688-bigclock) passed all 360 scenarios and 2,880 traces. The runbook step names are `bigprobe` and `bigclock`. At 82%, the same four cards remained eligible and the first card stayed first, but the eligible cards appeared in four different orders over ten minutes. Six invented cards and 18 answers. Explicit and resident native state paths matched through restores. Desktop integration and real-world recall remain unverified. Timing excluded due to a filesystem scan.

The Small test build (002689-small1) uses the separate `small1` step, including `small1-queue.log`, `small1-queue.err`, `small1/cargo.log`, `small1/messages.jsonl` and `small1/report.json`. Check the Small feature and verify all three model hashes. Confirm six-bit states in the synthetic test before reporting parity.

## Gated continuation

The operator runs the synthetic test runbook one step at a time. Each step uses its own CPU claim and writes the actual ticket in `<step>-queue.log`. Check the corresponding `<step>-queue.err` and `<step>/report.json`. For compilation retain `<step>/cargo.log` and `<step>/messages.jsonl`. For synthetic executions retain `<step>/trace.json` and `<step>/test.log`. Stop on any failed check. Record the first mismatch before changing code. Do not retry an identical step.

1. For Big Instant (SM188), check matching explicit and resident native state routes, exact candidate identities, targets and restored scores on a fixed synthetic prefix. Only after this check compare the three clock modes through ten minutes. Separate these backend paths from full desktop integration.
2. For Small, preserve independent prior Instant (SM113), current Instant (SM205) and Curve state. Check updates, restoration and missing pre-query states against controls. Keep the synthetic result distinct from training parity and prediction accuracy.
3. Record only aggregates publicly. Preserve the existing release hold and use the standard event workflow.

## Synthetic receipts · December 17

Big clock sweep (002688) matched 2,880 native traces across 360 scenarios. At 82% the four eligible cards and first choice stayed fixed while four orders occurred. Exclude timing because a filesystem scan overlapped the checks. Desktop integration remains unverified.

Small synthetic runtime (002692) passed after the isolated Small build (002689). Prior Small (SM113), live Small (SM205) and Small Curve (SM195) used six-bit state. The live pair stayed unchanged through 18 updates and 18 restores. An independent decoder matched 108 available vectors and 82 expected absences on 38 cold and warm reads. Matching training inputs and accuracy remain open.

Adding the prior runtime cost 86,198 serialized bytes alongside 172,998 bytes for the live pair. Debug CPU medians were 2.65 ms extra per update alongside 5.12 ms for the live pair, 2.51 ms to score prior Instant, 15.13 ms to score the live pair and 2.94 ms to restore. These synthetic timings do not establish full rollback cost, multi-card ordering latency or desktop performance. No release or production change.
