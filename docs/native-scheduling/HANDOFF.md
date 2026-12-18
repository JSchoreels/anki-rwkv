# Isolated scheduling checks for build 126

Scope follows [the synthetic authorization (D-1217-06)](../decisions/DECISIONS-full.md#d-1217-06---test-big-and-small-in-isolated-scratch-you). Only invented inputs are permitted. Test copies use the locked offline toolchain and separate build targets. Never modify or run the baseline. No production, collection, donor, training or release work.

## Small choices over 200 reviews (DUE-200) · December 18

The isolated replay (002732-due200) started at 09:53 Brussels on the heavy CPU lane with a 40-minute limit. Only the gap input on native Small Instant (SM205) queries changes between zero and five seconds. Each side ranks all remaining cards out of 320, choosing the lowest recall first with card ID as the tie break. Each answer updates its own session. The response is fixed per card and the clocks are fixed per position. All remaining cards qualify for this primary comparison. At 82%, follow each sequence only until its first empty set or the 200th answer.

The local runbook and queue logs are under `artifacts/factory-page/codex/due-200/` in main. See `design.md`, `run.py`, `replay.rs`, `queue.log` and `queue.err`. Native evidence lives under `artifacts/stable-due-count/126-check/d200/` in `report.json`, `test.log`, `trace.json` and `passed.json`. Preserve the original ticket and stop on incomplete evidence.

The single ticket exited successfully after 737.6 seconds including compilation. The pinned verifier (`verify.py final`) has run. Use the existing `result.json` beside it. The two paths started with 2,109 identical warm-up answers. Each path scored 44,100 candidates over 200 choices. No minimum score ties occurred.

| Answers | Cards in both sets | Cards unique to each set | Same card in the same position |
|---:|---:|---:|---:|
| 1 | 1 | 0 | 1 |
| 10 | 7 | 3 | 7 |
| 50 | 33 | 17 | 8 |
| 100 | 76 | 24 | 8 |
| 150 | 133 | 17 | 8 |
| 200 | 191 | 9 | 8 |

The fourth choice differed. The cumulative sets never became identical again, although they shared 95.5% of cards by the end. Of the 191 shared cards, 183 moved to a different position. Nine replacements would turn one final set into the other.

With the 82% threshold alone, the zero-second path started with 58 eligible cards and first emptied after four answers. The five-second path started with 108 and first emptied after twelve. Those shorter sessions shared three cards. After the first empty set, continuing requires the forced eligibility used in the primary comparison. The 200-card result applies only to that comparison. One invented session cannot establish a typical effect or achieved retention.

## Session inputs and stable due counts · December 17

The two saved-data analyses are complete. Under the local operator directory, read due-near/result.json for near-threshold accuracy (002723) and due-motion/result.json for movement (002724). Verify their source hashes against due_near.py and due_motion.py respectively. Preserve these files without another run. This corrects the missing output locations in the original publication.

The [scheduling priority](../decisions/DECISIONS-full.md#d-1217-11---put-session-inputs-and-stable-due-counts-first-you) takes precedence. No new GPU study, fitting, deployment or scoring of new examples.

- Near-threshold accuracy (DUE-NEAR, 002723) used the closed Causal Small (SM232) scores. In the 80–84% band chosen by no-session last-answer recall, six inputs versus none changed controlled question-time LogLoss by −0.001136 [−0.001638, −0.000637] and last-answer loss by +0.000480 [+0.000308, +0.000727]. The 289,367 events came from 127 histories. We resampled all 128 histories in pairs 2,000 times with seed 20261217. Both signs persisted after excluding overlapping timestamps.
- Idle movement (DUE-MOTION, 002724) used the same saved prefix pools. With six inputs, 12 refreshes swapped members without changing the count, and 15 changed the first card without changing membership. The earlier [gap-only diagnostic](../SMALL_IDLE_TIMING.md) isolated one feature on a different checkpoint. Moving clocks here change multiple features.
- Small anchored queue (DUE-SMALL, 002725) uses the offline isolated test target. Under the local operator directory use due-small/queue.log and queue.err. Under the build 126 scratch directory inspect ds1/report.json, passed.json, test.log and trace.json. Verify queue exit and all pins before reading outcomes. Compare the three thresholds, 14 offsets, six candidates and four recovery paths. Keep actual guard expiry separate. The results below close these checks.

### Movement by starting distance

Six-input Small, 82% target, 14 idle refreshes over ten minutes. Each card belongs to the band set at the last answer. Entries and exits are transitions. Cards crossing and reversing count each card once. First changes count the former first card on transitions where both queues were nonempty.

| Initial distance in percentage points | Cards | Crossed | Reversed | Entries | Exits | Former first changed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Up to 0.5 | 140 | 73 | 4 | 66 | 11 | 2 |
| Above 0.5 through 2 | 357 | 185 | 11 | 176 | 20 | 2 |
| Above 2 through 5 | 726 | 281 | 28 | 270 | 39 | 0 |
| Above 5 | 15,057 | 222 | 28 | 211 | 39 | 28 |

At five seconds 67 of 128 histories had changed count at least once. By ten minutes 83 had changed and 11 had reopened. No-session Small still changed counts in 43 histories over ten minutes. Holding only the session gap cannot freeze every elapsed clock. Training arms and the published gap-only control use different weights, so differences between them cannot isolate one causal feature.

Across 289,367 observed outcomes in the primary band, using all six inputs at the last answer reduced the share of due-but-recalled events by 4.51 percentage points and increased deferred-but-forgotten events by 1.11 points versus no sessions. At question time the changes were +0.26 and −0.43 points. Pooled ten-bin calibration error rose from 0.657% to 0.933% at the boundary and fell from 0.604% to 0.420% live. Single recorded grades do not determine the ideal review time or the outcomes of unshown alternatives.

### Small replay, saved Big traces and policy decision

- Anchored Small (DUE-SMALL, 002725) passed. Under the build 126 scratch directory see ds1/verified.json. The isolated native test checked six cards after 18 invented answers, three targets, 14 clock positions through ten minutes and four recovery paths. Reopening used fresh reconstruction. Restore used saved state. Undo restored the prefix after an additional real model update on an invented answer. The prior Small (SM113) list had the same four members in the same order. Live Small (SM205), button probabilities and Small Curve (SM195) matched their independent controls bit for bit in all 1,008 comparisons. Live values themselves continued to change. A synthetic guard released three cards at two seconds and the last at five. This exercises the fixture only.
- Big dynamic targets (DUE-BIG) used due_big.py and due-big.json under the local operator directory. The 2,880 saved traces cover 360 distinct cases from one synthetic prefix, with repeated routes and restoration variants. Dynamic targets had the same four eligible members at all 15 offsets. Gap-only, other-clock and combined advances produced five, one and four distinct eligible orders respectively. Combined movement had seven adjacent reorderings and no first-card changes. Anchoring produced one order in each case. Two applied targets changed across policy generations without moving a card across the threshold. No equal-count membership swaps occurred here. A fixed 82% target did show a membership change when the other clocks advanced alone. No new Big inference.
- Scheduling policy (DUE-POLICY) favors testing prior Small for both eligibility and Ascending R at the last completed answer. Apply current legitimate guards, sort by increasing anchored recall and then card ID, and use current live recall only at presentation. Rebuild the same anchor on reopen. Recompute on answers, undo, sync, relevant scope or policy changes and rollover. Learning steps, spacing, limits and other true deadlines can still change eligibility. An unchanged count does not establish a stable queue.

The earlier matched six-bit screen (SM231) measured better live loss for current Small but a last-answer disadvantage of +0.000653 [95% paired interval +0.000485, +0.000881] versus prior Small. Anchoring the prior set with moving live rank still changed first choice 165 times in 5,357 adjacent nonempty comparisons. Anchoring both yielded zero. The equal-weight average improved last-answer loss by 0.0422% against prior Small but worsened calibration. Keep it as a comparison only. The prior runtime added 86,198 serialized bytes in the original synthetic fixture alongside 172,998 for the live pair. Earlier debug medians added 2.65 ms per update and 2.51 ms for a prior query. No desktop latency guarantee.

Keep build 126 unchanged. The experiments do not establish achieved retention, real timer behavior, agreement of the desktop reviewer and deck browser, or generalization to Big and Tiny. No fit or release is authorized. The source of the scheduling recommendation is the [recorded decision](../decisions/DECISIONS-full.md#d-1217-12---test-anchored-membership-and-order-agent).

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
