# Untimed Tiny coverage (W01-ELIGIBLE)

[Operator decision (D-1217-08)](../decisions/DECISIONS-full.md#d-1217-08---maintain-a-day-of-eligible-gpu-work-you) covers one matched training prefix. The filtered mixed first pass of Filtered Tiny (SM226) supplies seven public histories and the pinned training implementation from Full Tiny update timing (SM228). The latter study stays closed. Match 690,115 presentations, 642,510 Instant labels and 25 updates in each arm. Control uses the original carry code. Candidate loads the frozen selector in a separate process. Preserve both source hashes. No held-out scoring, speed measurements or model reuse.

## Operator receipts

Use the private operator directory for the two launchers and logs. Training outputs are relative to the Tiny research tree. Preserve every stop and partial result. Only the operator can dispatch.

- Untimed Tiny coverage (002695-w01coverage) used `w01live.py launch`. Its ticket and exit are in `w01-eligible/queue.log`. The control stopped after 25.9 seconds. See `w01-eligible/ref.log`, `w01-eligible/STOP` and `artifacts/small-model/sm228/gpu/w01-eligible/ref/expertium/E89-F65e-F77a/result.json`. Three updates were submitted. No record was written and the candidate never started. The original observer emitted five callbacks per log entry, comparing the first loss against the second reference. The CPU fixture reproduced 125 callbacks on 25 invented entries. The corrected observer checked exactly 25 and rejected four injected faults. See `w01-eligible/observer.json` and `observer.patch` in the same folder.
- Corrected Tiny coverage (W01-OBSERVED) uses `w01fixed.py launch` once. Read the ticket from `w01-observed/queue.log`, then check `ref.log`, `test.log`, `ref.json`, `test.json` and `passed.json` in that directory. Check `result.json` and `updates.jsonl` in both `artifacts/small-model/sm228/gpu/w01-observed/{ref,test}/expertium/E89-F65e-F77a/` directories. The corrected child has a 545-second cutoff within the remaining 574.1 seconds. Match every original threshold, input mask, batch, state, gradient, loss, optimizer update and final parameter digest. Require 25 unchanged control calls, 22 compact calls and three fallbacks at indices 14–16. Stop on any error without another attempt. Counted device timing (W01-DEVICE) requires separate approval.

## Stop and observer review · December 17

Corrected Tiny coverage (002697-w01observed) exited after 26.2 seconds. It wrote two control records before the index probe stopped the run. The two jobs consumed 52.1 seconds together. Neither reached the selector. Both STOP files remain in place. No device parity, training gain or throughput result is available.

The CPU observer review (W01-POINTS) reproduced six callbacks for one index assignment to a five-stream list. The replacement inserts calls at unique operations in a private copy of the parsed code. Removing those calls restores the exact original syntax tree. See the operator files `w01_points.py`, `w01_point_check.py` and `w01-observed/points.json`. All 25 invented updates per arm produced exactly one input, attachment, shape, branch, index, state, gradient, weight and completion record each. The selector ran 25 times with the expected 22 compact calls and three fallbacks. All 1,459 fault cases were rejected. The test used the original carry assembly and completion function with synthetic layer and optimizer inputs. It did not execute a full training run.

Keep the GPU hold until the new probes are reviewed. The remaining 547.9 seconds could accommodate the 2–5 minute estimate, with a 510-second child cutoff leaving 37.9 seconds for setup and shutdown. Timing remains unverified. Any authorized correction needs fresh outputs, preserved source hashes, the original stop conditions and the unchanged paired comparison.

## Reviewed semantic coverage (W01-SEMANTIC)

The independent review of the synthetic event counts and fault tests cleared one corrected comparison within the original cumulative limit. Preserve both failed tickets. The operator launches `w01semantic.py launch` once. The ticket is recorded in `w01-semantic/queue.log`. Check `ref.log`, `test.log`, `ref.json`, `test.json`, `preflight.json` and `passed.json` in the same folder and `artifacts/small-model/sm228/gpu/w01-semantic/{ref,test}/expertium/E89-F65e-F77a/{result.json,updates.jsonl}` in the isolated research tree. Verify the observer and source hashes alongside Git provenance. Require all earlier counts and thresholds, with 510 seconds for both children combined. Stop on any further failure. No automatic retry or speed round.

### Verified result · December 17

Reviewed Tiny coverage (002699-w01semantic) passed. Both arms matched on all 25 updates across seven filtered public training histories, including all 690,115 presentations and 642,510 Instant labels. The candidate selected the compact path 22 times and used the original path at indices 14–16. Gather indices, carry state, losses, gradients, per-step weights and final parameter digest agreed exactly. Both arms matched the saved reference. No allocator retries or out-of-memory events occurred.

The final reservation took 48.0 seconds. The total including the two observer failures was 100.1 of 600 seconds. Instrumentation synchronized the device. These durations are for budget accounting only. Throughput and peak memory still need a separately approved comparison. Do not reuse the diagnostic weights.
