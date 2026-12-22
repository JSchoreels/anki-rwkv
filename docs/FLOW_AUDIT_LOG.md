# Flow audit log

One entry per finished queue ticket. See [FLOW_AUDIT.md](FLOW_AUDIT.md) for the checklist.

## 2026-10-14 18:28 — 000309-compression
- verdict: clean (0 violations; items 1, 2, 3 predate the rule)
- 1 lane: predates rule (no timing flag, but the log prints review-evals/s, about 38k/s) · 2 quiet: predates rule (ran 16:58–17:52 local, outside 21:00–01:00 anyway) · 3 expected: predates rule (no expected_minutes; real 53.8 min, purpose says <57 min)
- 4 exit: ok (0) · 5 handoff: ok (HANDOFF.md names 000309, logs/heldout-b-run1.log, heldout-b.jsonl) · 6 pushed: ok (compression = origin/compression at e59ac71; main in sync)
- 7 docs: pending (speed row not processed yet) · 8 no waiting agent: not verifiable from the record · 9 outside work: ok now (nvidia-smi shows no GPU compute processes; no non-queue GPU jobs in handoff)
- notes: the job hit its own 3,200 s limit after 300 of 1,000 users (exit 0), so chunk 2 or a re-run is needed. HANDOFF.md says "(not pushed)", which is stale. It also says "Speed: unmeasured", but the log reports 38k review-evals/s.

## 2026-10-14 18:47 — 000310-compression
- verdict: 1 violation
- 1 lane: ok (accuracy job, no timing flag needed; log prints review-evals/s, not a benchmark) · 2 quiet: n/a (not timing; ran 17:51–18:46 local, outside 21:00–01:00 anyway) · 3 expected: VIOLATION (no expected_minutes in record; real 54.4 min, purpose says <57 min) · 4 exit: ok (0)
- 5 handoff: ok (artifacts/compression/HANDOFF.md at b8a2408 names 000310, logs/heldout-b-run2.log, heldout-b.jsonl) · 6 pushed: ok (compression and main in sync with origin) · 7 docs: pending (result not processed yet) · 8 no waiting agent: not verifiable from the record · 9 outside work: ok (nvidia-smi shows no GPU compute processes)
- notes: HANDOFF.md is under artifacts/compression/, not the track root. Its later commit adds 000321/000322, so item 5 was checked against the current file as instructed.

## 2026-10-14 19:29 — 000311-compression
- verdict: 1 violation (lane), 1 push gap fixed by this push
- 1 lane: VIOLATION (summary.json reports reviews_per_second 269.0 and HANDOFF says to report it, but the record has no timing flag; purpose is accuracy, so the lane is arguable) · 2 quiet: n/a (not timing; ran 18:46–19:28 local, outside 21:00–01:00 anyway) · 3 expected: predates rule (no expected_minutes; real 42.2 min, purpose ~45 min)
- 4 exit: ok (0) · 5 handoff: ok (wt artifacts/compression/HANDOFF.md at 4d6a768 names 000311 and qat/w4pc-run1 outputs) · 6 pushed: VIOLATION at audit time (main ahead 1: a13bcb1, main-session r01_queue_wait.py commit; pushed with this entry) · wt compression in sync
- 7 docs: pending (QAT result not processed; separate agent processing) · 8 no waiting agent: not verifiable from the record · 9 outside work: ok (nvidia-smi compute list has no queue job; one codex-runtime python.exe, pid 24128, is listed, not a queue job)
- notes: 000311 finished normally (exit 0, 24 steps, 648,441 reviews, peak 23,160 MiB, 0 OOM skips). Stale copy in queue/stale/ and the missing expected_minutes are known context, not flagged. Whether 269 reviews/s counts as a measured speed for a QAT job needs a main-session decision.

## 2026-10-14 19:35 — 000312-eval-speed
- verdict: 3 violations
- 1 lane: VIOLATION (purpose is a parity smoke, fast_evaluation false/true, so no timing flag is needed; but docs/GPU_OPTIMIZATIONS.md on eval-speed e458927 quotes "Final evaluation 232.3 → 37.2 s" as a speed result) · 2 quiet: n/a (not timing; started 19:28 local, outside 21:00–01:00 anyway) · 3 expected: predates rule (no expected_minutes; real 5.5 min vs ~15 min purpose, not an overrun)
- 4 exit: ok (0) · 5 handoff: VIOLATION (no committed HANDOFF.md in wt/eval-speed names 000312) · 6 pushed: VIOLATION (wt eval-speed ahead 1: e458927; main clean) · 7 docs: pending (per main session)
- 8 no waiting agent: not verifiable from the record · 9 outside work: ok now (nvidia-smi lists no compute processes; not checked during the run)
- notes: eval-speed is a parity smoke in the accuracy lane; its logged reviews/s (167k) is incidental. Main-session decision needed on the docs quote and the missing handoff.

## 2026-10-14 20:03 — 000316-accuracy-loop
- verdict: clean
- 1 lane: ok (accuracy job, A15 order-noise screens; no timing flag needed; purpose is not a benchmark) · 2 quiet: n/a (not timing; ran 19:34–20:00 local, outside 21:00–01:00 anyway) · 3 expected: ok (no expected_minutes, predates flag; real 26.6 min vs 2 x 13 = 26 min purpose) · 4 exit: ok (0)
- 5 handoff: ok (wt accuracy-loop artifacts/accuracy/HANDOFF.md at c1010b4 names 000316 and its outputs) · 6 pushed: ok (accuracy-loop and main in sync with origin) · 7 docs: pending (result processed only when runbook finishes) · 8 no waiting agent: not verifiable from the record · 9 outside work: nvidia-smi now lists only desktop processes; not checked during the run
- notes: 000324-accuracy-loop (seed 2027) registered through the queue as designed and is waiting behind 000317, 000321, 000322, 000323. Shared eval is queued by runbook 14b after 000324 finishes, not yet a ticket. Runbook log is in wt artifacts/accuracy/runbook-2026-10-14b-detached.log.

## 2026-10-14 20:09 — 000317-accuracy-loop, 000321-compression, 000322-compression
- verdict: 0 violations (000321/000322 exit 1, handled by re-queue; recurring risk, see notes)
- 000317: 1 lane: ok (accuracy eval; its log prints 197,571 reviews/s, not quoted as speed) · 2 quiet: n/a (not timing; ran 20:00–20:06 local) · 3 expected: ok (no expected_minutes, predates field; real 6.1 min vs ~7 min purpose) · 4 exit: ok (0) · 5 handoff: ok (accuracy-loop artifacts/accuracy/HANDOFF.md at c1010b4 names 000317 and experiments/decay-e10-q25) · 6 pushed: ok (accuracy-loop and main in sync with origin) · 7 docs: n/a (not timing; runbook 14c eval done, collection/report/compare still pending) · 8 no waiting agent: not verifiable from the record (handoff says detached) · 9 outside work: ok (nvidia-smi lists only desktop processes)
- 000321/000322: 1 lane: ok (held-out scoring, no timing flag needed) · 2 quiet: n/a · 3 expected: ok (57 min expected; failed after 0.7 s and 0.8 s) · 4 exit: 1 each, handled (re-queued as 000325/000326 with Git Bash's absolute path, expected 57, both waiting) · 5 handoff: ok (compression HANDOFF names 000321/000322 and logs run3/run4, but not the failure or the re-queue) · 6 pushed: ok (compression in sync) · 7 docs: n/a · 8 no waiting agent: not verifiable from the record · 9 outside work: n/a (not timing)
- notes: bare "bash" resolved to C:\Windows\System32\bash.exe (WSL, no distro); fixed at f046f7b. Proposed rule: queued commands use an absolute interpreter path (000323 already does: C:\Program Files\Git\usr\bin\bash.exe). 000323 (wide-kernels, timing, expected 45 min) started 20:06 local, so its expected end is 20:51 local, before the 21:00 window. The plan complies, but it was still running at 20:09, so the actual finish is unverified. Quote no reviews/s from it if it runs past 21:00. nvidia-smi compute list showed no CUDA process at 20:09, which may be a WDDM listing limit.

## 2026-10-14 20:25 — 000323-wide-kernels
- verdict: 1 violation (possible contamination, item 9)
- 1 lane: ok (timing: true; speed run) · 2 quiet: ok (20:06:46–20:24:55 local, before 21:00) · 3 expected: ok (45 min expected, 18.2 min real) · 4 exit: ok (ticket 0; inside speed.sh, w32 control exit 1, rerun not yet queued) · 5 handoff: ok (wt HANDOFF committed, names 000323 and output paths) · 6 pushed: ok (main and wide-kernels in sync with origin; wt has uncommitted queue-console.log) · 7 docs: pending (W01–W04 still "pending"; summary.md has no reviews/s yet) · 8 no waiting agent: not verifiable from the record · 9 outside work: VIOLATION (possible: accuracy collection decay-e10-q25 --threads 2 ran on CPU 20:06:46–20:15:10 during the timing job, runbook-2026-10-14c-detached.log; nvidia-smi lists only NVIDIA Overlay, no CUDA process)
- notes: HANDOFF expected an overnight run (~01:00), but it started 20:06 local. Proposed rule: CPU-heavy steps of accuracy runbooks should not run while a --timing ticket runs; timing tickets check for heavy processes at start. Control w32 failed, so W04 needs a rerun of w32 before the W04 cells are read.

## 2026-10-14 20:39 — 000324-accuracy-loop
- verdict: 2 violations
- 1 lane: ok (accuracy job, seed 2027 screen training; no timing flag needed) · 2 quiet: n/a (not timing) · 3 expected: VIOLATION (no expected_minutes on record; runbook q() does not pass it, so the default 60 applied; real 13.2 min vs 13 min purpose, no overrun) · 4 exit: ok (0)
- 5 handoff: VIOLATION (wt accuracy-loop HANDOFF at bf4bba0 names 000316/000317 only; 000324 appears only as step 2 of the 000316 row, with no ticket id) · 6 pushed: ok (accuracy-loop and main in sync with origin) · 7 docs: n/a (not timing) · 8 no waiting agent: not verifiable (detached bash -c runbook, no agent listed) · 9 outside work: n/a (not timing); nvidia-smi now lists no CUDA process
- notes: 000328 (fast eval, runbook step 3) is still "waiting" with no expected_minutes, so the default 60 applies against its ~19 min purpose. Runbook q() never passes --expected-minutes, so later tickets default too. HANDOFF "Update" section calls 000324 the -o1/-o2 eval; the -o1/-o2 trainings are 000316, and 000324 is the seed 2027 training.

## 2026-10-14 21:33 — 000325-compression
- verdict: clean
- 1 lane: ok (accuracy: held-out B chunk 3, no timing flag) · 2 quiet: n/a (not timing) · 3 expected: ok (57 min expected, 54.5 min real: 18:38:09–19:32:36 UTC) · 4 exit: ok (0) · 5 handoff: ok (wt HANDOFF in da54177 names 000325, run3 log, heldout-b.jsonl) · 6 pushed: ok (compression and main in sync with origin) · 7 docs: n/a (not timing; final results pending until 000329 is processed) · 8 no waiting agent: not verifiable from the record · 9 outside work: n/a (not timing; nvidia-smi shows no CUDA process, but only after the run)
- notes: record claims only gpu, which fits a GPU scoring job; heldout-b.sh runs a small CPU parity check, which is not CPU-heavy. 000329 (chunk 4, waiting, expected 57) has heartbeat 19:33:36 UTC and expires 19:51:57 UTC; if it has not started by then, it may need re-queuing. 21:00 local quiet window is timing-only, so accuracy work may run; no timing ticket is queued.

## 2026-10-15 00:11 — 000329-compression
- verdict: clean
- 1 lane: ok (accuracy: held-out B chunk 4, claims gpu, no timing flag; handoff quotes no speed result from it) · 2 quiet: n/a (not timing; quiet.json is []) · 3 expected: ok (57 min expected, 49.2 min real: 21:20:53–22:10:04 UTC) · 4 exit: ok (0) · 5 handoff: ok (wt HANDOFF in da54177 names 000329, logs/heldout-b-run4.log, heldout-b.jsonl) · 6 pushed: ok (compression and main in sync with origin; wt has uncommitted heldout-b.jsonl, the approved per-user data commit, not yet made) · 7 docs: n/a (not timing; chunk 4 results pending processing) · 8 no waiting agent: not verifiable from the record · 9 outside work: n/a (not timing; no cpu-heavy steps listed; no nvidia-smi check run; timing ticket 000327 started right after, not a violation for this ticket)
- notes: 000329 replaced cancelled 000326 after 000321/000322 failed on WSL bash (fixed via Git bash). Handoff expects the aggregation step after this ticket, then committing heldout-b.jsonl; the report agent still pending, so item 7 is pending, not violated.

## 2026-10-14 22:38 — 000327-wide-kernels
- verdict: 1 violation
- 1 lane: ok (timing true on record) · 2 quiet: ok (quiet.json is []; ran 00:10–00:36 local) · 3 expected: ok (20 min expected, 26.2 min real, 1.31x: 22:10:04–22:36:16 UTC) · 4 exit: ok (0) · 5 handoff: VIOLATION (wide-kernels HANDOFF at 1a38ef1 gives the rerun command and output paths but never names ticket 000327) · 6 pushed: ok (wide-kernels and main have no ahead commits; wide-kernels has uncommitted rerun output in speed-20261014/all.log, summary.json, summary.md) · 7 docs: pending (W04 cells not yet filled from the clean rerun) · 8 no waiting agent: not verifiable (detached speed.sh, child 26908; no agent listed) · 9 outside work: ok as far as verifiable (no queue ticket overlapped; history has 0 cpu-heavy claims; nvidia-smi now lists only display processes; the 00:15 compress_report_b.py run leaves no timestamped output, so unverified; small-model files written from 00:36, after the job ended)
- notes: Recurring with 000324 and 000328: handoffs name purposes or paths but not ticket ids. Proposed rule for the main session: handoffs must cite each ticket id. small-model accuracy logs carry no timestamps, so their CPU/GPU timing in the window can't be checked. Item 7 stays pending per the main session; the anomalous speed numbers are not judged here.

## 2026-10-15 01:30 — 000330/000331-accuracy-loop
- verdict: clean
- 1 lane: ok (accuracy: A08 decay seeds 2 and 3, no timing flag; handoff quotes no reviews/s from them) · 2 quiet: n/a (not timing; quiet.json is []) · 3 expected: ok (20 min expected; 26.3 and 27.0 min real, 1.32x and 1.35x, under 1.5x) · 4 exit: ok (0 and 0) · 5 handoff: ok (accuracy-loop HANDOFF at b7717a2 names 000330 and 000331 with output paths) · 6 pushed: ok (main and accuracy-loop have no ahead commits) · 7 docs: n/a (not timing) · 8 no waiting agent: not verifiable from the record (plain python command, no agent listed) · 9 outside work: ok (0 cpu-heavy claims in history; no other ticket overlapped 22:36–23:30 UTC; nvidia-smi shows no CUDA process now)
- notes: 000331 started at the second the 000330 child finished (23:02:35 UTC); the queue ran them back to back as intended. Real time 1.3x the 20 min estimate is a minor overrun, not a violation.

## 2026-10-15 01:45 — 000332-small-model
- verdict: clean
- 1 lane: ok (accuracy: screen-w64-s2025 train, claims gpu, no timing flag; handoff quotes no reviews/s) · 2 quiet: n/a (not timing; quiet.json is []) · 3 expected: ok (28 expected, 15.0 min real: 23:29:33–23:44:30 UTC, 0.53x, fast) · 4 exit: ok (0) · 5 handoff: ok (small-model HANDOFF at fddbbce names 000332 in the runbook table with output paths) · 6 pushed: ok (small-model and main have no ahead commits; main has only the excluded GPU_OPTIMIZATIONS_LOG.md and .claude/) · 7 docs: n/a (not timing) · 8 no waiting agent: not verifiable (runbook detached per HANDOFF; no agent listed in record) · 9 outside work: ok (0 cpu-heavy claims; no timing ticket overlapped 23:29–23:44 UTC; nvidia-smi shows only display processes now)
- notes: Runbook steps 2–10 still pending; each ticket gets its own audit. Real time under the 28 min estimate is not a violation.

## 2026-10-15 01:57 — 000333-accuracy-loop
- verdict: clean
- 1 lane: ok (accuracy: decay-e10-q25-o2/o3 evaluate, claims gpu, no timing flag; log's 208,223 reviews/s is incidental throughput, not quoted in HANDOFF) · 2 quiet: n/a (not timing; quiet.json is []) · 3 expected: ok (30 expected, 12.0 min real: 23:44:30–23:56:30 UTC, 0.4x, fast) · 4 exit: ok (0) · 5 handoff: ok (accuracy-loop HANDOFF at f248014 names 000333 with output paths) · 6 pushed: ok (accuracy-loop and main have no ahead commits) · 7 docs: n/a (not timing) · 8 no waiting agent: not verifiable from the record (detached command, no agent listed) · 9 outside work: ok (no timing ticket overlapped 23:44–23:57 UTC; 000335–337 cpu-heavy began after 000333 ended; nvidia-smi shows no CUDA compute process now)
- notes: outputs present (1000 users each in wt/accuracy-loop/artifacts/accuracy/experiments/*/eval/per_user.jsonl, gitignored). Handoff writes output paths relative to artifacts/accuracy/, a wording nit only.

## 2026-10-15 02:11 — 000335-000340-accuracy-loop
- verdict: 2 violations
- 1 lane: ok (accuracy: collection and noise over decay-e10-q25 seeds 1/2/3, claims cpu-heavy, no timing flag; HANDOFF quotes no reviews/s from them) · 2 quiet: n/a (not timing; quiet.json is []) · 3 expected: ok (338 6.0 of 12 min, 339 6.0 of 12, 340 0.2 of 5; 335-337 ran under 1 s) · 4 exit: VIOLATION (335, 336, 337 exit 1 in 0.5-1 s: relative `scripts/accuracy_loop.py` ran from the main checkout, where the experiments are absent; re-run as 338-340 with absolute script path, all exit 0) · 5 handoff: VIOLATION (accuracy-loop HANDOFF at ceae96d says "CPU steps done" but names no ticket id for 335-340, only 000333) · 6 pushed: ok (main and accuracy-loop have no ahead commits) · 7 docs: n/a (not timing) · 8 no waiting agent: not verifiable from the record (queued commands, no agent listed) · 9 outside work: ok (all six cpu-heavy with expected_minutes; no timing ticket overlapped 23:57 UTC 14 Oct to 00:10 UTC 15 Oct; last timing ticket 000327 ended 22:36 UTC; nvidia-smi shows no queue GPU job now)
- notes: Item 4 is a judgment call: R01_PARALLEL_SESSIONS.md requires absolute interpreter paths, and 335-337 had one but a relative script path, which HANDOFF records as the cause. Item 5 repeats the 000324/000328 pattern (handoffs cite purposes, not ticket ids); proposed rule for the main session.

## 2026-10-15 00:20 — 000334-small-model
- verdict: 1 violation
- 1 lane: VIOLATION (train screen-w64kd-s2025, claims gpu, no timing flag, so accuracy; but HANDOFF step 4 says "Quote reviews/s for each training run" and step 3 fills ledger S01/S02 reviews/s, which treats training throughput as a speed result) · 2 quiet: n/a (not timing; quiet.json is []) · 3 expected: ok (36 expected, 23.1 min real: 23:56:30–00:19:36 UTC, 0.64x) · 4 exit: ok (0) · 5 handoff: ok (small-model HANDOFF at e9f99f8 covers the runbook; table row 2 says "next", the id is printed in runbook-2026-10-15.log line 58) · 6 pushed: ok (small-model and main have no ahead commits) · 7 docs: n/a (not timing) · 8 no waiting agent: not verifiable (runbook detached per HANDOFF; no agent listed in record) · 9 outside work: ok (no timing ticket overlapped; 000335–340 cpu-heavy with expected_minutes ran 23:57–00:10 UTC, not timing; nvidia-smi shows no CUDA compute process now)
- notes: 000334 waited 719 s behind 000333 and ran after it, as queued. The lane violation is in the handoff text, not the job; main session to decide whether reviews/s from training runs stays in the ledger.

## 2026-10-15 03:08 — 000341-small-model
- verdict: clean
- 1 lane: ok (accuracy: held-out scoring, claims gpu, no timing flag; its log's review-evals/s is incidental, and no handoff or doc quotes it) · 2 quiet: n/a (not timing; quiet.json is []) · 3 expected: ok (50 expected, 45.6 min real: 00:19:36–01:05:11 UTC, 0.91x) · 4 exit: ok (0) · 5 handoff: ok (small-model HANDOFF at e8f8a3d covers the runbook; step 3 names heldout.jsonl; the row says "next" and the id is in runbook-2026-10-15.log, as accepted for 000334) · 6 pushed: ok (small-model and main have no ahead commits; main has only the excluded GPU_OPTIMIZATIONS_LOG.md and .claude/) · 7 docs: n/a (not timing) · 8 no waiting agent: not verifiable from the record (detached per HANDOFF; no agent listed) · 9 outside work: ok (no timing ticket ran 00:19–01:05 UTC; cpu-heavy 000335–340 ended 00:09:44 UTC; GPU tickets ran back to back; nvidia-smi lists no CUDA compute process now)
- notes: local times are Brussels (CEST, +02:00); 000341 ran 02:19–03:05 local. Runbook steps 4–10 still pending, each gets its own audit. Earlier entries (000334 and before) used UTC clock values as local.

## 2026-10-15 03:56 — 000342-small-model
- verdict: clean
- 1 lane: ok (accuracy: held-out scoring, claims gpu, no timing flag; the runbook log's 50,589 review-evals/s is incidental and no handoff or doc quotes it) · 2 quiet: n/a (not timing; quiet.json is []) · 3 expected: ok (55 expected, 50.3 min real: 01:05:12–01:55:28 UTC, 0.91x) · 4 exit: ok (0) · 5 handoff: ok (small-model HANDOFF at e8f8a3d covers the runbook; step 4 row says "next", the id is printed in runbook-2026-10-15.log, as accepted for 000334 and 000341) · 6 pushed: ok (small-model and main show no ahead commits) · 7 docs: n/a (not timing) · 8 no waiting agent: not verifiable from the record (detached per HANDOFF; no agent listed) · 9 outside work: ok (no timing ticket and no cpu-heavy ticket ran 01:05–01:55 UTC; 000335–340 ended 00:09:44 UTC; nvidia-smi now lists no CUDA compute process; 000343 started 01:55:28 UTC and is out of scope)
- notes: the 3000 s limit stopped this ticket at 410 of 464 users for its last label (the log says "time limit reached"); the runbook's step 10 resumes those users. Not a flow violation. Local times are Brussels (+02:00).

## 2026-10-15 04:13 — 000343-small-model
- verdict: clean
- 1 lane: ok (accuracy: train screen-w64-s2025-o1, claims gpu, no timing flag; the log's 153,367 reviews/s is incidental and no handoff quotes it for 000343) · 2 quiet: n/a (not timing; quiet.json is []) · 3 expected: ok (28 expected, 16.4 min real: 01:55:28–02:11:49 UTC, 0.59x) · 4 exit: ok (0) · 5 handoff: ok (runbook-level small-model HANDOFF at db6298c covers steps 5–8 with "next" rows; the id is printed in runbook-2026-10-15.log, as accepted for 000334, 000341, 000342) · 6 pushed: ok (small-model and main have no ahead commits) · 7 docs: n/a (not timing) · 8 no waiting agent: not verifiable from the record (detached per HANDOFF; no agent listed) · 9 outside work: ok (no timing or cpu-heavy ticket ran 01:55–02:12 UTC; nvidia-smi lists no CUDA compute process now)
- notes: local times are Brussels (+02:00). The HANDOFF scale-up sizing quotes training rates (106,987/s, 166,967/s) for sizing only, not 000343's figure. 000344 (w64kd-o1) started 02:11:50 UTC and is outside this audit. Recurring "next" ticket ids in runbook handoffs: main session to decide whether this becomes a rule.

## 2026-10-15 04:35 — 000344-small-model
- verdict: clean
- 1 lane: ok (accuracy: train screen-w64kd-s2025-o1, claims gpu, no timing flag; the log's reviews/s is incidental and no handoff or doc quotes it for 000344) · 2 quiet: n/a (not timing; quiet.json is []) · 3 expected: ok (36 expected, 22.8 min real: 02:11:49–02:34:36 UTC, 0.63x) · 4 exit: ok (0) · 5 handoff: ok (runbook-level small-model HANDOFF at db6298c covers steps 5–8 with "next" rows; the id is printed in runbook-2026-10-15.log) · 6 pushed: ok (small-model and main have no ahead commits) · 7 docs: n/a (not timing) · 8 no waiting agent: not verifiable from the record (detached per HANDOFF; no agent listed) · 9 outside work: ok (no timing or cpu-heavy ticket ran 02:11–02:35 UTC; nvidia-smi lists no compute process, which WDDM may hide)
- notes: local times are Brussels (+02:00). The runbook log shows 000344 exit 0 at 04:34:36 local, and step 9 (000345, w64-s2025-o2) began right after. Recurring "next" ticket ids in runbook handoffs: main session to decide whether this becomes a rule.

## 2026-10-15 04:51 — 000345-small-model
- verdict: clean
- 1 lane: ok (accuracy: train screen-w64-s2025-o2, claims gpu, no timing flag; the log's 155,596 reviews/s is incidental and no handoff or doc quotes it for 000345) · 2 quiet: n/a (not timing; quiet.json is []) · 3 expected: ok (28 expected, 15.9 min real: 02:34:36–02:50:28 UTC, 0.57x) · 4 exit: ok (0) · 5 handoff: ok (runbook-level small-model HANDOFF at db6298c covers steps 5–8 with "next" rows; the id is printed in runbook-2026-10-15.log, as accepted for 000334 and 000341–000344) · 6 pushed: ok (small-model and main show no ahead commits) · 7 docs: n/a (not timing) · 8 no waiting agent: not verifiable from the record (detached per HANDOFF; no agent listed) · 9 outside work: ok (no timing or cpu-heavy ticket ran 02:34–02:51 UTC; 000339/340 ended ~00:09 UTC; nvidia-smi lists no CUDA compute process, which WDDM may hide)
- notes: local times are Brussels (+02:00); the runbook log shows 000345 finish at 04:50:28 local. 000346 (w64kd-o2) registered right after and is outside this audit. Recurring "next" ticket ids in runbook handoffs: main session to decide whether this becomes a rule.

## 2026-10-15 05:14 — 000346-small-model
- verdict: clean
- 1 lane: ok (accuracy train screen-w64kd-s2025-o2, claims gpu, no timing flag; the log's reviews/s is not quoted by any handoff or doc) · 2 quiet: n/a (not timing; quiet.json is []) · 3 expected: ok (36 expected, 22.95 min real: 02:50:28–03:13:25 UTC, 0.64x) · 4 exit: ok (0) · 5 handoff: ok (runbook-level small-model HANDOFF db6298c, row 5–8 "next" covers -o2 with output layout; ticket id only in runbook-2026-10-15.log, as accepted for 000341–000345) · 6 pushed: ok (main and small-model show no ahead commits) · 7 docs: n/a (not timing) · 8 no waiting agent: not verifiable from the record (detached per HANDOFF; no agent listed) · 9 outside work: ok (no timing or cpu-heavy ticket overlapped 02:50–03:13 UTC; nvidia-smi lists no CUDA compute process, which WDDM may hide)
- notes: small-model worktree has an uncommitted change to artifacts/small-model/heldout.jsonl (not a flow item, not staged here). Local times Brussels (+02:00).

## 2026-10-15 04:05 — 000347-small-model
- verdict: clean
- 1 lane: ok (accuracy: held-out scoring of w32/w64/w64kd order seeds 1/2 in fp32, claims gpu, no timing flag; its review-evals/s (about 54k/s) is incidental, and no handoff or doc quotes it for 000347) · 2 quiet: n/a (not timing; quiet.json is []) · 3 expected: ok (55 expected, 50.5 min real: 03:13:25–04:03:56 UTC, 0.92x) · 4 exit: ok (0) · 5 handoff: ok (runbook-level small-model HANDOFF at db6298c, row 9 "next" names the same labels, fp32 for w32/w64/w64kd -o1/-o2; ticket id only in runbook-2026-10-15.log, as accepted for 000341–000346) · 6 pushed: ok (main and small-model show no ahead commits; uncommitted heldout.jsonl rows are expected while the runbook scores) · 7 docs: n/a (not timing; the S01 row in docs/GPU_OPTIMIZATIONS.md still reads pending and does not quote 000347) · 8 no waiting agent: not verifiable from the record (detached nohup per HANDOFF; no agent listed) · 9 outside work: ok (no timing or cpu-heavy ticket overlapped 03:13–04:04 UTC; nvidia-smi lists no CUDA compute process, which WDDM may hide; no non-queue GPU job in the handoff)
- notes: runbook still running (step 10 pending) at audit time. Local times Brussels (+02:00). Recurring "next" ticket ids in runbook handoffs: main session to decide whether this becomes a rule.

## 2026-10-15 06:53 — 000348-small-model
- verdict: clean
- 1 lane: ok (accuracy: held-out scoring with resume of truncated labels and int8 (w8+s8) of w64-o0/w64kd-o0, claims gpu, no timing flag; no handoff or doc quotes its throughput) · 2 quiet: n/a (not timing; quiet.json is []) · 3 expected: ok (50 expected, 49.2 min real: 04:03:56–04:53:05 UTC, 0.98x) · 4 exit: ok (0) · 5 handoff: ok (runbook-level small-model HANDOFF at db6298c, row 10 "next" covers resume plus w8+s8 of w64/w64kd o0; ticket id only in runbook-2026-10-15.log, as accepted for 000341–000347) · 6 pushed: ok (small-model and main show no ahead commits; small-model has uncommitted heldout.jsonl rows, expected while the other agent commits them) · 7 docs: n/a (not timing) · 8 no waiting agent: not verifiable from the record (detached per HANDOFF; no agent listed) · 9 outside work: ok (no timing or cpu-heavy ticket overlapped 04:03–04:53 UTC; nvidia-smi lists no CUDA compute process, which WDDM may hide)
- notes: runbook log shows 000348 exit 0 at 06:53:05 Brussels, which ends the 10-step runbook (no 000349 registered at audit time). Local times Brussels (+02:00). The id-not-in-handoff pattern is recurring; main session to decide whether it becomes a rule.

## 2026-10-15 07:54 — 000349-small-model
- verdict: clean
- 1 lane: ok (accuracy train scale-w64kd-gate, no timing flag; its logged 108,119 reviews/s is not quoted as speed by any handoff or doc) · 2 quiet: n/a (not timing; quiet.json is []) · 3 expected: ok (62 expected, 57.3 min real: 04:56:32–05:53:50 UTC, 0.92x) · 4 exit: ok (3 = more epochs remain; runbook re-queued 000350 at 07:53:50 local) · 5 handoff: ok (small-model HANDOFF 0b3fb7f "Scale-up launched" names runbook-scaleup.sh, its log and the scale-w64kd labels; ticket id from the runbook log) · 6 pushed: ok (main and small-model show no ahead commits) · 7 docs: n/a (not timing) · 8 no waiting agent: ok per detached nohup + disown in the runbook header; agent listing not verifiable · 9 outside work: ok (no other queue ticket ran 04:56–05:54 UTC; nvidia-smi lists no CUDA compute app, WDDM may hide it)
- notes: Runbook step 1 has finished; step 2 (000350, scale-w64kd epoch 2/3) is running. Local times Brussels (+02:00).

## 2026-10-15 08:52 — 000350-small-model
- verdict: clean
- 1 lane: ok (accuracy: train scale-w64kd-gate epoch 2/3, claims gpu, no timing flag; the log's 108,304 reviews/s is incidental and no handoff or doc quotes it for 000350) · 2 quiet: n/a (not timing; quiet.json is []) · 3 expected: ok (62 expected, 57.1 min real: 05:53:50–06:50:56 UTC, 0.92x) · 4 exit: ok (3 = documented "more epochs remain"; runbook accepts 0 or 3 and enqueued 000351 epoch 3/3) · 5 handoff: ok (wt small-model HANDOFF.md "Scale-up launched" at 0b3fb7f, committed, names runbook-scaleup.sh, its log and outputs; the id is in runbook-scaleup.log) · 6 pushed: ok (small-model and main have no ahead commits) · 7 docs: n/a (not timing) · 8 no waiting agent: not verifiable from the record (launched detached with nohup and disown per the runbook header; no agent listed) · 9 outside work: ok (no other queue ticket ran 05:53–06:51 UTC except the 000349 end and 000351 start at the boundaries; nvidia-smi lists no CUDA compute app, WDDM may hide it)
- notes: Runbook step 2 finished; step 3 (000351, scale-w64kd epoch 3/3) started 06:50:56 UTC and is not audited here. Local times Brussels (+02:00).

## 2026-10-15 09:49 — 000351-small-model
- verdict: clean
- 1 lane: ok (accuracy: train scale-w64kd-gate epoch 3/3, claims gpu, no timing flag; no reviews/s quoted in the log or handoff) · 2 quiet: n/a (not timing; quiet.json is []) · 3 expected: ok (62 expected, 57.3 min real: 06:50:56–07:48:11 UTC, 0.92x) · 4 exit: ok (0; runbook logged "exit 0" and enqueued the 0.25-epoch decay) · 5 handoff: ok (wt small-model HANDOFF.md "Scale-up launched", commit 0b3fb7f, names runbook-scaleup.sh, its log and outputs; the id is in runbook-scaleup.log line 25) · 6 pushed: ok (small-model and main have no ahead commits) · 7 docs: n/a (not timing) · 8 no waiting agent: not verifiable from the record (nohup + disown per runbook header; no agent listed) · 9 outside work: ok (no other queue ticket overlapped 06:50–07:48 UTC; nvidia-smi lists only desktop WDDM apps with no CUDA compute process, memory N/A)
- notes: Runbook step 3 has finished with exit 0; the decay ticket (scale-w64kd-dec, expected 35 min) was enqueued at 09:48:12 local and is not audited here. Local times Brussels (+02:00).

## 2026-10-15 10:09 — 000352-small-model
- verdict: 1 violations
- 1 lane: ok (accuracy: expertium_decay 0.25-epoch decay of scale-w64kd-gate, claims gpu, no timing flag) · 2 quiet: n/a (not timing; quiet.json is []) · 3 expected: ok (35 expected, 19.8 min real: 07:48:12–08:08:00 UTC, 0.57x) · 4 exit: VIOLATION (exit 1 after 0:19:49; KeyError 'per_user' in expertium_decay.py compare, line 150; master.pth and result.json were written 10:08 local; fix in bcc8c9e on small-model and ed7f5fd on main, but no re-queue or handoff explanation seen and 000353 is not in history.jsonl yet) · 5 handoff: ok (wt small-model HANDOFF.md "Scale-up launched" at 0b3fb7f names the runbook, its log and the scale-w64kd labels; the id is in runbook-scaleup.log) · 6 pushed: ok (small-model and main show no ahead commits) · 7 docs: n/a (not timing) · 8 no waiting agent: not verifiable from the record (nohup + disown per runbook header; no agent listed) · 9 outside work: ok (no other queue ticket overlapped 07:48–08:08 UTC; nvidia-smi lists no CUDA compute process, memory N/A)
- notes: Runbook log ends at "[scaleup 10:08:00] exit 1", so the runbook has stopped. Main session should add a HANDOFF line for the exit 1 and the fix, then queue 000353 (decay scoring). Local times Brussels (+02:00).

## 2026-10-15 10:40 — 000353-small-model
- verdict: clean
- 1 lane: ok (accuracy: full-history held-out scoring, no timing flag; its 50,048 review-evals/s in the log is incidental and no handoff or doc quotes it) · 2 quiet: n/a (not timing; quiet.json is []) · 3 expected: ok (55 expected, 31.9 min real: 08:08:01–08:39:56 UTC, 0.58x) · 4 exit: ok (0) · 5 handoff: ok (wt small-model HANDOFF.md "Scale-up launched" at 35f4c6b names runbook-scaleup.sh, its log and outputs; the id is in runbook-scaleup.log) · 6 pushed: ok (small-model and main have no ahead commits) · 7 docs: n/a (not timing) · 8 no waiting agent: not verifiable from the record (nohup + disown per runbook header; no agent listed) · 9 outside work: ok (no other queue ticket overlapped 08:08–08:40 UTC; nvidia-smi lists only desktop WDDM apps, no CUDA compute process)
- notes: 000354 (scoring resume, exit 0, 10 s, 0 users left to score) finished 08:40:07 UTC and closes the runbook; not audited here. heldout.jsonl is gitignored and was not committed. Local times Brussels (+02:00).

## 2026-10-15 10:41 — 000354-small-model
- verdict: clean
- 1 lane: ok (accuracy/scoring: small_model_heldout resume, claims gpu, no timing flag; 50,048 review-evals/s in its log is incidental and no handoff or doc quotes it) · 2 quiet: n/a (not timing; quiet.json is []) · 3 expected: ok (45 expected, 10 s real: 08:39:57–08:40:07 UTC, 0.004x; nothing left to score) · 4 exit: ok (0) · 5 handoff: ok (wt small-model HANDOFF.md "Scale-up launched" at 0b3fb7f/35f4c6b names runbook-scaleup.sh, its log and outputs; the id is in runbook-scaleup.log line 8890) · 6 pushed: ok (small-model and main show no ahead commits) · 7 docs: n/a (not timing) · 8 no waiting agent: not verifiable from the record (nohup + disown per runbook header; no agent listed) · 9 outside work: ok (no other queue ticket ran during 08:39–08:40 UTC; nvidia-smi lists only desktop WDDM apps, no CUDA compute process)
- notes: 000354 closes the scale-w64kd runbook (log ends "[scaleup 10:40:07] done"). Local times Brussels (+02:00). Runbook now finished; the wt HANDOFF does not name 000354 by id, only through the runbook log.

## 2026-10-15 12:45 — 000356-small-model
- verdict: clean
- 1 lane: ok (accuracy/scoring: small_model_heldout fork and scale-w64kd-e1/e2/dec w8+s8 on 464 users, claims gpu, no timing flag; 46,652 review-evals/s in its log is incidental and no handoff or doc quotes it) · 2 quiet: n/a (not timing; quiet.json is []) · 3 expected: ok (40 expected, 24.5 min real: 10:19:30–10:43:59 UTC, 0.61x) · 4 exit: ok (0; runbook logged "exit 0" and enqueued 000358 cal-ctl-s2) · 5 handoff: ok (wt small-model HANDOFF.md "LAUNCHED" at a6e6fac, ticket table names stage control and runbook-next-control.log, outputs heldout.jsonl; the id is in the runbook log) · 6 pushed: ok (small-model and main show no ahead commits; check_stray_outputs: 0 redundant, no different) · 7 docs: n/a (not timing) · 8 no waiting agent: ok (launcher: launched_by null, stdout_tty false, parents are the r01 queue runner and detached runbook-next.sh control, no agent process) · 9 outside work: ok (no other ticket overlapped 10:19–10:44 UTC; nvidia-smi now lists only desktop WDDM apps, no CUDA compute process)
- notes: Uncommitted in wt small-model: heldout.jsonl and runbook-next.sh (not committed, per rules). stdin_tty true in the launcher record is not a violation since stdout is not a tty. Local times Brussels (+02:00).

## 2026-10-15 13:16 — 000357-small-model
- verdict: clean
- 1 lane: ok (accuracy: calibration decay cal-ctx1024-s1, smoke then run, claims gpu, no timing flag) · 2 quiet: n/a (not timing; quiet.json is []) · 3 expected: ok (40 expected, 31.2 min real: 10:43:59–11:15:10 UTC, 0.78x) · 4 exit: ok (0; smoke passed first, 30.5 s) · 5 handoff: ok (wt small-model HANDOFF.md "LAUNCHED" at a6e6fac, ticket table row 000357 names stage context and runbook-next-context.log; the id is in the runbook log) · 6 pushed: ok (small-model and main show no ahead commits; check_stray_outputs: 0 redundant, no different) · 7 docs: n/a (not timing) · 8 no waiting agent: ok (launcher: launched_by null, stdout_tty false, parents are the r01 queue runner and detached runbook-next.sh context; no agent process; stdin_tty true is not a violation) · 9 outside work: ok (000356 ended at 10:43:59 UTC, the moment 000357 started; no other ticket overlapped; nvidia-smi lists only desktop apps, no CUDA compute process; no cpu-heavy ticket)
- notes: Runbook log line "[next 13:15:10] exit 0" (local). Item 5 uses the runbook-level HANDOFF, since the id comes from the log. Local times Brussels (+02:00).

## 2026-10-15 13:42 — 000358-small-model
- verdict: clean
- 1 lane: ok (accuracy: expertium_decay cal-ctl-s2 smoke (22 s, exit 0) then full decay, claims gpu, no timing flag; no reviews/s quoted as a speed result in the handoff or docs) · 2 quiet: n/a (not timing; quiet.json is []) · 3 expected: ok (24 expected, 26.4 min real: 11:15:10–11:41:32 UTC, 1.10x) · 4 exit: ok (0; runbook logged "exit 0" and enqueued cal-ctl-s3 as 000360) · 5 handoff: ok (wt small-model HANDOFF.md "LAUNCHED" at a6e6fac names stage control, runbook-next-control.log and cal-ctl-s2 outputs; the id is in the runbook log) · 6 pushed: ok (small-model and main show no ahead commits; check_stray_outputs: 0 redundant, no different) · 7 docs: n/a (not timing) · 8 no waiting agent: ok (launcher: launched_by null, stdout_tty false, parents are the r01 queue runner and detached runbook-next.sh control; no agent process; stdin_tty true is not a violation) · 9 outside work: ok (gpu claim serialized the queue; no other ticket overlapped 11:15–11:42 UTC; no cpu-heavy ticket)
- notes: Uncommitted in wt small-model: heldout.jsonl and runbook-next.sh (not committed, per rules). Runbook log line "[next 13:41:32] exit 0" (local). Item 5 uses the runbook-level HANDOFF, since the id comes from the log. Local times Brussels (+02:00).

## 2026-10-15 14:11 — 000359-small-model
- verdict: clean
- 1 lane: ok (accuracy: decay cal-ctx1024-s2 smoke then run, claims gpu, no timing flag; the training-log rev/s is not quoted as a speed result by any handoff or doc) · 2 quiet: n/a (not timing; quiet.json is []) · 3 expected: ok (40 expected, 29.2 min real: 11:41:32–12:10:43 UTC, 0.73x) · 4 exit: ok (0; runbook logged "exit 0" and enqueued cal-ctx1024-s3 as 000361) · 5 handoff: ok (wt small-model HANDOFF.md "LAUNCHED 2026-10-15 12:18-12:20" at a6e6fac names runbook-next-context.log and the context stage; the id is in the runbook log) · 6 pushed: ok (small-model and main show no ahead commits; check_stray_outputs: 0 redundant, no different) · 7 docs: n/a (not timing) · 8 no waiting agent: ok (launcher: launched_by null, stdout_tty false, parents are the r01 queue runner and detached runbook-next.sh context; no agent process; stdin_tty true is not a violation) · 9 outside work: ok (no other ticket overlapped 11:41–12:11 UTC; no cpu-heavy ticket; 000360 started after 000359 ended)
- notes: Uncommitted in wt small-model: heldout.jsonl and runbook-next.sh (comment-only diff, not committed). Runbook log line "[next 14:10:43] exit 0" (local). Item 5 uses the runbook-level HANDOFF, since the id comes from the log. Local times Brussels (+02:00).

## 2026-10-15 12:37 — 000360-small-model
- verdict: clean
- 1 lane: ok (accuracy: expertium_decay cal-ctl-s3 smoke (24.8 s, exit 0) then full decay, claims gpu, no timing flag; no reviews/s quoted by the handoff or docs) · 2 quiet: n/a (not timing; quiet.json is []) · 3 expected: ok (24 expected, 25.1 min real: 12:10:43–12:35:50 UTC, 1.05x) · 4 exit: ok (0; runbook logged "exit 0" and enqueued cal-ctl-s2/s3 scoring as 000362) · 5 handoff: ok (wt small-model HANDOFF.md "LAUNCHED 2026-10-15 12:18-12:20" at a6e6fac names runbook-next-control.log and the control stage; the id is in the runbook log) · 6 pushed: ok (main and small-model show no ahead commits; check_stray_outputs: 0 redundant, no different) · 7 docs: n/a (not timing) · 8 no waiting agent: ok (launcher: launched_by null, stdout_tty false, parents are the r01 queue runner and detached runbook-next.sh control; no agent process; stdin_tty true is not a violation) · 9 outside work: ok (000359 ended 12:10:43 and 000361 started after 000360 ended at 12:35:50 UTC; no cpu-heavy ticket overlapped; nvidia-smi not re-checked)
- notes: Runbook log line "[next 14:35:50] exit 0" (local). Item 5 uses the runbook-level HANDOFF, since the id comes from the log. Local times Brussels (+02:00).

## 2026-10-15 14:59 — 000361-small-model
- verdict: clean
- 1 lane: ok (accuracy: decay cal-ctx1024-s3 smoke then run, claims gpu, no timing flag) · 2 quiet: n/a (not timing; quiet.json is []) · 3 expected: ok (40 expected, 22.6 min real: 12:35:50–12:58:27 UTC, 0.57x) · 4 exit: ok (0; runbook logged "exit 0" and enqueued full-history scoring as 000363) · 5 handoff: ok (wt small-model artifacts/small-model/HANDOFF.md "LAUNCHED" at a6e6fac names runbook-next-context.log and the context stage; the id is in the runbook log) · 6 pushed: ok (small-model and main show no ahead commits; check_stray_outputs: 0 redundant, no different) · 7 docs: n/a (not timing) · 8 no waiting agent: ok (launcher: launched_by null, stdout_tty false, parents are the r01 queue runner and detached runbook-next.sh context; no agent process; stdin_tty true is not a violation) · 9 outside work: ok (000362 registered during 000361 and waited behind it on gpu; no other ticket overlapped; no cpu-heavy ticket; nvidia-smi at check time lists no CUDA compute process)
- notes: Uncommitted in wt small-model: heldout.jsonl and runbook-next.sh (not committed, per rules). Runbook log line "[next 14:58:27] exit 0" (local). Item 5 uses the runbook-level HANDOFF, since the id comes from the log. Local times Brussels (+02:00). The 000360 entry is stamped 12:37 (UTC) while others are local; log-only inconsistency.

## 2026-10-15 15:23 — 000362-small-model
- verdict: clean (0 violations)
- 1 lane: ok (accuracy: full-history scoring of cal-ctl-s2/s3 w8+s8, claims gpu, no timing flag; the log's 44,090 review-evals/s is incidental and no handoff or doc quotes it) · 2 quiet: n/a (not timing; quiet.json is []) · 3 expected: ok (27 expected, 24.2 min real: 12:58:27–13:22:40 UTC, 0.9x) · 4 exit: ok (0)
- 5 handoff: ok (wt small-model HANDOFF.md "LAUNCHED" at a6e6fac, "next" row names the control stage, cal-ctl-s2/s3 labels and runbook-next-control.log; the id is in the runbook log, as accepted for 000334 onward) · 6 pushed: ok (small-model and main show no ahead commits; check_stray_outputs: 0 redundant, no different) · 7 docs: n/a (not timing) · 8 no waiting agent: ok (launcher: launched_by null, stdout_tty false, parents are the r01 queue runner and detached runbook-next.sh control; no agent process) · 9 outside work: ok (no timing or cpu-heavy ticket overlapped 12:58–13:23 UTC; 000361 ended as 000362 started; nvidia-smi not re-checked)
- notes: 464/464 users scored (log "464/464 user 1479", 1446 s), so the scoring is complete. 000364 (scoring resume, expected 15) is the unconditional resume step that score() in runbook-next.sh enqueues after every scoring stage, not a failure. Uncommitted in wt small-model: heldout.jsonl and runbook-next.sh (not committed, per rules). Local times Brussels (+02:00).

## 2026-10-15 16:01 — 000363-small-model
- verdict: clean (0 violations)
- 1 lane: ok (accuracy: full-history scoring of cal-ctx1024-s1/s2/s3, claims gpu, no timing flag; the log's 43,536 review-evals/s is incidental and no handoff or doc quotes it) · 2 quiet: n/a (not timing; quiet.json is []) · 3 expected: ok (38 expected, 36.8 min real: 13:22:40–13:59:28 UTC, 0.97x) · 4 exit: ok (0; runbook logged "exit 0" and enqueued the resume as 000365) · 5 handoff: ok (wt small-model HANDOFF.md names runbook-next-context.log, the context stage and heldout.jsonl; the id is in the runbook log) · 6 pushed: ok (small-model and main show no ahead commits; check_stray_outputs: 0 redundant, no different) · 7 docs: n/a (not timing) · 8 no waiting agent: ok (launcher: launched_by null, stdout_tty false, parents are the r01 queue runner and detached runbook-next.sh context; no agent process) · 9 outside work: ok (no timing or cpu-heavy ticket overlapped 13:22–13:59 UTC; scoring ran under the gpu claim; nvidia-smi now lists no CUDA compute process)
- notes: 464/464 users scored; heldout.jsonl has 464 rows for each of the three labels. Uncommitted in wt small-model: heldout.jsonl and heldout-report.json/.md, being processed by another agent (not flagged).

## 2026-10-15 16:01 — 000364-small-model
- verdict: clean (0 violations)
- 1 lane: ok (accuracy: scoring resume for cal-ctl-s2/s3, 0 users left, claims gpu, no timing flag) · 2 quiet: n/a (not timing; quiet.json is []) · 3 expected: ok (15 expected, 10.6 s real: 13:59:28–13:59:38 UTC, far under; no overrun) · 4 exit: ok (0; runbook logged "exit 0" and "done: control") · 5 handoff: ok (same wt small-model HANDOFF.md and runbook-next-control.log; the id is in the runbook log) · 6 pushed: ok (small-model and main show no ahead commits; check_stray_outputs: 0 redundant, no different) · 7 docs: n/a (not timing) · 8 no waiting agent: ok (launcher: launched_by null, stdout_tty false, parents are the r01 queue runner and detached runbook-next.sh control; no agent process) · 9 outside work: ok (queued behind 000363 with no overlap; no cpu-heavy ticket)
- notes: Unconditional resume step from score() in runbook-next.sh; it did no work ("464 users, 0 to score"). Not a violation, but each such step costs a queue slot and a 15-min estimate for ~10 s of work. Proposal for the main session: skip the resume ticket when 0 users remain.

## 2026-10-15 16:01 — 000365-small-model
- verdict: clean (0 violations)
- 1 lane: ok (accuracy: scoring resume for cal-ctx1024-s1/s2/s3, 0 users left, claims gpu, no timing flag) · 2 quiet: n/a (not timing; quiet.json is []) · 3 expected: ok (15 expected, 8.9 s real: 13:59:38–13:59:46 UTC, far under; no overrun) · 4 exit: ok (0; runbook logged "exit 0" and "done: context") · 5 handoff: ok (same wt small-model HANDOFF.md and runbook-next-context.log; the id is in the runbook log) · 6 pushed: ok (small-model and main show no ahead commits; check_stray_outputs: 0 redundant, no different) · 7 docs: n/a (not timing) · 8 no waiting agent: ok (launcher: launched_by null, stdout_tty false, parents are the r01 queue runner and detached runbook-next.sh context; no agent process) · 9 outside work: ok (started after 000364 ended, no overlap; no cpu-heavy ticket)
- notes: Same unconditional resume as 000364, no work done. Both stages ended "done:" with exit 0; no re-queue needed. Local times Brussels (+02:00).

## 2026-10-15 16:40 — 000366-small-model
- verdict: clean (0 violations)
- 1 lane: ok (accuracy: decay cal-ctx2048-s1 smoke (27 s, exit 0) then full run, claims gpu, no timing flag; no reviews/s quoted as a speed result in the handoff or docs) · 2 quiet: n/a (not timing; quiet.json is []) · 3 expected: ok (45 expected, 25.6 min real: 14:13:36–14:39:12 UTC, 0.57x) · 4 exit: ok (0; runbook logged "exit 0" at 16:39:12 local and enqueued scoring as 000367) · 5 handoff: ok (wt small-model HANDOFF.md "LAUNCHED 2026-10-15 ~16:40: probe-scale" names runbook-next-probe-scale.log, the ctx2048 stage and chunk-pick.json; the id is in the runbook log) · 6 pushed: ok (main and small-model show no ahead commits; check_stray_outputs: 0 redundant, no different) · 7 docs: n/a (not timing) · 8 no waiting agent: ok (launcher: launched_by null, stdout_tty false, parents are the r01 queue runner and the detached runbook-next.sh probe-scale; no agent process) · 9 outside work: ok (000365 ended before 000366 started, no timing or cpu-heavy ticket overlapped; nvidia-smi lists only desktop WDDM apps, no CUDA compute process)
- notes: Chain step 1 of probe-scale (commit e9e2250, user go). 000367 (scoring cal-ctx2048-s1) is not audited here. Uncommitted in wt small-model: heldout.jsonl (tracked, modified; not committed, not an ahead commit). Local times Brussels (+02:00).

## 2026-10-15 16:57 — 000367-small-model, 000368-small-model
- verdict: clean (0 violations)
- 1 lane: ok (accuracy: full-history scoring of cal-ctx2048-s1 and its resume, claims gpu, no timing flag; the log's 31,986 review-evals/s is incidental and no handoff or doc quotes it) · 2 quiet: n/a (not timing; quiet.json is []) · 3 expected: ok (000367: 16 expected, 17.1 min real, 14:39:12–14:56:15 UTC, 1.07x; 000368: 15 expected, 11 s real) · 4 exit: ok (0 for both; runbook logged "exit 0" and enqueued the resume as 000368, which logged "done: ctx2048") · 5 handoff: ok (committed small-model HANDOFF.md e9e2250 "LAUNCHED 2026-10-15 ~16:40: probe-scale" names runbook-next-probe-scale.log, the ctx2048 stage and chunk-pick.json; the ids are in the runbook log) · 6 pushed: ok (small-model and main show no ahead commits; heldout.jsonl modified in the wt, uncommitted, not ahead; check_stray_outputs: 0 redundant, no different) · 7 docs: n/a (not timing) · 8 no waiting agent: ok (launcher: launched_by null, stdout_tty false, parents are the r01 queue runner and detached runbook-next.sh ctx2048; no agent process) · 9 outside work: ok (000367 and 000368 ran back to back with no timing or cpu-heavy ticket overlapping; 000369 started after 000368 and is not part of this audit; the nvidia-smi listing I took does not confirm its CUDA process)
- notes: 000368 is the unconditional resume and did no work ("464 users, 0 to score", 11 s), same as 000364 and 000365. Not a failure; the proposal to skip the resume when 0 users remain still stands. Local times Brussels (+02:00).

## 2026-10-15 18:35 — 000370-small-model (000369-small-model cancelled by hand, no separate audit)
- verdict: clean (0 violations)
- 1 lane: ok (accuracy: cached-KD training, claims gpu, no timing flag; the log's 80,842 reviews/s is not quoted as a speed result in the handoff or docs) · 2 quiet: n/a (not timing; quiet.json is []) · 3 expected: ok (71 expected, 77.0 min real: 15:17:34–16:34:35 UTC, 1.08x) · 4 exit: ok (3 = "stop after 1 epoch", by design per HANDOFF "exit 3 = more epochs remain"; runbook treats 3 as success and enqueued 000371 scoring) · 5 handoff: ok (wt small-model HANDOFF.md, commit 09d0cb7 "Override 2026-10-15 17:17", names runbook-next-scale-ctx2048.log, run scale-w64kd-gate-cached-ctx2048 and the 1,024 to 2,048 override; the ids are in the runbook log) · 6 pushed: ok (main and small-model show no ahead commits; check_stray_outputs: 0 redundant, no different) · 7 docs: n/a (not timing) · 8 no waiting agent: ok (launcher: launched_by null, stdout_tty false, parents are the r01 queue runner and the detached runbook-next.sh scale; no agent process) · 9 outside work: ok (no timing or cpu-heavy ticket overlapped; nvidia-smi lists no CUDA compute process; 000371 scoring is running under the gpu claim, not audited here)
- notes: 000369 (ctx1024) was cancelled by hand after about 20 min, before any checkpoint, after the user approved switching to 2,048 chunks; it gets no separate audit. Local times Brussels (+02:00).

## 2026-10-15 18:40 — 000371-small-model
- verdict: clean (0 violations)
- 1 lane: ok (accuracy: epoch 1 gate scoring of s-w64kd-gate-ctx2048-e1 plus references, claims gpu, no timing flag; the log's 52k review-evals/s is not quoted as a speed result in the handoff or docs) · 2 quiet: n/a (not timing; quiet.json is []) · 3 expected: ok (15 expected, 5.3 min real: 16:34:35–16:39:52 UTC, 0.35x) · 4 exit: ok (0; runbook logged "exit 0", gate verdict go, and enqueued epoch 2 as 000372) · 5 handoff: ok (wt small-model artifacts/small-model/HANDOFF.md, commits e9e2250 and 09d0cb7, names runbook-next-scale-ctx2048.log, run scale-w64kd-gate-cached-ctx2048 and the gate output; the id is in the runbook log) · 6 pushed: ok (main and small-model show no ahead commits; check_stray_outputs: 127072 ignored files, 0 redundant, no different) · 7 docs: n/a (not timing) · 8 no waiting agent: ok (launcher: launched_by null, stdout_tty false, parents are the r01 queue runner and the detached runbook-next.sh scale; no agent process) · 9 outside work: ok (no timing or cpu-heavy ticket overlapped; started right after 000370 ended; 000372 is running under gpu and is not audited here; nvidia-smi not checked)
- notes: Gate 1 verdict go (curve +3.86%, instant +5.04% vs fork; both Δ upper95 below 0). Local times Brussels (+02:00).

## 2026-10-15 19:42 — 000372-small-model
- verdict: clean (0 violations)
- 1 lane: ok (accuracy training, no timing flag; its 102,143 reviews/s log figure is not quoted as speed) · 2 quiet: n/a (quiet.json is []) · 3 expected: ok (61.0 → 61.1 min) · 4 exit: ok (3 = designed "more epochs remain"; runbook enqueued epoch-2 gate 000373) · 5 handoff: ok (wt small-model HANDOFF 09d0cb7 names the run and runbook-next-scale-ctx2048.log) · 6 pushed: ok (main and small-model show no ahead; stray check 0 different) · 7 docs: n/a (not timing) · 8 no waiting agent: ok (launched_by null, stdout_tty false, parents are r01 queue runner and detached runbook-next.sh scale) · 9 outside work: ok (no timing or cpu-heavy ticket overlapped; nvidia-smi not checked)
- notes: User asked to stop after the epoch-2 gate, so the epoch-3 ticket will be cancelled by hand; expected, not a violation. Gate 000373 (epoch-2 scoring) is queued.

## 2026-10-15 19:46 — 000373-small-model, 000374-small-model
- verdict: 1 violation
- 1 lane: ok (accuracy: epoch-2 gate scoring and a cancelled epoch-3 training, claims gpu, no timing flag; the 39k review-evals/s in the gate log is not quoted as speed) · 2 quiet: n/a (not timing; quiet.json is []) · 3 expected: ok (000373: 15 expected, 3.4 min real, 0.23x; 000374: 61 expected, 10 s real, stopped by hand) · 4 exit: ok (000373 exit 0, gate GO; 000374 exit 1 is the user-ordered stop, intended) · 5 handoff: ok (wt small-model HANDOFF.md, 09d0cb7 and the uncommitted-to-remote cfabde1 name runbook-next-scale-ctx2048.log, the run and the epoch-3 resume) · 6 pushed: VIOLATION (wt small-model is ahead 1: cfabde1 "PAUSED 2026-10-15 19:44 handoff", committed 19:46, not pushed; main shows no ahead commits; check_stray_outputs: 127071 ignored, 0 redundant, 0 different) · 7 docs: n/a (not timing) · 8 no waiting agent: ok (launched_by null, stdout_tty false, parents are the r01 queue runner and the detached runbook-next.sh scale) · 9 outside work: ok (000373 and 000374 did not overlap a timing or cpu-heavy ticket; nvidia-smi shows no CUDA compute process now; the 000374 pids are gone)
- notes: 000374 has no line in history.jsonl; its record is artifacts/coordination/queue/stale/000374-small-model.json (state "running", reason "cancelled by small-model", retired 17:44:30 UTC = 19:44:30 local, no exit_code). Gate 2 GO (curve +3.24% vs fork, projected final +2.45%). Local times Brussels (+02:00).
- correction 19:50: item 6 resolved. cfabde1 was pushed to origin/small-model right after the audit's check (the HANDOFF agent committed and pushed in parallel; the gap was a race, not a missed push). small-model is now even with origin.

## 2026-10-16 00:19 — 000375-small-model, 000376-small-model
- verdict: clean (0 violations)
- 1 lane: ok (accuracy: epoch 1 and epoch 2 gate re-runs from cached scores, claims gpu, no timing flag; the log reports "0 to score", so no reviews/s is quoted by the handoff or docs) · 2 quiet: n/a (not timing; quiet.json is []) · 3 expected: ok (15 expected each; 13.0 s and 9.6 s real, far under, as expected for cached re-runs) · 4 exit: ok (0 for both; runbook logged "exit 0" at 00:16:00 and 00:16:10 local, GO for both gates) · 5 handoff: ok (wt small-model HANDOFF.md commit 19cdd15, section "RESUMED 2026-10-16 00:15", names 000375, 000376, runbook-next-scale-ctx2048.log and the run; output heldout.jsonl is named in the LAUNCHED section; the ids are in the runbook log) · 6 pushed: ok (small-model and main show no ahead commits; check_stray_outputs: 127073 ignored, 0 redundant, 0 different; heldout.jsonl modified in the wt is the known uncommitted change, not ahead) · 7 docs: n/a (not timing) · 8 no waiting agent: ok (launcher: launched_by null, stdout_tty false, parents are the r01 queue runner and the detached runbook-next.sh scale; no agent process; stdin_tty true is not a violation) · 9 outside work: ok (000375 ran 00:15:48–00:16:00 and 000376 00:16:01–00:16:10 local, no timing or cpu-heavy ticket overlapped; nvidia-smi at check time lists no CUDA compute process; 000377 epoch-3 training started after 000376 ended and is not audited here)
- notes: Gate 1 GO (curve +3.86% vs fork), gate 2 GO (curve +3.24% vs fork), matching the PAUSED numbers. Local times Brussels (+02:00).

## 2026-10-16 01:12 — 000377-small-model
- verdict: clean (0 violations)
- 1 lane: ok (accuracy: cached-KD training epoch 3/4 of scale-w64kd-gate-cached-ctx2048, claims gpu, no timing flag; its 115,273 reviews/s is a training figure, and no handoff or doc quotes it as a speed result) · 2 quiet: n/a (not timing; quiet.json is []) · 3 expected: ok (61 expected, 54:08 real, 0.89x) · 4 exit: ok (exit 3 is the designed "more epochs remain"; runbook logged it at 01:10:19 local and registered 000378 epoch 4/4 at once) · 5 handoff: ok (wt small-model HANDOFF.md commit 19cdd15, section "RESUMED 2026-10-16 00:15", names 000377, the run and runbook-next-scale-ctx2048.log; the ctx2048 rule override is recorded under "Override 2026-10-15 17:17", commit 09d0cb7) · 6 pushed: ok (small-model and main show no ahead commits; check_stray_outputs: 127073 ignored, 0 also tracked on another branch, 0 redundant, 0 different; heldout.jsonl modified in the wt is the known uncommitted change) · 7 docs: n/a (not timing) · 8 no waiting agent: ok (launcher: launched_by null, stdout_tty false, parents are the r01 queue runner and the detached runbook-next.sh scale; no agent process) · 9 outside work: ok (no other ticket overlapped 22:16:11–23:10:19 UTC; 000375/000376 ended 22:16:10; no cpu-heavy or timing ticket; nvidia-smi not run, since 000378 is on the GPU)
- notes: 000378 (epoch 4/4) was running at audit time and is not audited. RESUMED handoff says the runbook runs an "epoch-3 gate", but runbook-next.sh gates only after epochs 1 and 2 (`epoch -le 2`), so no e3 gate runs; the handoff text is wrong, not a flow violation. The "~98k reviews/s" in that handoff is a pre-run estimate. Times Brussels (+02:00).

## 2026-10-16 02:09 — 000378-small-model
- verdict: clean (0 violations)
- 1 lane: ok (accuracy: cached-KD training epoch 4/4 of scale-w64kd-gate-cached-ctx2048, claims gpu, no timing flag; its 109,637 reviews/s is a training figure, and no handoff or doc quotes it as a speed result) · 2 quiet: n/a (not timing; quiet.json is []) · 3 expected: ok (61 expected, 56.9 min real, 0.93x) · 4 exit: ok (exit 0; runbook logged it at 02:07:11 local, no e4 gate by design, 000379 enqueued at 02:07:15) · 5 handoff: ok (wt small-model HANDOFF.md commits 19cdd15 and 360ad2d, section "RESUMED 2026-10-16 00:15", name the run, runbook-next-scale-ctx2048.log and the epoch-4 follow-up; the id 000378 is taken from the runbook log) · 6 pushed: ok (small-model and main show no ahead commits; check_stray_outputs: 127073 ignored, 0 redundant, 0 different; heldout.jsonl modified in the wt is the known uncommitted change) · 7 docs: n/a (not timing) · 8 no waiting agent: ok (launcher: launched_by null, stdout_tty false, parents are the r01 queue runner and the detached runbook-next.sh scale) · 9 outside work: ok (no other ticket overlapped 23:10:19–00:07:11 UTC; 000377 ended at 23:10:19; no cpu-heavy or timing ticket; nvidia-smi not run, since 000379 is on the GPU)
- notes: Epoch 4 has no gate by design (runbook-next.sh gates only after epochs 1-2), so none is expected. The "~98k reviews/s" in the RESUMED handoff is a pre-run estimate. 000379 (0.25-epoch decay, started 02:07:15 local) is running and not audited here. Times Brussels (+02:00).

## 2026-10-16 02:36 — 000379-small-model
- verdict: clean (0 violations)
- 1 lane: ok (accuracy: cached-KD 0.25-epoch decay of scale-w64kd-gate-cached-ctx2048, claims gpu, no timing flag; result.json reviews_per_second 58,536 is a training figure, and no handoff or doc quotes it) · 2 quiet: n/a (not timing; quiet.json is []) · 3 expected: ok (26 expected, 27.2 min real: 00:07:15–00:34:25 UTC, 1.05x) · 4 exit: ok (0; runbook logged "exit 0" at 02:34:25 local and enqueued scoring as 000380)
- 5 handoff: ok (wt small-model HANDOFF.md, commits 19cdd15 and 360ad2d, RESUMED section names runbook-next-scale-ctx2048.log and the run with the decay step; the id and the decay output directory are in the log's "[decay]" line, as accepted for earlier runbook steps) · 6 pushed: ok (main and small-model show no ahead commits; check_stray_outputs: 127073 ignored, 0 redundant, 0 different) · 7 docs: n/a (not timing) · 8 no waiting agent: ok (launcher: launched_by null, stdout_tty false, parents are the r01 queue runner and the detached runbook-next.sh scale, nohup + disown) · 9 outside work: ok (no timing or cpu-heavy ticket in 00:07–00:35 UTC; 000378 ended 00:07:11; nvidia-smi lists only display processes, WDDM may hide CUDA; 000380 is running and was not touched)
- notes: checkpoint expertium/E89-F65e-F77a/master.pth exists (1,489,805 bytes, written 02:34 local) with result.json and power_summary.json; decay ran with --evaluate none, so no compare step. Local times Brussels (+02:00). HANDOFF does not name the decay output directory itself, only the log does; main session may want that in the next RESUMED note.

## 2026-10-16 03:05 — 000380-small-model, 000381-small-model
- verdict: clean (0 violations)
- 1 lane: ok (accuracy: full-history scoring and resume of s-w64kd-gate-ctx2048-e4 and -dec, claims gpu, no timing flag; the log's 41,348 review-evals/s is incidental and no handoff or doc quotes it) · 2 quiet: n/a (not timing; quiet.json is []) · 3 expected: ok (000380: 30 expected, 25.8 min real: 02:34:26–03:00:12 local, 0.86x; 000381: 20 expected, 10.2 s real) · 4 exit: ok (0 and 0; runbook logged "exit 0" and "done: scale" at 03:00:22 local)
- 5 handoff: ok (wt small-model HANDOFF.md, committed, "RESUMED 2026-10-16 00:15" names runbook-next-scale-ctx2048.log and the run; "DONE 03:00" names 000380/000381 by id; time limits 2400 s and 1200 s match runbook-next.sh lines 211 and 213, so no override record is needed) · 6 pushed: ok (small-model and main show no ahead commits; check_stray_outputs: 127074 ignored, 0 redundant, 0 different; uncommitted heldout.jsonl and heldout-report files are the other agent's, not ahead commits) · 7 docs: n/a (not timing)
- 8 no waiting agent: ok (launcher: launched_by null, stdout_tty false; parents are the r01 queue runner and the detached runbook-next.sh scale, nohup + disown; no agent process) · 9 outside work: ok (no timing or cpu-heavy ticket in history for 00:34–01:00 UTC; nvidia-smi lists no CUDA compute process, which WDDM may hide; 000382 (SM04 timing, gpu + cpu-heavy) is running now, started after 000381 released the GPU, and is not audited here)
- notes: 000381 is the unconditional scoring resume and did no work ("464 users, 0 to score", 10 s, against a 20-min estimate), the same as 000364, 000365 and 000368; the proposal to skip it when 0 users remain still stands. Local times Brussels (+02:00).

## 2026-10-16 01:24 — 000382-small-model, 000383-small-model, 000384-small-model
- verdict: 2 violations
- 1 lane: ok (000382 and 000384 timing: true; 000383 accuracy held-out scoring, no timing flag, its log's 18,381 and 17,305 review-evals/s are incidental and no handoff or doc quotes them) · 2 quiet: ok (timing tickets 000382 and 000384; quiet.json is [], so no window to fall in) · 3 expected: ok (000382 15 expected, 4.6 min real, 0.30x; 000383 15 expected, 13.5 min real, 0.90x; 000384 25 expected, failed after 1.1 s) · 4 exit: ok for 000382 and 000383 (0); 000384 exit 1, handled by re-queue as 000386 (waiting; fix in da60b34), but see notes · 5 handoff: VIOLATION (wt small-model HANDOFF.md, last commit 9aa0881 at 03:00 local, names none of 000382-000384, chain-q1-q3.sh or chain-q1-q3.log; the Q1-Q3 plan is only in docs/SMALL_MODEL.md "Queue 2026-10-16") · 6 pushed: ok (small-model and main show no ahead commits; check_stray_outputs: 127074 ignored, 0 redundant, 0 different; the uncommitted heldout.jsonl in the wt holds the 000383 rows, pending the write-up) · 7 docs: VIOLATION (000382 processed in docs/SMALL_MODEL.md, e1ba148, but docs/GPU_OPTIMIZATIONS.md has no SM04 entry; 000384 pending, not processed) · 8 no waiting agent: ok (launched_by null, stdout_tty false, no agent in the parent chain: queue runner and bash chain-q1-q3.sh; the chain's launch command is not committed, so detachment is not confirmed from files) · 9 outside work: ok (000380 ended 01:00:12 UTC, 000381 01:00:22; 000382 01:01:51-01:06:24; 000383 01:06:24-01:19:55, gpu only; 000384 from 01:19:55; no timing overlap; expected_minutes set on all; nvidia-smi not run, 000385 holds the GPU now)
- notes: (a) chain-q1-q3.sh bug, NOT fixed (chain finished, not reused): the echo lines read $? after $(date ...), so "Q<n> exit" always logs 0; the logged "Q3 exit 0" was 000384's exit 1. Q1 and Q2 lines have the same bug (their records say 0). (b) 000384 failed in expertium_speed.py prepare (FileExistsError: speed-ctx.sh created the output dir); fixed in da60b34, requeued as 000386. (c) 000383 has no matching handoff rule, so no override record is needed. 000385 (extend epoch 5) is running and was not audited. Times Brussels (+02:00).

## 2026-10-16 04:24 — 000385-small-model
- verdict: 1 violation
- 1 lane: ok (accuracy: epoch 5/6 of scale-w64kd-gate-cached-ctx2048, claims gpu, no timing flag; the log's 103,087 reviews/s is a training figure, and no handoff or doc quotes it as speed) · 2 quiet: n/a (not timing; quiet.json is []) · 3 expected: ok (66 expected, 60.5 min real: 01:20:20–02:20:51 UTC, 0.92x) · 4 exit: ok (3 = more epochs remain; runbook accepts 3, checks the e5 checkpoint, enqueued gate 000388 at 04:20:51 local) · 5 handoff: VIOLATION (override record missing: 4 → 6 epochs and the 66-min budget differ from the handoff's rule "4 epochs", EPOCH_MIN 59, but the committed HANDOFF had no queue section at launch (03:20 local; the section is in a2504d8, committed 03:29), and the section gives no override, reason or user instruction; the plan is only in docs/SMALL_MODEL.md SM14/Q4) · 6 pushed: ok (small-model and main show no ahead commits; check_stray_outputs: 127076 ignored, 0 different, 0 redundant) · 7 docs: n/a (not timing) · 8 no waiting agent: ok (launched_by null, stdout_tty false, parents are the r01 queue runner and the detached runbook-2026-10-16.sh extend, nohup + disown; no agent process) · 9 outside work: ok (no timing or cpu-heavy ticket in history for 01:20–02:21 UTC; 000386 (timing, gpu + cpu-heavy) started 02:20:51, the same second 000385 released the GPU; 000387 waiting; nvidia-smi not run)
- notes: Times Brussels (+02:00). SMALL_MODEL.md "Re-assessment" (~03:25) predicted epoch 5 at 54–57 min at 109–115k reviews/s; actual 59.7 min at 103,087/s (training figure, not a speed result). Main session to add the override record to the small-model HANDOFF (4 → 6 epochs, reason, user instruction) and decide on the epoch-6 run.

## 2026-10-16 04:38 — 000386-small-model, 000387-small-model, 000388-small-model
- verdict: 2 violations
- 1 lane: ok (000386 and 000387 timing: true; 000388 is accuracy gate scoring, no timing flag, and no handoff or doc quotes its figures as speed) · 2 quiet: n/a (quiet.json is []) · 3 expected: ok (000386 25 expected, 6.96 min real, 0.28x; 000387 15 expected, 4.74 min, 0.32x; 000388 6 expected, 3.56 min, 0.59x) · 4 exit: ok (0 for all three; inside 000386 the case w64-ctx2048-b32 exited 1 by design after CUDA OOM, recorded in GPU_OPTIMIZATIONS S06 and speed-ctx-20261016/summary.md) · 5 handoff: VIOLATION (000387 and its output cpu-timing-sm18.json are named in no committed HANDOFF.md on small-model; 000388 names runbook-2026-10-16-extend.log and launch-q4-after-chain.sh, but neither runbook-2026-10-16.sh nor its gate output gate-scale-w64kd-gate-cached-ctx2048-e5-extend.json; 000386 ok: "requeued as 000386", output speed-ctx-20261016/; override record aeecd05 present) · 6 pushed: ok (small-model and main show no ahead commits; check_stray_outputs: 127073 ignored, 0 redundant, 0 different) · 7 docs: ok (000386 in S06 row and 000387 in S08 row of docs/GPU_OPTIMIZATIONS.md, commit f5fef5f; 000388 n/a, not timing) · 8 no waiting agent: ok (launched_by null, stdout_tty false; parents are the r01 queue runner and nohup for 000386 and 000387, the detached runbook extend with nohup + disown for 000388; no agent process) · 9 outside work: ok (000386 02:20:51–02:27:48 UTC, 000387 02:27:48–02:32:32, no overlapping cpu-heavy or timing ticket; 000385 ended 02:20:51; 000388 from 02:32:32 is gpu only; nvidia-smi now lists a non-queue python.exe, pid 9920, under .cache\codex-runtimes, not identified as a GPU job)
- notes: The override record aeecd05 exists but was committed 04:24 local, after the 03:20 launch of the extend stage; already reported under 000385, not counted again. The 000388 gate rows are in the uncommitted wt heldout.jsonl (known). The HANDOFF fix for both violations is for the main session to decide. Local times Brussels (+02:00).

## 2026-10-16 06:05 — 000389-small-model, 000390-small-model
- verdict: clean (0 violations)
- 1 lane: ok (both accuracy: epoch 6/6 training and 0.25-epoch decay of scale-w64kd-gate-cached-ctx2048, no timing flag; the log's 103,473 reviews/s is a training figure, and no handoff or doc quotes it as speed) · 2 quiet: n/a (not timing; quiet.json is []) · 3 expected: ok (000389 66 expected, 60.2 min real, 0.91x; 000390 27 expected, 27.1 min real, 1.00x) · 4 exit: ok (0 for both) · 5 handoff: ok (wt small-model HANDOFF.md, commit 1271920, names the extend runbook, its log runbook-2026-10-16-extend.log and decay dir scale-w64kd-gate-cached-ctx2048-e6-decay; 000389 named, 000390 id from the log; override aeecd05 (04:24 local) predates the 000389 enqueue at 04:36 local) · 6 pushed: ok (small-model and main show no ahead commits; check_stray_outputs: 127073 ignored, 0 different, 0 redundant) · 7 docs: n/a (not timing) · 8 no waiting agent: ok (launched_by null, stdout_tty false; parents are the r01 queue runner and the detached runbook-2026-10-16.sh extend; no agent process) · 9 outside work: ok (000388 ended 02:36:05 UTC, 000389 02:36:06-03:36:19 UTC, 000390 03:36:21-04:03:24 UTC; no timing or cpu-heavy ticket in that span; 000391 started after 04:03:24; nvidia-smi now lists one python.exe, pid 2892, not identified)
- notes: Times Brussels (+02:00). The wt still has the uncommitted heldout.jsonl (000383 and 000388 rows, pending write-up; not an ahead commit). 000391 (464-user scoring) left running and untouched.

## 2026-10-16 07:38 — 000391-small-model, 000392-small-model, 000393-small-model, 000394-small-model, 000395-small-model
- verdict: 1 violation
- 1 lane: VIOLATION (000393 is accuracy with no timing flag, but its wall time is quoted as a speed result: SMALL_MODEL.md "Result 2026-10-16 07:33" gives "38:35 against 27:03 ... = 1.43x", and the HANDOFF Q6 bullet says "1.43x slower"; 000392 and 000394 are timing: true; 000391 and 000395 are accuracy with no speed quotes) · 2 quiet: n/a (quiet.json is []) · 3 expected: ok (000391 30 expected, 31:54 real, 1.06x; 000392 12 expected, 0:44, failed; 000393 40 expected, 38:35, 0.96x; 000394 12 expected, 3:17, 0.27x; 000395 16 expected, 14:55, 0.93x) · 4 exit: ok (000391, 000393, 000394, 000395 exit 0; 000392 exit 1 from CUDA OOM, fixed in df64fd9 and re-queued as 000394; chain-q5-q6.sh continued to Q6 by design) · 5 handoff: ok for 000391, 000393, 000395 (HANDOFF 1271920 names runbook-2026-10-16-extend.log, chain-q5-q6.sh and its log, and cal-ctx4096-e6; ids from the logs); write-up in progress for 000392 and 000394 (Q5 progress note being written; the committed HANDOFF does not yet name q5-rerun.sh or q5-rerun.log) · 6 pushed: ok (small-model, main and s05-batched show no ahead commits; check_stray_outputs: 130539 ignored, 0 redundant, none different listed) · 7 docs: pending for 000392 and 000394 (write-up in progress; the S05 row of docs/GPU_OPTIMIZATIONS.md has no 000394 result yet); n/a for 000391, 000393, 000395 · 8 no waiting agent: ok (launched_by null, stdout_tty false; parents are the r01 queue runner and the chain or rerun bash script, no agent process) · 9 outside work: ok (no timing or cpu-heavy overlap: 000392 04:35:44–04:36:28 UTC and 000394 05:15:05–05:18:21 UTC, both gpu + cpu-heavy; nvidia-smi lists no identifiable CUDA compute process; 000396 is running and was not audited)
- notes: The crashed partial run 000392 is quoted as "2.05x" in the S05 row and SMALL_MODEL.md, labelled partial; the rerun 000394 measured 0.78x, so the S05 row needs the rerun result. The chain's "Q5 compare exit 0" ran on the crashed partial output (s05-check.jsonl) and means only that the script ran, not that the check passed. Local times Brussels (+02:00).

## 2026-10-16 09:22 — 000398-small-model

- verdict: 1 violation (operator-caused: code merged into a worktree during a running ticket)

- 1 lane: ok (accuracy training, no timing flag; its in-passing rev/s is not quoted in HANDOFF or docs) · 2 quiet: n/a (quiet.json is []) · 3 expected: ok (66 expected, 41:13 real, 0.62x) · 4 exit: ok with follow-up (exit 1; 000400 re-queued 09:20:49, state waiting) · 5 handoff: ok (HANDOFF 5ded686 names runbook-2026-10-16b.sh cont, its log and the s-w64kd-gate-ctx2048c-e7/-e8/-dec8 labels; id 000398 taken from the log) · 6 pushed: ok (small-model and main 0 ahead; check_stray_outputs: 130727 ignored, 0 different, 0 redundant; small-model has uncommitted heldout-report and heldout.jsonl edits, not ahead commits) · 7 docs: n/a (not timing) · 8 no waiting agent: ok (launched_by null, stdout_tty false, stdin_tty true; parents are the r01 queue runner and the runbook bash; no agent process) · 9 outside work: ok (397 ended 06:37:37 UTC as 398 started; no other ticket or cpu-heavy claim until 000399 started 07:19:14 UTC; nvidia-smi on WDDM lists no compute process, so not verifiable)

- VIOLATION (operator, outside the 9 items): branch small-model was fast-forwarded to 7deb4b1 (sm20, KD cache key change) at 09:18:48 Brussels while epoch 8 ran (reflog); the source watch failed the epoch at 09:18:50 with "Source changed during the experiment: scripts/expertium_options.py".

- notes: Times Brussels (+02:00). For the main session: (a) 000399 (Q8 ctx8192 epoch 7) started 09:19:14 because HANDOFF chains Q8 after "cont ended", which also fires on failure, so the re-queued 000400 waits about 80 min behind it; (b) 000400 runs on the post-fast-forward tree (SM20) while epochs 1-7 ran before it, confirm that is intended; (c) HANDOFF has no record of the failure or of 000400 (last commit 0576892, 09:05).

## 2026-10-16 12:32 — 000399-small-model
- verdict: 1 violation
- 1 lane: ok (accuracy training, no timing flag; 32,528 reviews/s is quoted in no HANDOFF or doc) · 2 quiet: n/a (not timing; quiet.json is []) · 3 expected: VIOLATION (80 → 190 min: 07:19:14–10:29:14 UTC, 190.0 min real, 2.37x; the runbook budget is FIRST_MIN=80 for a cold KD cache at chunk > 2048, runbook line 77) · 4 exit: ok (3 = stop after 1 epoch; runbook line 248 accepts it and enqueued the gate score 000401 at 12:29:15 local, then waits on it before epoch 8) · 5 handoff: ok (HANDOFF 4e98e5c, line 424, names 000399, runbook-2026-10-16b-cont8192.log, experiment scale-w64kd-gate-cached-ctx8192-cont and its labels) · 6 pushed: ok (wt small-model and main show no ahead commits; check_stray_outputs: 144505 ignored, 0 redundant, 0 different) · 7 docs: n/a (not timing) · 8 no waiting agent: ok (launched_by null, stdout_tty false, no agent in parents: r01 queue runner and runbook-2026-10-16b.sh cont; the launcher is detached per HANDOFF, its launch line is not in the record) · 9 outside work: ok (no other ticket or cpu-heavy claim 07:19–10:29 UTC; 000400 started 10:29 UTC after release; nvidia-smi lists no identifiable compute process)
- notes: The 190 min is 1.38x the HANDOFF's own estimate of about 2.3 h (line 412), which assumed about 44k reviews/s; the measured 32.5k is steady from the first 5% on, so the log shows no slow cache-fill phase and the cold-cache cause is not confirmed. Epoch 8 at 8192 is queued next with 66 min (runbook line 245, FIRST_MIN applies only to epoch 7), so the main session should set its budget before it runs. Times Brussels (+02:00).

## 2026-10-16 13:38 — 000400-small-model, 000401-small-model, 000402-small-model
- verdict: clean (0 violations)
- 1 lane: ok (all three accuracy, no timing flag; 000400 logs 102,977 rev/s in passing, quoted in no HANDOFF or doc; 000401/000402 log review-evals/s in passing, quoted nowhere) · 2 quiet: n/a (not timing; quiet.json is []) · 3 expected: ok (000400 66 expected, 60.7 min real, 0.92x; 000401 4 expected, 3.6 min, 0.89x; 000402 4 expected, 3.3 min, 0.82x) · 4 exit: ok (all 0; 000400 is the re-queue of 000398, whose failed attempt sits in run/epoch-08-attempt-1) · 5 handoff: ok (committed HANDOFF 4e98e5c names 000400, runbook-2026-10-16b-cont-rerun.log and epoch-08-attempt-1; 000401/000402 are covered by its runbook-2026-10-16b.sh cont, runbook-2026-10-16b-cont8192.log and the ctx8192c-e7 / ctx2048c-e8 labels, ids from the log) · 6 pushed: ok (small-model and main 0 ahead; check_stray_outputs: 144505 ignored, 0 different, 0 redundant; small-model has uncommitted heldout.jsonl and heldout-report edits, not ahead commits) · 7 docs: n/a (not timing) · 8 no waiting agent: ok (launched_by null, stdout_tty false, stdin_tty true; parents are the r01 queue runner and the runbook bash; no agent process) · 9 outside work: ok (000400 10:29:14–11:29:53 UTC, 000401 to 11:33:26, 000402 to 11:36:43; no timing ticket or cpu-heavy claim 09:00–13:00 UTC; nvidia-smi lists no compute process, so not verifiable)
- notes: Times Brussels (+02:00). For the main session: (a) the open question from the 09:22 entry still has no record in HANDOFF: 000400 runs on the post-SM20 tree while e1-e7 ran before the fast-forward; (b) 000401 and 000402 both append to the same heldout.jsonl, which is uncommitted in the small-model worktree (+3,220 rows), so the commit of those rows is a decision for the main session.

## 2026-10-16 17:35 — 000403-small-model, 000404-small-model, 000405-small-model, 000406-small-model, 000407-small-model, 000408-small-model
- verdict: 1 violation (000403 budget overrun, recurring with 000399)
- 1 lane: ok (all accuracy or heldout scoring, no timing flag; no reviews/s quoted in HANDOFF or docs) · 2 quiet: n/a (quiet.json is []) · 3 expected: VIOLATION (000403 66 → 123 min, 1.86x); ok: 000404 27 → 27.2 min, 000405 4 → 3.7, 000406 30 → 21.8, 000407 27 → 38.6 (1.43x), 000408 30 → 21.2 · 4 exit: ok (all 0) · 5 handoff: ok (HANDOFF 44251e2 names runbook-2026-10-16b.sh cont, runbook-2026-10-16b-cont8192.log and the ctx8192c labels; ids from the log) · 6 pushed: ok (small-model and main 0 ahead; check_stray_outputs: 144503 ignored, 0 different, 0 redundant; small-model has uncommitted heldout.jsonl and heldout-report edits, not ahead commits) · 7 docs: n/a (not timing) · 8 no waiting agent: ok (launched_by null, stdout_tty false, stdin_tty true; parents are the r01 queue runner and runbook-2026-10-16b.sh cont; no agent process) · 9 outside work: ok (no other ticket or cpu-heavy claim 11:36–15:33 UTC; nvidia-smi now lists no CUDA compute process, WDDM, so not verifiable)
- notes: Times Brussels (+02:00). For the main session: (a) runbook-2026-10-16b.sh line 245 gives epoch 8 66 min at chunk 8192 (only epoch FROM+1 gets FIRST_MIN), and 000403 ran 1.86x that; 000399 (epoch 7) ran 2.37x its 80 min. The 13:38 request to set the epoch-8 budget before it ran was not applied. Proposed rule: a per-chunk budget for 8192 epochs. (b) heldout.jsonl (+4,976 lines) and heldout-report.json/md are uncommitted in small-model, but the committed 17:32 HANDOFF table cites those scores; committing them is a decision for the main session. (c) 000409 was not audited; its history record shows exit 1 after 5 s (15:32:49–15:32:54 UTC).

## 2026-10-17 02:26 — 000409-small-model, 000410-small-model, 000411-small-model, 000412-small-model, 000413-small-model
- verdict: clean (0 violations; 000409 exit 1 handled by 000410)
- 1 lane: ok (all accuracy: decay training and 464-user scoring, no timing flag; HANDOFF 18:30 "~25k rev/s cold" matches the 16k log (25.4k avg); HANDOFF 21:14 "~15k rev/s" for 000412 does not match its log (18.3k avg) and is pace, not a speed claim) · 2 quiet: n/a (not timing; quiet.json is []) · 3 expected: ok (000410 90 expected, 61.3 min real, 0.68x; 000411 30, 14.4 min, 0.48x; 000412 90, 85.0 min, 0.94x; 000413 30, 14.2 min, 0.47x; 000409 failed in 5 s) · 4 exit: ok (000409 exit 1 from the chunk_reviews 16384 guard, handled by a4c9937 and the 000410 relaunch at 18:18 local; others exit 0) · 5 handoff: ok (HANDOFF.md at 1aceb44, sections 18:30, 19:36 and 21:14, names all five ids, both decay labels, output dirs and runbook-2026-10-16d-longdecay(32k).log) · 6 pushed: ok (small-model and main show no ahead commits; check_stray_outputs: 151476 ignored, 0 tracked on another branch, 0 redundant) · 7 docs: n/a (not timing) · 8 no waiting agent: ok (launched_by null, stdout_tty false, stdin_tty true; parents are the r01 queue runner and runbook-2026-10-16d.sh bash; no agent process) · 9 outside work: ok (all gpu only; no timing or cpu-heavy ticket in history 15:00–19:30 UTC; 000408 ended 15:32:13 UTC and 000409 started 15:32:49; 000414 is out of scope)
- notes: Times Brussels (+02:00). Closes note (c) of the 17:35 entry. The 21:14 pace figure should read ~18k rev/s, for the main session to correct. heldout.jsonl and heldout-report.* are uncommitted in small-model (known, not flagged). runbook-2026-10-16b.sh FIRST_MIN override (c7e94f7) covers note (a) of the 17:35 entry for future runs.

## 2026-10-17 11:08 — 000414-small-model, 000415-small-model, 000416-small-model, 000417-small-model, 000418-small-model, 000419-small-model
- verdict: 1 violation (000416 decay budget overrun, 27 → 47 min, 1.75x; recurring with 000407)
- 1 lane: ok (all accuracy or heldout scoring, no timing flag; HANDOFF 02:24 "~24k review presentations/s" is pace for the ETA, log averages ~23.2k, not quoted as speed) · 2 quiet: n/a (quiet.json is []) · 3 expected: VIOLATION (000416 27 → 47.3 min, 1.75x); ok: 000414 210 → 267.9 min (1.28x), 000415 4 → 4.0, 000417 30 → 23.5 (0.78x), 000418 90 → 64.1 (0.71x), 000419 30 → 15.1 (0.51x) · 4 exit: ok (all 0) · 5 handoff: ok (HANDOFF 2d10437 on origin/small-model, sections 02:24, 07:05, 08:07, 09:30 name all six ids, both decay labels and output dirs; runbook-2026-10-17-chain.sh is what runs runbook-2026-10-16b.sh cont and 2026-10-16d.sh longdecay, logs runbook-2026-10-17-cont16k.log and -longdecay32k.log) · 6 pushed: ok (small-model and main 0 ahead; check_stray_outputs: 164494 ignored, 0 different, 0 redundant; small-model has uncommitted heldout.jsonl and heldout-report.* edits, not ahead commits) · 7 docs: n/a (not timing) · 8 no waiting agent: ok (launched_by null, stdin_tty true, stdout_tty false; parents are the r01 queue runner and runbook bash processes; no agent process; the process tree has exited, so checked from the records) · 9 outside work: ok (no timing or cpu-heavy ticket in history 00:23–07:25 UTC; nvidia-smi lists no compute process, WDDM, so not verifiable; 000420 is out of scope)
- notes: Times Brussels (+02:00). For the main session: (a) 000416's 27 min is hard-coded at runbook-2026-10-16b.sh line 299 (16k decay), the same budget 000407 overran at 1.43x; proposed rule: a per-chunk budget for 16k decays (about 50 min), not changed here. (b) The chain-b SM24 step was refused by the queue at 09:26 (relative script path), so no ticket exists; re-planned as runbook-2026-10-17c-sm24.sh with absolute paths. (c) The 000417 and 000419 scores cited in HANDOFF 08:07 and 09:30 live only in the uncommitted heldout.jsonl and heldout-report.*; committing them is a decision for the main session.

## 2026-12-12 11:43 — 002592-sm221, 002593-sm221, 002594-sm221
- verdict: clean (0 violations; 002593 exit 1 is the planned 400-user snapshot stop)
- 1 lane: ok (smoke/control/scorer reproduction, no timing claim) · 2 quiet: n/a (not timing) · 3 expected: ok (002592 8 min → 10 s; 002593 15 → 8.6 min; 002594 20 → 36 s) · 4 exit: ok (002593 snapshot stop; G1 reproduction passed) · 5 handoff: ok (committed HANDOFF 014d2727 names launcher log, per-step outputs and paths; ticket IDs recorded in log) · 6 pushed: ok (sm221 and main 0 ahead; check_stray_outputs: 228188 ignored, 0 tracked on another branch, 0 redundant) · 7 docs: n/a (not timing) · 8 no waiting agent: ok (all detached launcher parents; no agent in process chain) · 9 outside work: ok (queue records show no overlap; 002595 started after these tickets, excluded)
- notes: Times Brussels (+01:00). The 002593 snapshot and successful G1 comparison are recorded in the handoff/evidence; no fixes suggested.

## 2026-12-12 13:48 — 002595-sm221
- verdict: clean (0 violations)
- 1 lane: ok (training/cool-down accuracy job; reviews/s logged in passing, no timing claim) · 2 quiet: n/a (not timing) · 3 expected: ok (165 min → 154 min) · 4 exit: ok (exit 0) · 5 handoff: ok (committed SM221 HANDOFF names launcher, outputs and runbook; 002595 recorded in gpu/train-sm221-rk0-p1.out) · 6 pushed: ok (sm221 and main 0 ahead; check_stray_outputs: 228278 ignored, 0 tracked on another local branch, 0 redundant) · 7 docs: n/a (not timing) · 8 no waiting agent: ok (launched_by detached launcher; stdout_tty false; parents are queue runner and launcher bash processes; no agent) · 9 outside work: ok (queue history shows no overlap; ticket GPU-only)
- notes: Times Brussels (+01:00). The worktree has untracked `work/` and main has pre-existing unrelated edits; neither is an ahead commit. The launcher moved to pass 2 after this ticket, which is outside this audit.

## 2026-12-12 16:19 — 002596-sm221
- verdict: clean (0 violations)
- 1 lane: ok (training accuracy job; 64,978 reviews/s is logged in passing, no timing claim) · 2 quiet: n/a (not timing) · 3 expected: ok (165 min → 149 min 34 s in the queue, 149.3 min of training) · 4 exit: ok (exit 0) · 5 handoff: ok (committed SM221 HANDOFF names launcher/log, per-step output paths and runbook; ticket ID recorded in train-sm221-rk0-p2.out) · 6 pushed: ok (sm221 and main 0 ahead; check_stray_outputs: 228279 ignored, 0 tracked on another local branch, 0 redundant) · 7 docs: n/a (not timing) · 8 no waiting agent: ok (launched_by detached launcher; stdout_tty false; parents are queue runner and detached launcher bash; no agent) · 9 outside work: ok (queue GPU ticket; no overlap indicated by queue record)
- notes: Times Brussels (+01:00). The worktree has untracked `work/` and main has pre-existing unrelated edits; neither is an ahead commit. Report-only stray scan found no different or redundant files.

## 2026-12-12 17:04 — 002597-sm221
- verdict: clean (0 violations)
- 1 lane: ok (training accuracy job; reviews/s logged in passing, no timing claim) · 2 quiet: n/a (not timing) · 3 expected: ok (60 min → 46 min 1 s) · 4 exit: ok (exit 0) · 5 handoff: ok (committed SM221 HANDOFF names launcher/log, per-step output paths and runbook; ticket ID recorded in train-sm221-rk0x.out) · 6 pushed: ok (sm221 and main 0 ahead; check_stray_outputs: 228280 ignored, 0 tracked on another local branch, 0 redundant) · 7 docs: n/a (not timing) · 8 no waiting agent: ok (launched_by detached launcher; stdout_tty false; parents are queue runner and detached launcher bash; no agent) · 9 outside work: ok (queue GPU ticket; no overlap indicated by queue record)
- notes: Times Brussels (+01:00). The worktree has untracked `work/` and main has pre-existing unrelated edits; neither is an ahead commit. Report-only stray scan found no different or redundant files.

## 2026-12-12 17:14 — 002598-sm221
- verdict: clean (0 violations)
- 1 lane: ok (accuracy scoring on the 732 set, 723/723 eligible users; no timing claim) · 2 quiet: n/a (not a timing job) · 3 expected: ok (15 min → 10 min 21 s) · 4 exit: ok (exit 0) · 5 handoff: ok (committed SM221 HANDOFF names log, per-step outputs and paths; ticket recorded in launcher workflow) · 6 pushed: ok (sm221 and main 0 ahead; report-only stray scan: 228282 ignored, 0 tracked on another local branch, 0 redundant) · 7 docs: n/a (not timing) · 8 no waiting agent: ok (detached launcher; stdout_tty false; parents are queue runner and launcher bash processes; no agent) · 9 outside work: ok (GPU-only; adjacent queue ticket ended at start; no overlap indicated)
- notes: Times Brussels (+01:00). The worktree has untracked `work/` and main has pre-existing unrelated edits; neither is an ahead commit.

## 2026-12-12 17:29 — 002599-sm221
- verdict: clean (0 violations)
- 1 lane: ok (accuracy scoring on decisive set; no timing claim) · 2 quiet: n/a (not a timing job) · 3 expected: ok (22 min → 14 min 31 s) · 4 exit: ok (exit 0) · 5 handoff: ok (committed SM221 HANDOFF names launcher log, per-step output paths and runbook; ticket ID is recorded in gpu/score.out) · 6 pushed: ok (sm221 and main 0 ahead; check_stray_outputs: 228283 ignored, 0 tracked on another local branch, 0 redundant) · 7 docs: n/a (not timing) · 8 no waiting agent: ok (queue record names detached launcher; stdout_tty false; no agent in parents) · 9 outside work: ok (GPU-only; queue record shows no overlap)
- notes: Times Brussels (+01:00). `gpu/score.out` records exit 0. The launcher log confirms 761/761 eligible users scored.

## 2026-12-12 17:43 — 002600-sm221
- verdict: clean (0 observed violations)
- 1 lane: ok (T24 accuracy scoring and prediction dumps, 723/723 eligible users; no timing claim) · 2 quiet: n/a (not timing) · 3 expected: ok (20 min → 13 min 49 s) · 4 exit: ok (exit 0) · 5 handoff: ok (score.out records ticket ID; committed SM221 handoff documents launcher and outputs) · 6 pushed: ok (sm221 and main 0 ahead, report-only stray scan 228284 ignored, 0 tracked on another local branch, 0 redundant) · 7 docs: n/a (not timing) · 8 no waiting agent: ok (detached launcher; stdout_tty false; parent chain has no agent) · 9 outside work: ok (GPU-only; queue record shows no overlap)
- notes: Times Brussels (+01:00). Ticket ID and finish/exit are also recorded in `../wt/sm221/artifacts/small-model/sm221/gpu/score.out`.

## 2026-12-12 17:53 — 002601-sm221
- verdict: clean (0 observed violations)
- 1 lane: ok (accuracy scoring on the 732 set; no timing claim) · 2 quiet: n/a (not a timing job) · 3 expected: ok (15 min → 10 min 04 s) · 4 exit: ok (exit 0) · 5 handoff: ok (committed SM221 HANDOFF names launcher, log, per-step outputs and paths; ticket ID and exit recorded in gpu/score.out) · 6 pushed: ok (sm221 and main 0 ahead; report-only stray scan: 228283 ignored, 0 tracked on another local branch, 0 redundant) · 7 docs: n/a (not timing) · 8 no waiting agent: ok (detached launcher; stdout_tty false; parent chain has no agent) · 9 outside work: ok (GPU-only; adjacent ticket ended just before start, no overlap)
- notes: Times Brussels (+01:00). Main checkout has pre-existing unrelated edits; sm221 has untracked work/; neither has ahead commits.

## 2026-12-13 10:06 — 002602-sm222
- verdict: clean (0 violations)
- 1 lane: ok (trainer smoke accuracy/proof check; throughput incidental) · 2 quiet: n/a (not a timing job) · 3 expected: ok (8 min → 13 s) · 4 exit: ok (exit 0) · 5 handoff: ok (committed SM222 HANDOFF names outputs; smoke.out records ticket) · 6 pushed: ok (main and codex/sm222 0 ahead; report-only stray scan: 228300 ignored, 0 tracked on another local branch, 0 redundant) · 7 docs: n/a (not timing) · 8 no waiting agent: ok (detached launcher parent; stdout_tty false; no agent in parent chain) · 9 outside work: ok (GPU-only; queue record shows no overlap)
- notes: Times Brussels. Smoke recorded kappa 0.2 in both option and result, exit 0. Existing unrelated main edits and sm222 untracked work/ remain untouched.

## 2026-12-13 10:06 — 002603-sm222, 002604-sm222
- verdict: clean (0 violations)
- 1 lane: ok (training control and reproduction smoke; throughput incidental) · 2 quiet: n/a (not timing jobs) · 3 expected: ok (002603: 15 min → 8.6 min; 002604: 20 min → 39 s) · 4 exit: ok (002603 exit 1 was the planned 400-user snapshot stop; G1 reproduction passed; 002604 exit 0) · 5 handoff: ok (committed SM222 HANDOFF names outputs; run log records tickets) · 6 pushed: ok (main and codex/sm222 0 ahead; report-only stray scan: 228301 ignored, 0 tracked on another local branch, 0 redundant) · 7 docs: n/a (not timing) · 8 no waiting agent: ok (detached launcher; stdout_tty false; no agent in parent chain) · 9 outside work: ok (GPU tickets serialized; no overlap)
- notes: Times Brussels. G1 passed at the 400-user snapshot. GPU smoke passed with exact T24 row/dump reproduction; S1 peak 6,223 MiB.

## 2026-12-13 12:47 — Mixed-weight Tiny pass 1 (002605-sm222)
- verdict: clean (0 violations)
- 1 lane: ok (accuracy training, throughput logged incidentally) · 2 quiet: n/a · 3 expected: ok (149 vs 165 min) · 4 exit: ok (0)
- 5 handoff: ok (committed Mixed-weight Tiny runbook (SM222) names launcher, logs and outputs) · 6 pushed: ok (main and track in sync, 0 redundant outputs) · 7 docs: n/a
- 8 no waiting agent: ok (detached launcher, no waiting agent) · 9 outside work: n/a (GPU accuracy job, no concurrent timing run)
- notes: The first pass covered 8,000 users and 581,942,724 reviews at a grade loss weight of 0.2. The second pass resumed from its checkpoint.

## 2026-12-13 15:16 — Mixed-weight Tiny pass 2 (002606-sm222)
- verdict: clean (0 violations)
- 1 lane: ok (accuracy training, throughput logged incidentally) · 2 quiet: n/a · 3 expected: ok (149.9 vs 165 min) · 4 exit: ok (0)
- 5 handoff: ok (committed Mixed-weight Tiny runbook (SM222) names launcher, per-step log and outputs) · 6 pushed: ok (main and track in sync, 0 redundant outputs) · 7 docs: n/a
- 8 no waiting agent: ok (detached launcher, no agent in parent chain) · 9 outside work: ok (no overlapping GPU ticket)
- notes: Pass 2 resumed from the first checkpoint and covered 8,000 users and 581,942,724 reviews in 149.5 training minutes. The recall-only extra pass started after completion.

## 2026-12-13 16:04 — Mixed-weight Tiny extra pass (002607-sm222)
- verdict: clean (0 violations)
- 1 lane: ok (accuracy training) · 2 quiet: n/a · 3 expected: ok (45.9 vs 60 min) · 4 exit: ok (0)
- 5 handoff: ok (committed Mixed-weight Tiny runbook (SM222) names launcher, logs and outputs) · 6 pushed: ok (main and track in sync, 0 redundant outputs) · 7 docs: n/a
- 8 no waiting agent: ok (detached launcher, no agent in parent chain) · 9 outside work: ok (no overlapping GPU ticket)
- notes: The recall-only extra pass covered 222,996,818 reviews in 5,500 visits and 2,750 updates. Standard reference scoring started next.

## 2026-12-13 16:14 — Mixed-weight Tiny standard scoring (002608-sm222)
- verdict: clean (0 violations)
- 1 lane: ok (accuracy scoring) · 2 quiet: n/a · 3 expected: ok (10.2 vs 15 min) · 4 exit: ok (0)
- 5 handoff: ok (committed Mixed-weight Tiny runbook (SM222) names scoring log and output paths) · 6 pushed: ok (main and track in sync, 0 redundant outputs) · 7 docs: n/a
- 8 no waiting agent: ok (detached launcher, stdout_tty false, no agent parent) · 9 outside work: ok (queue history shows no overlapping ticket)
- notes: Scored 723/723 eligible users on rk2x/w8+s8hx8. No violations found.

## 2026-12-13 16:27 — Mixed-weight Tiny decisive scoring (002609-sm222)
- verdict: clean (0 violations)
- 1 lane: ok (accuracy scoring) · 2 quiet: n/a · 3 expected: ok (15 min 34 s vs 22 min) · 4 exit: ok (0)
- 5 handoff: ok (committed Mixed-weight Tiny runbook (SM222) names scoring log and outputs) · 6 pushed: ok (main and track in sync, 0 redundant outputs) · 7 docs: n/a
- 8 no waiting agent: ok (detached launcher, stdout_tty false, no agent parent) · 9 outside work: ok (queue history shows no overlapping ticket)
- notes: Decisive-set scoring of rk2x/w8+s8hx8 covered 761/761 expected users and exited 0 at 16:27:54 Brussels time.

## 2026-12-13 16:44 — Mixed-weight Tiny T24 scoring (002610-sm222)
- verdict: clean (0 violations)
- 1 lane: ok (accuracy scoring) · 2 quiet: n/a · 3 expected: ok (14 min 30 s vs 20 min) · 4 exit: ok (0)
- 5 handoff: ok (committed Mixed-weight Tiny runbook names the scoring log and outputs) · 6 pushed: ok (main and track in sync, 0 redundant outputs) · 7 docs: n/a
- 8 no waiting agent: ok (detached launcher, stdout_tty false, no agent parent) · 9 outside work: ok (queue history shows no overlapping ticket)
- notes: Scored 723/723 users on rk2x/w8+lr2.16.4q8x8 and exited 0 at 16:42:25 Brussels time. The before-extra-pass diagnostic started next.

## 2026-12-13 16:54 — Mixed-weight Tiny before-extra diagnostic (002611-sm222)
- verdict: clean (0 violations)
- 1 lane: ok (accuracy scoring) · 2 quiet: n/a · 3 expected: ok (15 min → 10 min 30 s) · 4 exit: ok (0)
- 5 handoff: ok (committed Mixed-weight Tiny runbook (SM222) names scoring sequence and outputs) · 6 pushed: ok (main and track in sync, 0 redundant outputs) · 7 docs: n/a
- 8 no waiting agent: ok (detached launcher, stdout_tty false, no agent in parent chain) · 9 outside work: ok (queue history shows no overlapping GPU ticket)
- notes: Scored 723/723 users on rk2/w8+s8hx8 and exited 0 at 16:52:56 Brussels time. The CPU report completed afterward.

## 2026-12-13 17:07 — Mixed-weight Tiny confirmation trainer smoke (002612-sm223)
- verdict: clean (0 violations)
- 1 lane: ok (trainer smoke, throughput incidental) · 2 quiet: n/a · 3 expected: ok (8 min → 12.9 s) · 4 exit: ok (0)
- 5 handoff: ok (committed SM223 HANDOFF names runbook, smoke log and output paths; smoke log records ticket) · 6 pushed: ok (main and sm223 0 ahead; report-only stray scan: 228944 ignored, 0 tracked on another local branch, 0 redundant) · 7 docs: n/a
- 8 no waiting agent: ok (detached launcher, stdout_tty false, no agent parent) · 9 outside work: ok (next GPU ticket started after completion; no overlap)
- notes: Two-user smoke covered 1,024 reviews and exited 0 in 12.9 seconds. `instant_recall_kappa` matched at 0.2 in option and result.

## 2026-12-13 17:15 — Mixed-weight Tiny confirmation control and GPU smoke (002613-sm223, 002614-sm223)
- verdict: clean (0 violations; 002613 exit 1 was the planned 400-user snapshot stop)
- 1 lane: ok (training control and parity smoke; throughput incidental) · 2 quiet: n/a · 3 expected: ok (002613 15 min → 8 min 37.5 s; 002614 20 min → 37.1 s) · 4 exit: ok (002613 reached the registered 400-user snapshot stop and G1 passed; 002614 exit 0)
- 5 handoff: ok (committed SM223 HANDOFF names runbook, logs and output paths; control ticket and smoke are recorded) · 6 pushed: ok (main and sm223 0 ahead; report-only stray scan: 228946 ignored, 0 tracked on another local branch, 0 redundant) · 7 docs: n/a
- 8 no waiting agent: ok (detached launcher, stdout_tty false, no agent parent) · 9 outside work: ok (queue records show sequential tickets, no overlap)
- notes: Control G1 passed at the 400-user snapshot (1,189 updates, 31,962,943 reviews); `check-ctl-sm223.json` reports no problems. GPU smoke passed both T24 row/dump reproductions exactly; S1 peak was 6,223 MiB.

## 2026-12-13 19:43 — Mixed-weight Tiny confirmation first pass (002615-sm223)
- verdict: clean (0 violations)
- 1 lane: ok (training accuracy; throughput incidental) · 2 quiet: n/a · 3 expected: ok (148 min 9.7 s vs 165 min) · 4 exit: ok (0)
- 5 handoff: ok (committed SM223 HANDOFF names runbook, launcher logs and outputs; per-step log records ticket) · 6 pushed: ok (main and sm223 0 ahead; report-only stray scan: 228956 ignored, 0 tracked on another local branch, 0 redundant) · 7 docs: n/a
- 8 no waiting agent: ok (detached launcher, stdout_tty false, no agent in parent chain) · 9 outside work: ok (queue record shows no overlapping GPU ticket)
- notes: First pass completed 8,000/8,000 users and 581,942,724 reviews in 148.0 training minutes; 65,528 reviews/s is incidental. All 22,078 updates matched the seed 2026 schedule. The launcher proceeded to pass 2.

## 2026-12-13 22:14 — Mixed-weight Tiny confirmation second pass (002616-sm223)
- verdict: clean (0 violations)
- 1 lane: ok (accuracy training; throughput incidental) · 2 quiet: n/a · 3 expected: ok (148 min 29 s vs 165 min) · 4 exit: ok (0)
- 5 handoff: ok (committed SM223 HANDOFF names runbook, launcher logs and outputs; per-step log records ticket) · 6 pushed: ok (main and sm223 0 ahead; report-only stray scan: 288829 ignored, 0 tracked on another local branch, 0 redundant) · 7 docs: n/a
- 8 no waiting agent: ok (detached launcher, stdout_tty false, no agent in parent chain) · 9 outside work: ok (queue history shows no overlapping GPU ticket)
- notes: Pass 2 completed 8,000/8,000 users and 581,942,724 reviews at 65,440 reviews/s. All 22,078 updates matched the seed 2026 schedule. The protocol referenced the first pass master and optimizer. The extra pass started from the second pass master with seed 2026 and kappa 0. No evaluation was configured for this training step.

## 2026-12-13 22:59 — Mixed-weight Tiny confirmation recall-only extra pass (002617-sm223)
- verdict: clean (0 violations)
- 1 lane: ok (accuracy training; throughput incidental) · 2 quiet: n/a · 3 expected: ok (60 min → 45 min 03 s) · 4 exit: ok (0)
- 5 handoff: ok (committed SM223 HANDOFF names runbook, logs and outputs) · 6 pushed: ok (main and sm223 have 0 ahead; stray scan: 288830 ignored, 0 tracked on another local branch, 0 redundant) · 7 docs: n/a
- 8 no waiting agent: ok (detached launcher; stdout_tty false; no agent in parent chain) · 9 outside work: ok (GPU queue history shows no overlapping ticket)
- notes: Recall-only pass completed 5,500/5,500 scheduled user visits and 222,996,818 reviews in 2,699.8 seconds at 82,597 reviews/s. The result confirms seed 2026, the pass 2 checkpoint, 2,750 steps and 186,745,172 Instant labels. Per-step and launcher logs record exit 0 and the next scoring step.

## 2026-12-13 23:10 — Mixed-weight Tiny confirmation standard reference scoring (002618-sm223)
- verdict: clean (0 violations)
- 1 lane: ok (accuracy scoring; no timing claim) · 2 quiet: n/a · 3 expected: ok (10 min 01 s vs 15 min) · 4 exit: ok (0)
- 5 handoff: ok (committed SM223 HANDOFF names runbook, score log and outputs) · 6 pushed: ok (main and sm223 have 0 ahead; report-only stray scan: 288831 ignored, 0 tracked on another local branch, 0 redundant) · 7 docs: n/a
- 8 no waiting agent: ok (detached launcher, stdout_tty false, no agent parent) · 9 outside work: ok (queue history shows no overlapping ticket)
- notes: Standard reference scoring (002618-sm223) exited 0 at 23:07:39 Brussels time. The 723 unique rows exactly matched the eligible cohort. All Instant LogLoss values were finite across 30,479,310 reviews.

## 2026-12-13 23:21 — Mixed-weight Tiny confirmation decisive reference scoring (002619-sm223)
- verdict: clean (0 violations)
- 1 lane: ok (accuracy scoring; no timing claim) · 2 quiet: n/a · 3 expected: ok (14 min 02 s vs 22 min) · 4 exit: ok (0)
- 5 handoff: ok (committed SM223 HANDOFF names scoring log and outputs) · 6 pushed: ok (main and sm223 0 ahead; report-only stray scan: 288832 ignored, 0 tracked on another local branch, 0 redundant) · 7 docs: n/a
- 8 no waiting agent: ok (detached launcher, stdout_tty false, no agent parent) · 9 outside work: ok (queue history shows no overlapping ticket)
- notes: Decisive scoring (002619-sm223) exited 0 at 23:21:42 Brussels time. All 761 required users had finite Instant LogLoss with matching review counts across 37,996,005 reviews. The four GPU memory failures were outside the matched reference cohort. T24 scoring was running when audited.

## 2026-12-13 23:35 — Mixed-weight Tiny confirmation T24 scoring (002620-sm223)
- verdict: clean (0 violations)
- 1 lane: ok (accuracy scoring; throughput incidental) · 2 quiet: n/a · 3 expected: ok (13 min 25 s vs 20 min) · 4 exit: ok (0)
- 5 handoff: ok (committed SM223 HANDOFF names scoring log and output paths; step log records ticket) · 6 pushed: ok (main and sm223 0 ahead; report-only stray scan: ok, no problems) · 7 docs: n/a
- 8 no waiting agent: ok (detached launcher, stdout_tty false, no agent parent) · 9 outside work: ok (queue history shows no overlapping GPU ticket)
- notes: T24 scoring (002620-sm223) exited 0 at 23:35:07 Brussels time. All 723 eligible users had finite Instant LogLoss across 30,479,310 reviews. All 723 prediction files were present and nonempty. The launcher proceeded to the before-extra diagnostic.

## 2026-12-13 23:45 — Mixed-weight Tiny confirmation before-extra diagnostic (002621-sm223)
- verdict: clean (0 violations)
- 1 lane: ok (accuracy scoring; no timing claim) · 2 quiet: n/a · 3 expected: ok (9 min 57 s vs 15 min) · 4 exit: ok (0)
- 5 handoff: ok (committed SM223 HANDOFF names scoring log and outputs; per-step log records ticket) · 6 pushed: ok (main and sm223 0 ahead; report-only stray scan: 288832 ignored, 0 tracked on another local branch, 0 redundant) · 7 docs: n/a
- 8 no waiting agent: ok (detached launcher, stdout_tty false, no agent parent) · 9 outside work: ok (queue history shows no overlapping GPU ticket)
- notes: Before-extra diagnostic scoring (002621-sm223) completed at 23:45:04 Brussels time with exit 0. All 723 eligible users were scored; the launcher then recorded the final report and SM223 DONE.

## 2026-12-14 00:06 — Separate recall and grade gradients parity and smoke (002622-sm224, 002623-sm224)
- verdict: clean (0 violations)
- 1 lane: ok (GPU parity and reproduction smoke; throughput incidental) · 2 quiet: n/a · 3 expected: ok (40.5 s vs 18 min; 35.6 s vs 20 min) · 4 exit: ok (0, 0)
- 5 handoff: ok (committed SM224 HANDOFF names launcher logs and output paths) · 6 pushed: ok (main and sm224 have 0 ahead; report-only stray scan: 288837 ignored, 0 tracked on another local branch, 0 redundant) · 7 docs: n/a
- 8 no waiting agent: ok (detached launcher, stdout_tty false, no agent parent) · 9 outside work: ok (queue history shows tickets ran sequentially without overlap)
- notes: GPU parity check (002622-sm224) matched the original trainer with the switch off and reproduced the split run from its checkpoint across 24,415 filtered reviews. GPU smoke (002623-sm224) reproduced shipped Tiny rows and dumps exactly; no speed claim was made.

## 2026-12-14 02:35 — Separate recall and grade gradients filtered control first pass (002624-sm224)
- verdict: clean (0 violations)
- 1 lane: ok (accuracy training; throughput incidental) · 2 quiet: n/a · 3 expected: ok (148 min 17 s vs 155 min) · 4 exit: ok (0)
- 5 handoff: ok (committed SM224 HANDOFF names runbook/logs/output paths; launcher records ticket) · 6 pushed: ok (main and sm224 0 ahead; report-only stray scan: 288840 ignored, 0 tracked on another local branch, 0 redundant) · 7 docs: n/a
- 8 no waiting agent: ok (detached launcher, stdout_tty false, no agent parent) · 9 outside work: ok (queue history shows tickets 002622–002624 sequential with no overlap)
- notes: Filtered control first pass completed 8000/8000 users and 581,442,724 reviews; logged training time was 148.0 min. Filtered-input verification passed, and the launcher recorded exit 0.

## 2026-12-14 05:04 — Separate recall and grade gradients filtered control second pass (002625-sm224)
- verdict: clean (0 violations)
- 1 lane: ok (accuracy training; throughput incidental) · 2 quiet: n/a · 3 expected: ok (148 min 24 s vs 155 min) · 4 exit: ok (0)
- 5 handoff: ok (committed SM224 HANDOFF names runbook/logs/output paths; launcher records ticket) · 6 pushed: ok (main and sm224 0 ahead; report-only stray scan: 288841 ignored, 0 tracked on another local branch, 0 redundant) · 7 docs: n/a
- 8 no waiting agent: ok (detached launcher, stdout_tty false, no agent parent) · 9 outside work: ok (queue history shows no overlapping GPU ticket)
- notes: Filtered control second pass completed 8000/8000 users and 581,442,724 reviews; logged training time was 148.1 min. Filtered-input verification passed, and the launcher recorded exit 0.

## 2026-12-14 05:47 — Filtered control extra pass (002626-sm224)
- verdict: clean (0 violations)
- 1 lane: ok (accuracy training; throughput incidental) · 2 quiet: n/a · 3 expected: ok (45 min 12 s vs 60 min) · 4 exit: ok (0)
- 5 handoff: ok (committed SM224 HANDOFF names runbook, logs and output paths) · 6 pushed: ok (main and SM224 0 ahead; report-only stray scan: 288842 ignored, 0 tracked on another local branch, 0 redundant) · 7 docs: n/a
- 8 no waiting agent: ok (detached launcher, stdout_tty false, no agent parent) · 9 outside work: ok (queue history shows no overlapping GPU ticket)
- notes: Filtered control extra pass completed 5,500/5,500 scheduled users, 2,750 steps and 222,996,818 reviews in 2,705.3 s; exit 0. Filtered inputs verified; training throughput is incidental.

## 2026-12-14 05:59 — Standard control scoring (002627-sm224)
- verdict: clean (0 violations)
- 1 lane: ok (accuracy scoring; throughput incidental) · 2 quiet: n/a · 3 expected: ok (9 min 58 s vs 15 min) · 4 exit: ok (0)
- 5 handoff: ok (committed SM224 HANDOFF names scoring log and outputs; per-step log records ticket) · 6 pushed: ok (main and sm224 0 ahead; report-only stray scan: 288843 ignored, 0 tracked on another local branch, 0 redundant) · 7 docs: n/a
- 8 no waiting agent: ok (detached launcher, stdout_tty false, no agent parent) · 9 outside work: ok (queue history shows tickets 002627–002628 sequential with no overlap)
- notes: Standard control scoring (002627-sm224) completed at 05:57:52 Brussels time with exit 0; all 723 eligible users were scored. The control used filtered training data and the original evaluation inputs. All 723 scores were finite and matched the reference users and label counts.

## 2026-12-14 06:11 — Decisive control scoring (002628-sm224)
- verdict: clean (0 violations)
- 1 lane: ok (accuracy scoring; throughput incidental) · 2 quiet: n/a · 3 expected: ok (13 min 58 s vs 22 min) · 4 exit: ok (0)
- 5 handoff: ok (committed SM224 HANDOFF names runbook, scoring log and outputs; per-step log records ticket) · 6 pushed: ok (main and sm224 0 ahead; report-only stray scan: 288844 ignored, 0 tracked on another local branch, 0 redundant) · 7 docs: n/a
- 8 no waiting agent: ok (detached launcher, stdout_tty false, no agent parent) · 9 outside work: ok (queue history shows no overlapping GPU ticket)
- notes: Decisive control scoring completed at 06:11:51 Brussels time. Training used filtered inputs and evaluation used the original inputs. All 761 eligible users in the 765-user pool had finite scores and matched reference counts. The launcher log and queue record both specify 22 minutes.

## 2026-12-14 06:27 — Filtered control quantized scoring (002629-sm224)
- verdict: clean (0 violations)
- 1 lane: ok (accuracy scoring; throughput incidental) · 2 quiet: n/a · 3 expected: ok (13 min 23 s vs 20 min) · 4 exit: ok (0)
- 5 handoff: ok (committed SM224 HANDOFF names runbook, scoring log and outputs; per-step log records ticket) · 6 pushed: ok (main and sm224 0 ahead; report-only stray scan: 288845 ignored, 0 tracked on another local branch, 0 redundant) · 7 docs: n/a
- 8 no waiting agent: ok (detached launcher, stdout_tty false, no agent parent) · 9 outside work: ok (queue history shows tickets 002629–002630 sequential with no overlap)
- notes: Scoring with dump completed at 06:25:15 Brussels time (queue elapsed 803.2 s); all 723 eligible users were scored. Training used filtered inputs and evaluation used the original inputs.

## 2026-12-14 06:35 — Control scoring before the extra pass (002630-sm224)
- verdict: clean (0 violations)
- 1 lane: ok (accuracy scoring; throughput incidental) · 2 quiet: n/a · 3 expected: ok (9 min 56.6 s vs 15 min) · 4 exit: ok (0)
- 5 handoff: ok (committed SM224 HANDOFF names scoring log and outputs) · 6 pushed: ok (main and SM224 0 ahead; report-only stray scan: 288846 ignored, 0 tracked on another local branch, 0 redundant) · 7 docs: n/a
- 8 no waiting agent: ok (detached launcher, stdout_tty false, no agent parent) · 9 outside work: ok (queue history shows tickets 002629–002630 sequential with no overlap)
- notes: Completed at 06:35:12 Brussels time; all 723 eligible users were scored. Training used filtered inputs and evaluation used the original inputs.

## 2026-12-14 09:03 — Separate recall and grade gradients first pass (002631-sm224)
- verdict: clean (0 violations)
- 1 lane: ok (training; throughput incidental) · 2 quiet: n/a · 3 expected: ok (148 min 10 s vs 155 min) · 4 exit: ok (0)
- 5 handoff: ok (committed handoff names the launcher and output paths, and the training log records the ticket) · 6 pushed: ok (SM224 and main 0 ahead; report-only stray scan: 288847 ignored, 0 tracked on another local branch, 0 redundant) · 7 docs: n/a
- 8 no waiting agent: ok (detached launcher, stdout_tty false, no agent parent) · 9 outside work: ok (queue history shows no overlapping GPU ticket)
- notes: All 8,000 users and 581,442,724 filtered reviews were processed. All 22,063 updates matched the control on user order, offsets, review and label counts, seeds and learning rates. No accuracy verdict yet.

## 2026-12-14 11:32 — Separate recall and grade gradients second pass (002632-sm224)
- verdict: clean (0 violations)
- 1 lane: ok (training; throughput incidental) · 2 quiet: n/a · 3 expected: ok (148 min 33 s vs 155 min) · 4 exit: ok (0)
- 5 handoff: ok (committed SM224 HANDOFF names launcher and train-*.out paths) · 6 pushed: ok (SM224 and main 0 ahead; report-only stray scan: 288848 ignored, 0 tracked on another local branch, 0 redundant) · 7 docs: n/a
- 8 no waiting agent: ok (detached launcher, stdout_tty false, no agent parent) · 9 outside work: ok (queue history shows no overlapping GPU ticket)
- notes: All 8,000 users and 581,442,724 filtered reviews completed; filtered inputs verified. All 22,063 updates matched the control on user order, offsets, review and label counts, seeds and learning rates. No accuracy verdict yet.

## 2026-12-14 12:17 — Separate recall and grade gradients extra pass (002633-sm224)
- verdict: clean (0 violations)
- 1 lane: ok (training; throughput incidental) · 2 quiet: n/a · 3 expected: ok (45 min 08 s vs 60 min) · 4 exit: ok (0)
- 5 handoff: ok (committed SM224 HANDOFF names launcher and train-*.out paths) · 6 pushed: ok (SM224 and main 0 ahead; report-only stray scan: 288849 ignored, 0 tracked on another local branch, 0 redundant) · 7 docs: n/a
- 8 no waiting agent: ok (detached launcher, stdout_tty false, no agent parent) · 9 outside work: ok (queue history shows preceding ticket completed before this one started)
- notes: Across both phases, all 5,500 scheduled user visits, 2,750 steps and 222,996,818 reviews matched the control. Both checkpoint hashes were verified. No accuracy verdict yet.

## 2026-12-14 12:27 — Standard split-gradient scoring (002634-sm224)
- verdict: clean (0 violations)
- 1 lane: ok (accuracy scoring; throughput incidental) · 2 quiet: n/a · 3 expected: ok (9 min 59 s vs 15 min) · 4 exit: ok (0)
- 5 handoff: ok (committed handoff names the launcher and scoring log, which records the ticket) · 6 pushed: ok (SM224 and main 0 ahead; report-only stray scan: 288850 ignored, 0 tracked on another local branch, 0 redundant) · 7 docs: n/a
- 8 no waiting agent: ok (detached launcher, stdout_tty false, no agent parent) · 9 outside work: ok (queue history shows no overlapping GPU ticket)
- notes: All 723 eligible users in the standard 732-user pool had finite scores. Review and label counts matched both the filtered control and the reference. The subsequent 765-user pool in the shared log belongs to decisive scoring (002635).

## 2026-12-14 12:41 — Separate recall and grade gradients decisive scoring (002635-sm224)
- verdict: clean (0 violations)
- 1 lane: ok (accuracy scoring; throughput incidental) · 2 quiet: n/a · 3 expected: ok (14 min 2 s vs 22 min) · 4 exit: ok (0)
- 5 handoff: ok (committed SM224 HANDOFF names scoring log and outputs) · 6 pushed: ok (SM224 and main 0 ahead; report-only stray scan: 288851 ignored, 0 tracked on another local branch, 0 redundant) · 7 docs: n/a
- 8 no waiting agent: ok (detached launcher, stdout_tty false, no agent parent) · 9 outside work: ok (queue history and launcher log show 002634 ended before 002635; 002636 starts after 002635 finished)
- notes: All 761 eligible users from the 765-user pool had finite scores. Review and label counts matched both the control and the reference. Only training used filtered inputs.

## 2026-12-14 12:55 — T24 split-gradient extra-pass scoring (002636-sm224)
- verdict: clean (0 violations)
- 1 lane: ok (accuracy scoring; throughput incidental) · 2 quiet: n/a · 3 expected: ok (13 min 26 s vs 20 min) · 4 exit: ok (0)
- 5 handoff: ok (committed SM224 handoff names the launcher, scoring log and outputs) · 6 pushed: ok (SM224 and main 0 ahead; report-only stray scan: 288852 ignored, 0 tracked on another local branch, 0 redundant) · 7 docs: n/a
- 8 no waiting agent: ok (detached launcher, stdout_tty false, no agent parent) · 9 outside work: ok (previous ticket ended before 002636; 002637 started after its completion)
- notes: All 723 eligible users had finite T24 scores and nonempty prediction files. Review and label counts matched both the control and the reference. Only training used filtered inputs.

## 2026-12-14 13:06 — Pre-extra-pass split-gradient scoring on the 732-user pool (002637-sm224)
- verdict: clean (0 violations)
- 1 lane: ok (accuracy scoring, throughput incidental) · 2 quiet: n/a · 3 expected: ok (591.6 s vs 15 min) · 4 exit: ok (0)
- 5 handoff: ok (committed SM224 handoff names the launcher, logs and outputs) · 6 pushed: ok (SM224 and main 0 ahead, report-only stray scan found 288851 ignored, 0 tracked on another local branch, 0 redundant) · 7 docs: n/a
- 8 no waiting agent: ok (detached launcher, stdout_tty false, no agent parent) · 9 outside work: ok (002636 finished before 002637 started, final queued GPU step)
- notes: All 723 eligible users had finite recall and grade scores. User IDs, review counts and label counts matched the pre-extra-pass control.

## 2026-12-14 13:19 — Strict six-bit factor parity for Tiny (002638-sm225)
- verdict: clean (0 flow violations, parity gate failed)
- 1 lane: ok (accuracy check, throughput incidental) · 2 quiet: n/a · 3 expected: ok (12.8 s vs 20 min) · 4 exit: ok (1, strict check stopped the launcher)
- 5 handoff: ok (committed Six-bit Tiny states handoff (SM225) names launcher, logs and outputs) · 6 pushed: ok (track and main 0 ahead, report-only stray scan found 288852 ignored, 0 tracked on another local branch, 0 redundant) · 7 docs: n/a
- 8 no waiting agent: ok (detached launcher, stdout_tty false, no agent parent) · 9 outside work: ok (previous ticket finished before launch, no successor queued)
- notes: All three smoke rows were written. Instant log loss differed by 0.000027 (CPU 0.101344, GPU 0.101371), exceeding the 0.000010 tolerance. Full scoring never started. The launcher incorrectly labeled the stop as Separate recall and grade gradients (SM224).

## 2026-12-16 01:25 — Filtered Tiny registration claim (002639-sm226)
- verdict: 1 violation at inspection (the pending main commit is included in this coordinated publication)
- 1 lane: n/a · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a (ledger and Git edit claim only, no command)
- 6 pushed: VIOLATION (Filtered Tiny registration (5a597d23) matches origin/codex/sm226, main ahead by the training exclusion update (f82e4ad6) awaiting owner sync. Report-only scan found 348887 ignored, 0 tracked on another local branch, 0 redundant.)
- 7 docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a (detached claim, no compute job)

## 2026-12-16 01:27 — Filtered Tiny stock parity (002640-sm226) and scoring smoke (002641-sm226)
- verdict: 1 violation at inspection (the pending main commit is included in this coordinated publication)
- 1 lane: ok (GPU correctness proofs) · 2 quiet: n/a · 3 expected: ok (41.2 s of 18 min and 36.4 s of 20 min) · 4 exit: ok (both 0)
- 5 handoff: ok (Filtered Tiny registration (5a597d23) names the launcher, logs and outputs) · 6 pushed: VIOLATION (track matches origin, main ahead by the training exclusion update (f82e4ad6) awaiting owner sync. Report-only scan found 348891 ignored, 0 tracked on another local branch, 0 redundant.)
- 7 docs: n/a · 8 no waiting agent: ok (detached Bash launcher, stdout_tty false, no agent parent) · 9 outside work: ok (sequential GPU proofs, no CPU-heavy scoring or timing overlap)

## 2026-12-16 03:56 — Filtered Tiny stock first pass (002642-sm226)
- verdict: clean
- 1 lane: ok (accuracy training, incidental throughput only) · 2 quiet: n/a · 3 expected: ok (147.4 of 155 min) · 4 exit: ok (0)
- 5 handoff: ok (Filtered Tiny registration (5a597d23) names the launcher, logs and outputs) · 6 pushed: ok (main and track match origin, report-only scan found 0 of 348897 ignored files tracked elsewhere)
- 7 docs: n/a · 8 no waiting agent: ok (detached Bash launcher, stdout_tty false, no agent parent) · 9 outside work: ok (queued GPU training, no CPU-heavy scoring or timing overlap)
- notes: The launcher recorded 579,585,986 reviews and carried the first-pass master and update offset 927204 into second-pass preparation.

## 2026-12-16 06:51 — Filtered Tiny stock second pass (002643-sm226)
- verdict: clean
- 1 lane: ok (accuracy training, incidental throughput only) · 2 quiet: n/a · 3 expected: ok (147.9 of 155 min) · 4 exit: ok (0)
- 5 handoff: ok (Filtered Tiny registration (5a597d23) names the launcher, logs and outputs) · 6 pushed: ok (main and track match origin, report-only scan found 0 of 348897 ignored files tracked elsewhere)
- 7 docs: n/a · 8 no waiting agent: ok (detached Bash launcher, stdout_tty false, no agent parent) · 9 outside work: ok (queued GPU training, no CPU-heavy scoring or timing overlap)
- notes: The launcher verified 579,585,986 filtered reviews and recorded a final update offset of 949210.

## 2026-12-16 07:09 — Filtered Tiny stock extra pass (002644-sm226)
- verdict: clean
- 1 lane: ok (accuracy training, incidental throughput only) · 2 quiet: n/a · 3 expected: ok (45.1 of 60 min) · 4 exit: ok (0)
- 5 handoff: ok (Filtered Tiny registration (5a597d23) names the launcher, logs and outputs) · 6 pushed: ok (main and track match origin, report-only scan found 0 of 348898 ignored files tracked elsewhere)
- 7 docs: n/a · 8 no waiting agent: ok (detached Bash launcher, stdout_tty false, no agent parent) · 9 outside work: ok (queued GPU training, no CPU-heavy scoring or timing overlap)
- notes: The launcher recorded 222,996,818 reviews across 5,500 visits and 2,750 steps.

## 2026-12-16 07:19 — Filtered Tiny standard stock scoring (002645-sm226)
- verdict: clean
- 1 lane: ok (accuracy scoring) · 2 quiet: n/a · 3 expected: ok (10.0 of 15 min) · 4 exit: ok (0)
- 5 handoff: ok (Filtered Tiny registration (5a597d23) names the launcher, logs and outputs) · 6 pushed: ok (main, track and scorer match origin, 0 of 348899 ignored files tracked elsewhere)
- 7 docs: n/a · 8 no waiting agent: ok (detached Bash launcher, stdout_tty false, no agent parent) · 9 outside work: ok (queued single-lane CUDA scoring, no timing overlap)
- notes: The launcher confirmed all 723 expected stock scores on the standard 732 set.

## 2026-12-16 07:33 — Filtered Tiny decisive stock scoring (002646-sm226)
- verdict: clean
- 1 lane: ok (accuracy scoring) · 2 quiet: n/a · 3 expected: ok (13.9 of 22 min) · 4 exit: ok (0)
- 5 handoff: ok (Filtered Tiny registration (5a597d23) names launcher, logs and outputs) · 6 pushed: ok (main, track and scorer match origin, no stray outputs)
- 7 docs: n/a · 8 no waiting agent: ok (detached Bash launcher, stdout_tty false, no agent parent) · 9 outside work: ok (queued GPU scoring, no timing overlap)
- notes: The launcher confirmed all 761 expected stock scores on the decisive set.

## 2026-12-16 07:47 — Filtered Tiny stock T24 scoring (002647-sm226)
- verdict: clean
- 1 lane: ok (accuracy scoring) · 2 quiet: n/a · 3 expected: ok (13.4 of 20 min) · 4 exit: ok (0)
- 5 handoff: ok (Filtered Tiny registration (5a597d23) names launcher, logs and outputs) · 6 pushed: ok (main, track and scorer match origin, no stray outputs)
- 7 docs: n/a · 8 no waiting agent: ok (detached Bash launcher, stdout_tty false, no agent parent) · 9 outside work: ok (queued GPU scoring, no timing overlap)
- notes: The launcher confirmed all 723 expected stock T24 scores in the 732 pool.

## 2026-12-16 07:57 — Filtered Tiny pre-extra stock scoring (002648-sm226)
- verdict: clean
- 1 lane: ok (accuracy scoring) · 2 quiet: n/a · 3 expected: ok (9.9 of 15 min) · 4 exit: ok (0)
- 5 handoff: ok (Filtered Tiny registration (5a597d23) names launcher, logs and outputs) · 6 pushed: ok (main, track and scorer match origin, no stray outputs)
- 7 docs: n/a · 8 no waiting agent: ok (detached Bash launcher, stdout_tty false, no agent parent) · 9 outside work: ok (queued GPU scoring, no timing overlap)
- notes: The launcher confirmed all 723 expected pre-extra stock scores in the 732 pool.

## 2026-12-16 10:25 — Filtered Tiny mixed-weight first pass (002649-sm226)
- verdict: clean
- 1 lane: ok (accuracy training) · 2 quiet: n/a · 3 expected: ok (148.5 of 155 min) · 4 exit: ok (0)
- 5 handoff: ok (Filtered Tiny registration (5a597d23) names launcher, logs and outputs) · 6 pushed: ok (main and track current, trainer HEAD on origin, no stray outputs)
- 7 docs: n/a · 8 no waiting agent: ok (detached Bash launcher, stdout_tty false, no agent parent) · 9 outside work: ok (queued GPU training)
- notes: The launcher confirmed 579,585,986 reviews and carried update offset 927204 into the verified second pass.

## 2026-12-16 12:54 — Filtered Tiny mixed-weight second pass (002650-sm226)
- verdict: clean
- 1 lane: ok (accuracy training) · 2 quiet: n/a · 3 expected: ok (148.7 of 155 min) · 4 exit: ok (0)
- 5 handoff: ok (Filtered Tiny registration (5a597d23) names launcher, logs and outputs) · 6 pushed: ok (main and track current, trainer HEAD on origin, no stray outputs)
- 7 docs: n/a · 8 no waiting agent: ok (detached Bash launcher, stdout_tty false, no agent parent) · 9 outside work: ok (queued GPU training)
- notes: The launcher verified the filtered second pass and confirmed 579,585,986 reviews with final update offset 949210.

## 2026-12-16 13:40 — Filtered Tiny mixed-weight extra pass (002651-sm226)
- verdict: clean
- 1 lane: ok (accuracy training) · 2 quiet: n/a · 3 expected: ok (45.5 of 60 min) · 4 exit: ok (0)
- 5 handoff: ok (Filtered Tiny registration (5a597d23) names launcher, logs and outputs) · 6 pushed: ok (main, track and trainer current, no stray outputs)
- 7 docs: n/a · 8 no waiting agent: ok (detached Bash launcher, stdout_tty false, no agent parent) · 9 outside work: ok (queued GPU training)
- notes: The extra pass processed 222,996,818 reviews in 2,750 steps. The 5,500 visits include repeated histories.

## 2026-12-16 13:50 — Filtered Tiny mixed-weight standard scoring (002652-sm226)
- verdict: clean
- 1 lane: ok (accuracy scoring) · 2 quiet: n/a · 3 expected: ok (9.9 of 15 min) · 4 exit: ok (0)
- 5 handoff: ok (Filtered Tiny registration (5a597d23) names launcher, logs and outputs) · 6 pushed: ok (main, track and scoring checkout current, no stray outputs)
- 7 docs: n/a · 8 no waiting agent: ok (detached Bash launcher, stdout_tty false, no agent parent) · 9 outside work: ok (queued GPU scoring)
- notes: The standard scoring pass covered all 723 expected users.

## 2026-12-16 14:04 — Filtered Tiny mixed-weight decisive scoring (002653-sm226)
- verdict: clean
- 1 lane: ok (accuracy scoring) · 2 quiet: n/a · 3 expected: ok (14.0 of 22 min) · 4 exit: ok (0)
- 5 handoff: ok (Filtered Tiny registration (5a597d23) names launcher, logs and outputs) · 6 pushed: ok (main, track and scoring checkout current, no stray outputs)
- 7 docs: n/a · 8 no waiting agent: ok (detached Bash launcher, stdout_tty false, no agent parent) · 9 outside work: ok (queued GPU scoring)
- notes: The decisive pass used session inputs and the registered 0.8 GPU memory cap.

## 2026-12-16 14:17 — Filtered Tiny mixed-weight T24 scoring (002654-sm226)
- verdict: clean
- 1 lane: ok (accuracy scoring) · 2 quiet: n/a · 3 expected: ok (13.6 of 20 min) · 4 exit: ok (0)
- 5 handoff: ok (Filtered Tiny registration (5a597d23) names launcher, logs and outputs) · 6 pushed: ok (main, track and scoring checkout current, no stray outputs)
- 7 docs: n/a · 8 no waiting agent: ok (detached Bash launcher, stdout_tty false, no agent parent) · 9 outside work: ok (queued GPU scoring)
- notes: The T24 pass used session inputs and the registered 0.8 GPU memory cap.

## 2026-12-16 14:27 — Filtered Tiny mixed-weight pre-extra scoring (002655-sm226)
- verdict: clean
- 1 lane: ok (accuracy scoring) · 2 quiet: n/a · 3 expected: ok (9.9 of 15 min) · 4 exit: ok (0)
- 5 handoff: ok (Filtered Tiny registration (5a597d23) names launcher, logs and outputs) · 6 pushed: ok (main, track and scoring checkout current, no stray outputs)
- 7 docs: n/a · 8 no waiting agent: ok (detached Bash launcher, stdout_tty false, no agent parent) · 9 outside work: ok (queued GPU scoring)
- notes: Pass one used session inputs and the registered 0.8 GPU memory cap.

## 2026-12-16 14:42 — Synthetic six-bit arithmetic (002656-sm227)
- verdict: clean
- 1 lane: ok (numerical parity only) · 2 quiet: n/a · 3 expected: ok (5.5 seconds of 2 min) · 4 exit: ok (0)
- 5 handoff: ok (Synthetic arithmetic registration (b33df2e4) names launch.py, gpu/check.out and outputs) · 6 pushed: ok (main, track and pinned implementation current, no stray outputs)
- 7 docs: n/a · 8 no waiting agent: ok (detached WMI launcher, stdout_tty false, no agent parent) · 9 outside work: ok (queued GPU diagnostic)
- notes: The ticket log confirms 12 synthetic operand batches. No speed or quality measurement.

## 2026-12-16 14:57 — Full Tiny update timing (002657-sm228)
- verdict: 1 violation
- 1 lane: ok (timing, GPU and cpu-heavy) · 2 quiet: ok (14:57:07–14:57:31 Brussels) · 3 expected: ok (24.7 seconds of 2 min) · 4 exit: ok (0)
- 5 handoff: VIOLATION (bf5c05cd names launch.py and outputs, but neither HANDOFF.md nor gpu/launch-sm228-gpu.log records the ticket ID) · 6 pushed: ok (both current, no stray outputs)
- 7 docs: pending operator review · 8 no waiting agent: ok (WMI, stdout_tty false, no agent parent) · 9 outside work: ok (operator observed CPU 4%, GPU 0%, desktop processes only before launch)
- notes: Queue history links the launcher to this ticket. Add the ID to the track handoff when recording results.
- resolution: Timing report (4659f62d) added the ticket ID to the committed handoff and recorded measurements in the track ledger. The original queue output gpu/check.out also names this ticket. Keep the audit finding for traceability.

## 2026-12-16 22:50 — Small query-gap sensitivity (002658-sm229)
- verdict: clean
- 1 lane: ok (GPU scoring only) · 2 quiet: n/a · 3 expected: ok (20.1 seconds of 3 minutes) · 4 exit: ok (0)
- 5 handoff: ok (committed ticket, launch log and outputs) · 6 pushed: ok (both branches current, no stray outputs) · 7 docs: n/a
- 8 no waiting agent: ok (detached WMI launch, stdout_tty false) · 9 outside work: ok (single CPU thread, zero loader workers)
- notes: Launch log records DONE. All 6,790 public events matched the reference across three histories. The protocol stops for review.

## 2026-12-16 23:32 — Small scheduling at the answer boundary (002659-sm230)
- verdict: clean
- 1 lane: ok (timing, GPU and CPU-heavy) · 2 quiet: ok (23:31:07–23:31:37 Brussels) · 3 expected: ok (30.1 seconds of 6 minutes) · 4 exit: ok (0)
- 5 handoff: ok (committed launch.py runbook and output paths, ticket in both logs) · 6 pushed: ok (both branches current, no stray outputs) · 7 docs: pending result processing
- 8 no waiting agent: ok (detached WMI launch, stdout_tty false) · 9 outside work: ok (no competing work reported, no compute processes visible after completion)
- notes: The launch log records DONE. Both arms and the combined run have completion receipts.
- resolution: Paired report (4414680a) recorded timing, throughput and caveats in the track ledger. No native latency claim.

## 2026-12-17 02:51 — Matched six-bit Small scheduling (002660-sm231)
- verdict: clean
- 1 lane: ok (timing, GPU and CPU-heavy) · 2 quiet: ok (Dec 16 23:49:20 to Dec 17 02:49:35 Brussels) · 3 expected: ok (180.3 of 360 minutes) · 4 exit: ok (0)
- 5 handoff: ok (committed launch.py runbook and output paths, ticket in both logs) · 6 pushed: ok (both branches current, no stray outputs) · 7 docs: ok (paired result 24338d80 records throughput and limits)
- 8 no waiting agent: ok (detached WMI launch, stdout_tty false) · 9 outside work: ok (no competing work reported)
- notes: The launch log records DONE. The final receipt, 23 matched blocks, 23 pass receipts per arm and 723 output pairs are present.

## 2026-12-17 02:59 — Campaign session inputs (002661-cam-session)
- verdict: clean
- Lane, quiet window, duration and exit checks passed.
- Private handoff, repository sync, detached launch and resource checks passed. Private result review complete.

## 2026-12-17 03:06 — Matched six-bit Small result claim (002662-sm231-result)
- verdict: clean
- 1 lane: n/a · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a (detached Git claim only, no command)
- 6 pushed: ok (origin/codex/sm231 contains 24338d80, neither branch ahead, report-only scan found 349239 ignored files and zero tracked on another branch)
- 7 docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a (no compute job)

## 2026-12-17 14:02 — Causal Small registration claim (002664-sm232-plan)
- verdict: clean
- 1 lane: n/a · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a (plan and Git claim detached immediately without a command)
- 6 pushed: ok (main and track match their remotes, Causal Small registration (ec4e62b4) pushed, 349272 ignored files scanned and zero tracked on another branch)
- 7 docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a (no compute job)

## 2026-12-17 14:16 — Factory dependency graph claim (002665-factory-graph)
- verdict: clean
- 1 lane: n/a · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a (Git claim detached immediately without a command)
- 6 pushed: ok (main matches origin/main, which contains the dependency scheduler and dashboard commit (c3ccc02f). Of 349289 ignored files, zero were tracked on another local branch.)
- 7 docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a (no compute job)

## 2026-12-17 14:19 — Build 126 fork labels and follow-up tasks (002666-fork126)
- verdict: clean
- 1 lane: n/a · 2 quiet: n/a · 3 expected: n/a · 4 exit: ok (0 in 0.6 s) · 5 handoff: n/a (Git commit only)
- 6 pushed: ok (main matches origin/main and contains the four claimed files in 0a9790e0. Of 349291 ignored files, zero were tracked on another local branch.)
- 7 docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a (no compute job)

## 2026-12-17 14:28 — Causal Small scoring admission (002667-sm232-guards)
- verdict: clean
- 1 lane: n/a · 2 quiet: n/a · 3 expected: n/a · 4 exit: ok (0 in 0.6 s) · 5 handoff: n/a (Git commit only)
- 6 pushed: ok (main matches origin/main. The scoring guard commit (1f7f375a) changed only the two claimed files. Of 349304 ignored files, zero were tracked on another local branch.)
- 7 docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a (no compute job)

## 2026-12-17 15:17 — Causal Small training (002663-sm232)
- verdict: clean on checked scope, full stray scan deferred to scoring completion
- 1 lane: ok (accuracy only) · 2 quiet: n/a · 3 expected: ok (76m09s of 120 min reserved, 85 min design estimate) · 4 exit: ok (0)
- 5 handoff: ok (training registration ec4e62b4 names launch.py and outputs, ticket in both logs) · 6 pushed: ok (main and track current)
- 7 docs: n/a · 8 no waiting agent: ok (detached, stdout noninteractive) · 9 outside work: ok (GPU and cpu-heavy held throughout)
- All four receipts match on order, 31,962,943 reviews, 27,918,994 labels and 1,189 updates per arm.
- The 14:28 scan found no strays. Only Pages JSON was committed across refs since then and main has no training output directory for this experiment. Repeat the full scan after timed scoring.

## 2026-12-17 15:19 — Causal Small scoring page and training audit (002669-sm232-page)
- verdict: clean on checked scope, full stray scan deferred to scoring completion
- 1 lane: n/a · 2 quiet: n/a · 3 expected: n/a · 4 exit: ok (0 in 1.1 s) · 5 handoff: n/a (Git commit only)
- 6 pushed: ok (main and small-model match their remotes. Commit 20ec9d14 on origin/main changed exactly the five claimed files.)
- 7 docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a (no compute job)
- The 14:28 full scan found zero of 349304 ignored files tracked on another branch. Repeat after timed scoring.

## 2026-12-17 15:51 — Factory graph follow-ups (002670-graph-plan)
- verdict: clean on checked scope, full stray scan deferred to scoring completion
- 1 lane: n/a · 2 quiet: n/a · 3 expected: n/a · 4 exit: ok (0 in 0.5 s) · 5 handoff: n/a (Git commit only)
- 6 pushed: ok (main and small-model match their remotes. Commit af57d965 on origin/main changed exactly the three claimed files.)
- 7 docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a (no compute job)
- The 14:28 full scan found zero of 349304 ignored files tracked on another branch. Repeat after timed scoring.

## 2026-12-17 16:05 — Native replay and January prerequisites (002671-graph-controls)
- verdict: clean on checked scope, full stray scan deferred to scoring completion
- 1 lane: n/a · 2 quiet: n/a · 3 expected: n/a · 4 exit: ok (0 in 0.7 s) · 5 handoff: n/a (Git commit only)
- 6 pushed: ok (main and small-model match their remotes. The replay controls commit (e35cc7db) on origin/main changed exactly the four claimed files.)
- 7 docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a (no compute job)
- The 14:28 full scan found zero of 349304 ignored files tracked on another branch. Repeat after timed scoring.

## 2026-12-17 16:24 — Causal Small scoring (002668-sm232score)
- verdict: 1 violation
- 1 lane: ok (timing) · 2 quiet: ok (15:16–16:22 Brussels) · 3 expected: ok (65.7 of 120 min) · 4 exit: ok (0)
- 5 handoff: VIOLATION. Training registration (ec4e62b4) leaves scoring for separate registration. Only local operator notes identify the scoring ticket, launcher, log and output paths. Add these to the committed track handoff.
- 6 pushed: ok (main, codex/sm232 and small-model current) · 7 docs: pending readout
- 8 no waiting agent: ok (detached WMI launcher, noninteractive stdout) · 9 outside work: ok (both compute lanes held, only Git overlapped, no compute processes visible afterward)
- One full report-only scan found zero of 350,404 ignored files tracked on another local branch. This closes scoring and deferred scans for training (002663), scoring page (002669), graph plan (002670) and replay controls (002671).

## 2026-12-17 16:28 — Causal Small result (002672-sm232-result)
- verdict: clean
- 1 lane: n/a · 2 quiet: n/a · 3 expected: n/a · 4 exit: ok (0 in 1 s) · 5 handoff: n/a (Git only)
- 6 pushed: ok (main, codex/sm232 and small-model current. Commit 2019f562 on origin/codex/sm232 changed exactly the three claimed files. No branch copies among 350,409 ignored files.)
- 7 docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a (no compute job)
- Scoring (002668-sm232score) follow-up only, 5 handoff: resolved (committed ticket, launcher, log and output paths) · 7 docs: ok (track ledger links paired result, failed Past Only screen and inconclusive No Gap, no speed claim).

## 2026-12-17 16:30 — Factory graph expansion (002673-factory-graph-ui)
- verdict: clean
- 1 lane: n/a · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a (Git claim detached at 16:29, no command or exit code) · 5 handoff: n/a
- 6 pushed: ok (main current with origin/main, graph expansion commit bf781f51 covers only the four UI and test files. No branch copies among 350,412 ignored files.)
- 7 docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a (Git only)

## 2026-12-17 16:39 — Causal Small closure (002674-sm232-close)
- verdict: clean
- 1 lane: n/a · 2 quiet: n/a · 3 expected: n/a · 4 exit: ok (0 in 0.5 s) · 5 handoff: n/a (Git only)
- 6 pushed: ok (72569fc1 on origin/main changed exactly the six claimed files. Main, codex/sm232 and small-model current. No branch copies among 350,420 ignored files.)
- 7 docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a (no compute job)

## 2026-12-17 16:55 — Factory milestones (002675-factory-milestones, 002676-milestone-data)
- verdict: clean
- 1 lane: n/a · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a (002675 detached without command), ok (002676 exit 0 in 0.7 s) · 5 handoff: n/a
- 6 pushed: ok (main current with origin/main. 8d190231 covers 13 milestone, UI, test and documentation files. f1ebe01d changes only pages/data/factory.json. No branch copies among 350,422 ignored files.)
- 7 docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a (Git only)
## 2026-12-17 17:13 — Factory fullscreen graph and searchable history (002677-factory-history)
- verdict: clean
- 1 lane: n/a · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a (detached without command) · 5 handoff: n/a
- 6 pushed: ok (main current with origin/main. Graph and history update (915a1541) covers ten UI, test and documentation files. No branch copies among 350,433 ignored files.)
- 7 docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a (Git only)

## 2026-12-17 17:25 — Saved Small and Tiny timing evidence (002678-time-bound)
- verdict: clean
- 1 lane: n/a · 2 quiet: n/a · 3 expected: n/a · 4 exit: ok (0 in 1.3 s) · 5 handoff: n/a
- 6 pushed: ok (main current with origin/main. Commit 5e7bbd8d matches all seven claimed paths. No branch copies among 350,441 ignored files.)
- 7 docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a (Git only, no timing run)

## 2026-12-17 17:27 — Factory historical graph (002679-factory-archive-graph)
- verdict: clean
- 1 lane: n/a · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a (detached without command) · 5 handoff: n/a
- 6 pushed: ok (main current with origin/main. Both contain 42c59f18 covering seven UI, test and documentation files. No branch copies among 350,441 ignored files.)
- 7 docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a (Git only)

## 2026-12-17 17:33 — Tiny saved layouts (002680-tiny-layouts)
- verdict: clean
- 1 lane: n/a · 2 quiet: n/a · 3 expected: n/a · 4 exit: ok (0 in 0.9 s) · 5 handoff: n/a
- 6 pushed: ok (main and origin/main contain d228051f covering exactly the seven claimed paths. No branch copies among 350,446 ignored files.)
- 7 docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a (Git only)
## 2026-12-17 17:37 — Cold scheduling inputs and delayed labels (002681-head-cold)
- verdict: clean
- 1 lane: n/a · 2 quiet: n/a · 3 expected: n/a · 4 exit: ok (0 in 0.9 s) · 5 handoff: n/a
- 6 pushed: ok (main and origin/main contain fa54aa87 covering exactly the seven claimed paths. No branch copies among 353,369 ignored files.)
- 7 docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a (Git only)

## 2026-12-17 17:52 — Unified graph (002683-factory-graph-ux) and isolated Big build (002682-big-binary)
- verdict: 1 violation
- 1 lane: ok (CPU compilation only) · 2 quiet: n/a · 3 expected: ok (15 min estimated, 209.6 s actual) · 4 exit: ok (0). Items 1–5 and 7–9 are n/a for the Git claim detached without a command.
- 5 handoff: VIOLATION. Only the local operator handoff identifies the Big build ticket and outputs. Add a committed build handoff covering the launcher and receipt.
- 6 pushed: ok (main matches origin/main at e61d4923 covering 13 graph files. No branch copies among 364,488 ignored files. Both tasks used main.)
- 7 docs: n/a · 8 no waiting agent: ok (detached launcher, stdout redirected) · 9 outside work: ok (cpu-heavy claim, no timing overlap)
- The offline build receipt pins 98489228f and records --no-run. No tests executed.
- Follow-up. Added the missing tracked [build reference](native-scheduling/HANDOFF.md) with the verified baseline receipt and separate adapter build. The original timing of the omission remains recorded.

## 2026-12-17 17:56 — Isolated native scheduling plan (002685-native-plan)
- verdict: clean
- 1 lane: n/a · 2 quiet: n/a · 3 expected: n/a · 4 exit: ok (0 in 0.4 s) · 5 handoff: n/a
- 6 pushed: ok (main and origin/main contain 0450d2ac. Six claimed files changed and pages/data/factory.json stayed unchanged. No branch copies among 371,471 ignored files.)
- 7 docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a (Git only)

## 2026-12-17 17:59 — Big adapter build (002684-big1) and expanded graph alignment (002686-factory-arrows)
- verdict: clean
- 1 lane: ok (compile only) · 2 quiet: n/a · 3 expected: ok (208.3 s of 12 min) · 4 exit: ok (0) · 5 handoff: ok ([native receipts](native-scheduling/HANDOFF.md) include big1/report.json)
- 6 pushed: ok (main matches origin/main, including the native plan at 0450d2ac and two graph files at 96c31dcc. No branch copies among 373,269 ignored files.)
- 7 docs: n/a · 8 no waiting agent: ok (detached big1, redirected stdout) · 9 outside work: ok (cpu-heavy claim, no timing overlap during compilation)
- Git-only claim released as detached in the same second as the commit. Items 1–5 and 7–9 are n/a for that claim.

## 2026-12-17 17:59 — Big synthetic smoke check (002687-bigprobe)
- verdict: clean for correctness only. Discard timing due to report-only scan overlap.
- 1 lane: ok (timing, cpu-heavy) · 2 quiet: ok (17:58:13–18 Brussels) · 3 expected: ok (5.4 s of 2 min) · 4 exit: ok (0)
- 5 handoff: ok ([runbook](native-scheduling/HANDOFF.md) at 0450d2ac, bigprobe-queue.log and bigprobe/report.json) · 6 pushed: ok (main matches origin/main, adjacent 002684/002686 scan found no branch copies)
- 7 docs: correctness summary below, no speed claim · 8 no waiting agent: ok (detached, redirected stdout) · 9 outside work: CPU claim held. Prior report-only scan overlapped this check. No additional scan during the clock sweep.
- Two synthetic cases, 16 rows, zero mismatches. Native test passed.

## 2026-12-17 18:03 — Big synthetic clock sweep (002688-bigclock)
- verdict: clean for correctness only. Exclude all timing results.
- 1 lane: ok (timing, cpu-heavy) · 2 quiet: ok (17:58:35–18:01:48 Brussels) · 3 expected: ok (193.4 s of 6 min) · 4 exit: ok (0)
- 5 handoff: ok ([runbook](native-scheduling/HANDOFF.md) at 0450d2ac, bigclock-queue.log and bigclock/report.json) · 6 pushed: ok (main matches origin/main, no branch copies among 373,284 ignored files)
- 7 docs: pending operator summary · 8 no waiting agent: ok (detached, redirected stdout) · 9 outside work: CPU claim held. Prior report-only scan overlapped through 17:58:50.
- Native test passed with zero mismatches across 360 synthetic cases and 2,880 rows. The trace digest matched the receipt.
- Follow-up. Recorded the [correctness results](native-scheduling/HANDOFF.md) with timing excluded.

## 2026-12-17 18:07 — Big synthetic traces (002690-big-traces) and desktop integration hold (002691-big-hold)
- verdict: clean
- 1 lane: n/a · 2 quiet: n/a · 3 expected: n/a · 4 exit: ok (both 0 in 1.3 and 1.0 seconds) · 5 handoff: n/a
- 6 pushed: ok (main and origin/main include 8b681d19 and d2f2a813. Both commits match their claimed paths. No branch copies among 382,048 ignored files.)
- 7 docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a (Git only)

## 2026-12-17 18:08 — Small synthetic adapter compilation (002689-small1)
- verdict: clean for compilation only
- 1 lane: ok (build only, cpu-heavy) · 2 quiet: n/a · 3 expected: ok (207.7 s of 12 min) · 4 exit: ok (0)
- 5 handoff: ok ([runbook](native-scheduling/HANDOFF.md) at 8b681d19, small1-queue.log and small1/report.json) · 6 pushed: ok (main matches origin/main, adjacent 002690/002691 scan found no branch copies among 382,048 ignored files)
- 7 docs: n/a · 8 no waiting agent: ok (detached, redirected stdout) · 9 outside work: ok (cpu-heavy held, no timing overlap)
- Locked offline build enabled the Small feature and ran no tests. All three Small model hashes were verified separately before dispatch. Runtime checks are separate.

## 2026-12-17 18:08 — Small synthetic runtime (002692-smallrun)
- verdict: clean
- 1 lane: ok (timing, cpu-heavy) · 2 quiet: ok (18:07:48–55 Brussels) · 3 expected: ok (7.6 s of 3 min) · 4 exit: ok (0)
- 5 handoff: ok ([runbook](native-scheduling/HANDOFF.md) at 8b681d19, smallrun-queue.log and smallrun/report.json) · 6 pushed: ok (main matches origin/main, adjacent pre-dispatch scan found no branch copies among 382,048 ignored files)
- 7 docs: ok ([synthetic debug timings and limits](native-scheduling/HANDOFF.md)) · 8 no waiting agent: ok (detached, redirected stdout) · 9 outside work: ok (cpu-heavy held, prior scan finished before dispatch, CUDA disabled for the test)
- Native test passed with 38 state checks, 18 updates and 18 restores. The trace digest matched the receipt.

## 2026-12-17 18:16 — Automatic factory prerequisites (002693-factory-prereqs)
- verdict: clean
- 1 lane: n/a · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main and contains af64e6ec, no branch copies among 382,070 ignored files)
- 7 docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a
- Git-only reservation recorded as detached at 18:14:23 Brussels with no command. The 13-file graph commit passed git show --check.

## 2026-12-17 18:22 — Factory receipts (002694-factory-receipts)
- verdict: clean
- 1 lane: n/a · 2 quiet: n/a · 3 expected: n/a · 4 exit: ok (0 in 0.4 s) · 5 handoff: n/a (Git commit only)
- 6 pushed: ok (main matches origin/main at 91b49399, zero branch copies among 382,082 ignored files)
- 7 docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a (no compute job)
- The commit matched all seven claimed paths and passed git show --check.

## 2026-12-17 18:41 — Untimed Tiny coverage (002695-w01coverage)
- verdict: 2 violations
- 1 lane: ok (untimed coverage only) · 2 quiet: n/a · 3 expected: ok (25.9 s of 5 min)
- 4 exit: VIOLATION (1). The reference observer rejected update 1 on pinned loss. STOP recorded, no candidate arm, no retry or speed result.
- 5 handoff: VIOLATION (ticket and outputs in local handoff only, no committed ticket or launcher handoff)
- 6 pushed: ok (main and SM228 match remotes, zero branch copies among 382,091 ignored files)
- 7 docs: n/a · 8 no waiting agent: ok (detached WMI launcher, noninteractive stdout) · 9 outside work: ok (GPU, training-source and heavy CPU held)

Operator follow-up for Untimed Tiny coverage (002695). The [committed handoff](tiny-coverage/HANDOFF.md) corrects the missing record. The original trace handler counted the same update repeatedly. CPU reproduction caught the false mismatch before the first write and verified a single callback per update after correction. The failed ticket stays in history.
## 2026-12-17 18:46 — Tiny coverage record (002696-tiny-coverage-log) and corrected coverage (002697-w01observed)
- verdict: 1 violation
- Git only: 4 exit ok (0 in 0.5 s, 6aad53d1 passed git show --check). Item 6 shared below, all others n/a.
- 1 lane: ok (untimed coverage) · 2 quiet: n/a · 3 expected: ok (26.2 s of 5 min, 52.1 s combined of 10 min)
- 4 exit: VIOLATION (1). TorchScript reported `extra indices` in ref.log. STOP recorded before candidate launch. No retry or speed result.
- 5 handoff: ok ([runbook](tiny-coverage/HANDOFF.md) at 6aad53d1, w01fixed.py launch and w01-observed/queue.log) · 6 pushed: ok (main and SM228 aligned with remotes, no branch copies among 382,100 ignored files)
- 7 docs: n/a · 8 no waiting agent: ok (detached WMI launcher, noninteractive stdout) · 9 outside work: ok (GPU, training-source and cpu-heavy held)

Operator follow-up for Corrected Tiny coverage (002697). CPU reproduction isolated repeated list comprehension callbacks. [Observer review](tiny-coverage/HANDOFF.md) records all counts and remaining budget. Both stops are preserved pending review.

## 2026-12-17 18:55 — Tiny observer record (002698-tiny-observer-log) and reviewed Tiny coverage (002699-w01semantic)
- verdict: clean
- Git only: 4 exit ok (0 in 0.8 s, d7b761eb passed git show --check). Item 6 shared below, all others n/a.
- 1 lane: ok (untimed training coverage) · 2 quiet: n/a · 3 expected: ok (48 s of 5 min, 100.1 s cumulative of 10 min)
- 4 exit: ok (0, matched 25 updates per arm, 22 compact calls and fallbacks at 14–16)
- 5 handoff: ok ([runbook](tiny-coverage/HANDOFF.md) at d7b761eb, w01semantic.py launch and w01-semantic/queue.log) · 6 pushed: ok (main and SM228 aligned with remotes on recheck, zero branch copies among 382,130 ignored files)
- 7 docs: n/a · 8 no waiting agent: ok (detached WMI launcher, noninteractive stdout) · 9 outside work: ok (GPU, training-source and cpu-heavy held)

## 2026-12-17 18:59 — Automatic training reserve (002700-factory-reserve)
- verdict: clean
- 1 lane: n/a · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main and origin/main at 66de1afa include 16e26ec8, prior 18:55 scan found zero branch copies, no track outputs from this claim)
- 7 docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a
- Git-only reservation recorded as detached at 18:55:43 Brussels with no command. The 17-file reserve commit passed git show --check.

## 2026-12-17 19:01 — Factory estimates (002702-factory-estimates) and live reserve handoff (002703-live-handoff)
- verdict: clean
- 1 lane: n/a · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a for detached reservation with no command, ok for five-file commit (0 in 0.4 s) · 5 handoff: n/a
- 6 pushed: ok (main and origin/main aligned, estimate display and test (4c267f2c) and handoffs and snapshot (3024d8cf) passed git log --check)
- 7 docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a
- Both claims held Git only. The 18:55 scan found no branch copies and neither claim produced track outputs.

## 2026-12-17 19:12 — CPU reserve (002704-cpu-reserve)
- verdict: clean
- 1 lane: n/a · 2 quiet: n/a · 3 expected: ok (1.3 s of 1 min) · 4 exit: ok (0) · 5 handoff: n/a
- 6 pushed: ok (main and origin/main both contain the six-file CPU reserve commit (ed48c5a7), git show --check passed, zero branch copies among 382,155 ignored files)
- 7 docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a
- Git-only commit in the main checkout. No benchmark or track job ran under this claim.

## 2026-12-17 19:13 — Answer-time loader memory (002705-timepeak)
- verdict: clean
- 1 lane: ok (synthetic memory and parity only) · 2 quiet: n/a · 3 expected: ok (55.9 s of 3 min) · 4 exit: ok (0)
- 5 handoff: ok (live-training runbook, queue log and receipt named at ed48c5a7) · 6 pushed: ok (main aligned with origin/main, 19:12 stray scan clean, no separate track)
- 7 docs: n/a · 8 no waiting agent: ok (detached WMI launch, stdout redirected) · 9 outside work: ok (cpu-heavy held, CUDA hidden, no timing overlap)
- All five paired fingerprints matched from 9 through 262,144 rows. Each verified bundle was released.

## 2026-12-17 19:16 — Loader memory record (002706-loader-record)
- verdict: clean
- 1 lane: ok (Git only) · 2 quiet: n/a · 3 expected: ok (1 s of 1 min) · 4 exit: ok (0)
- 5 handoff: n/a · 6 pushed: ok (main and origin/main contain the loader handoff commit (b890adb7), git show --check passed, zero branch copies among 382,157 ignored files)
- 7 docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a
- The four committed paths match the queue command. No track job ran under this claim.

## 2026-12-17 19:17 — Tiny synthetic snapshot replay (002707-tinyreplay)
- verdict: clean
- 1 lane: ok (synthetic CPU correctness only) · 2 quiet: n/a · 3 expected: ok (38 s of 3 min) · 4 exit: ok (0)
- 5 handoff: ok (live-training runbook, queue log and receipt at b890adb7) · 6 pushed: ok (main aligned with origin/main, no separate track, zero branch copies among 382,160 ignored files)
- 7 docs: n/a · 8 no waiting agent: ok (detached WMI launcher, redirected stdout) · 9 outside work: ok (cpu-heavy held, CUDA hidden, no timing overlap)
- Receipt hash matched the script. All 12 synthetic cases passed 8,130 reconstruction checks and rejected 96 invalid inputs with full snapshot fallback.

## 2026-12-17 19:20 — Tiny replay record (002708-replay-record)
- verdict: clean
- 1 lane: ok (Git only) · 2 quiet: n/a · 3 expected: ok (0.8 s of 1 min) · 4 exit: ok (0)
- 5 handoff: n/a · 6 pushed: ok (main and origin/main contain the replay handoff commit (8f6d32e7), git show --check passed, zero branch copies among 382,162 ignored files)
- 7 docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a
- The six committed paths match the queue command. No track job ran under this claim.

## 2026-12-17 19:21 — Wide Tiny gradient reference (002709-widegrad)
- verdict: clean
- 1 lane: ok (synthetic CPU parity) · 2 quiet: n/a · 3 expected: ok (57.6 s of 4 min) · 4 exit: ok (0)
- 5 handoff: ok (8f6d32e7 names widegrad.py, queue log and receipt) · 6 pushed: ok (main aligned with origin/main, no separate track, preceding scan found zero branch copies)
- 7 docs: n/a · 8 no waiting agent: ok (detached WMI, redirected stdout) · 9 outside work: ok (cpu-heavy held, concurrent SM233 untimed)
- Receipt hash matched the script. FP32 and BF16 covered 16 row counts each, with 32 reversed-order and 22 applicable omitted-tail fault checks.

## 2026-12-17 19:29 — Tiny gradient record (002710-gradient-record)
- verdict: clean
- 1 lane: ok (Git only) · 2 quiet: n/a · 3 expected: ok (0.4 s of 1 min) · 4 exit: ok (0)
- 5 handoff: n/a · 6 pushed: ok (main and origin/main contain the gradient record (15111331), zero branch copies among 382,170 ignored files)
- 7 docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a
- All five committed paths match the queue command. git show --check passed.

## 2026-12-17 19:29 — Synthetic two-pass lineage (002711-lineage)
- verdict: clean
- 1 lane: ok (synthetic CPU check) · 2 quiet: n/a · 3 expected: ok (12.3 s of 3 min) · 4 exit: ok (0)
- 5 handoff: ok (15111331 names lineage.py, queue log and receipt) · 6 pushed: ok (main aligned with origin/main, no separate track, preceding scan found zero branch copies)
- 7 docs: n/a · 8 no waiting agent: ok (detached WMI, redirected stdout) · 9 outside work: ok (cpu-heavy held alongside untimed Tiny training)
- Script hash matched the receipt. All four arms shared both pass order hashes and rejected 47 faults each across two synthetic 22,006-update streams. Real optimizer use remains unverified.

## 2026-12-17 19:33 — Mobile model wrapping and lineage evidence (002712-models-wrap)
- verdict: clean
- 1 lane: ok (Git only) · 2 quiet: n/a · 3 expected: ok (1.1 s of 1 min) · 4 exit: ok (0)
- 5 handoff: n/a · 6 pushed: ok (main and origin/main contain mobile graph fix (7ae5024b), zero branch copies among 382,172 ignored files)
- 7 docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a
- All six committed paths match the queue command. git show --check passed.

## 2026-12-17 19:38 — Tiny reference alignment (002713-reference-record)
- verdict: clean
- 1 lane: ok (Git only) · 2 quiet: n/a · 3 expected: ok (0.7 s of 1 min) · 4 exit: ok (0)
- 5 handoff: n/a · 6 pushed: ok (main and origin/main at 4596d9df, zero branch copies among 382,175 ignored files)
- 7 docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a
- All five paths matched the queued commit. git show --check passed.

## 2026-12-17 19:38 — Tiny synthetic grade alignment (002714-gradejoin)
- verdict: clean
- 1 lane: ok (synthetic CPU check) · 2 quiet: n/a · 3 expected: ok (36.8 s of 3 min) · 4 exit: ok (0)
- 5 handoff: ok (4596d9df names gradejoin.py, queue log and receipt) · 6 pushed: ok (main aligned with origin/main, no separate track, preceding scan found zero branch copies)
- 7 docs: n/a · 8 no waiting agent: ok (detached WMI, redirected stdout) · 9 outside work: ok (cpu-heavy held)
- Script hash matched the receipt. Across 723 invented streams, 8,036,802 rows matched and 7,230 invalid joins failed. Every stream showed a grade change invisible to binary labels.

## 2026-12-17 19:42 — Grade alignment and loader capacity (002715-alignment-record)
- verdict: clean
- 1 lane: ok (Git only) · 2 quiet: n/a · 3 expected: ok (1 s of 1 min) · 4 exit: ok (0)
- 5 handoff: n/a · 6 pushed: ok (main and origin/main contain bfe9a1a8, zero branch copies among 382,180 ignored files)
- 7 docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a
- All five paths matched the queued commit. git show --check passed.

## 2026-12-17 19:44 — Parallel window planning (002716-windowcheck)
- verdict: clean
- 1 lane: ok (synthetic CPU check) · 2 quiet: n/a · 3 expected: ok (6.9 s of 1 min) · 4 exit: ok (0)
- 5 handoff: ok (bfe9a1a8 names windowcheck.py, queue log and receipt) · 6 pushed: ok (main aligned with origin/main, no separate track, preceding scan found zero branch copies)
- 7 docs: n/a · 8 no waiting agent: ok (detached WMI, redirected stdout) · 9 outside work: ok (cpu-heavy held)
- The receipt matched the launcher hash and pinned planner 5bacb654. Across 176 synthetic lengths, the first observed changes to carry, update membership and ordering occurred at 8,193, 32,769 and 73,729 reviews respectively.

## 2026-12-17 19:46 — Tiny grade retention training (002701-sm233)
- verdict: clean
- 1 lane: ok (accuracy training) · 2 quiet: n/a · 3 expected: ok (46 min 57 s against 45 estimated and 65 reserved) · 4 exit: ok (0)
- 5 handoff: ok (bfe9a1a8 names the ticket and outputs) · 6 pushed: ok (main and sm195-run aligned, sm226-run source on remote branches, zero branch copies among 382,191 ignored files)
- 7 docs: n/a · 8 no waiting agent: ok (detached watchdog, redirected stdout) · 9 outside work: ok (GPU and training-source held)
- Start, admission, execution and completion agree. Launcher and protocol hashes matched approval. The extra pass at K=0.2 matched all 5,500 visits, 2,750 steps, 222,996,818 reviews and 186,745,172 labels. Master digest 54ce3f8c matched. Scoring remains separate.

## 2026-12-17 19:49 — Tiny training review (002718-tiny-training-review)
- verdict: clean
- 1 lane: ok (Git only) · 2 quiet: n/a · 3 expected: ok (1 s of 1 min) · 4 exit: ok (0)
- 5 handoff: n/a · 6 pushed: ok (main and origin/main contain 7af9e0b6, zero branch copies among 382,193 ignored files)
- 7 docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a
- All six committed paths matched the Git claim. git show --check passed.

## 2026-12-17 19:58 — Reserve and Tiny evidence (002719-reserve-record)
- verdict: clean
- 1 lane: ok (Git only) · 2 quiet: n/a · 3 expected: ok (1 s of 1 min) · 4 exit: ok (0)
- 5 handoff: n/a · 6 pushed: ok (main and origin/main contain 77c0461a, zero branch copies among 382,205 ignored files)
- 7 docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a
- All seven committed paths matched the Git claim. git show --check passed.

## 2026-12-17 20:05 — Archived training order (002720-order-record)
- verdict: clean
- 1 lane: ok (Git only) · 2 quiet: n/a · 3 expected: ok (0.8 s of 1 min) · 4 exit: ok (0)
- 5 handoff: n/a · 6 pushed: ok (main and origin/main contain b92aae03, zero branch copies among 382,214 ignored files)
- 7 docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a
- All five committed paths matched the Git claim. git show --check passed.

## 2026-12-17 20:17 — Full-pass receipt checks (002721-receipt-record)
- verdict: clean
- 1 lane: ok (Git only) · 2 quiet: n/a · 3 expected: ok (1.3 s of 1 min) · 4 exit: ok (0)
- 5 handoff: n/a · 6 pushed: ok (main and origin/main contain d9d19008, zero branch copies among 382,228 ignored files)
- 7 docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a
- All five committed paths matched the Git claim. git show --check passed.

## 2026-12-17 20:46 — Scheduling priority and saved outcomes (002722-factory-session-focus, 002723-duenear, 002724-duemotion, 002726-due-record)
- verdict: 1 shared handoff violation affecting both CPU tickets
- 1 lane: ok (saved CPU analyses and Git) · 2 quiet: n/a · 3 expected: ok (5/120 s, 1.2/60 s, 1/60 s) · 4 exit: ok (all three commands exited 0)
- 5 handoff: VIOLATION (3f726b1e names both CPU tickets but omits due-near/result.json and due-motion/result.json under the local operator directory. Both files and private handoff verified.)
- 6 pushed: ok (main and origin/main contain d513d97f and 3f726b1e, both passed git show --check, zero branch copies among 390,750 ignored files)
- 7 docs: n/a · 8 no waiting agent: ok (both CPU launchers marked detached with noninteractive output) · 9 outside work: ok (cpu-heavy held, no timing overlap)
- Items 1–5 and 7–9 are n/a for the Git reservation released immediately without a command. All five paths matched the later Git commit.

## 2026-12-17 20:49 — Small anchored queue (002725-duesmall)
- verdict: clean
- 1 lane: ok (synthetic CPU correctness) · 2 quiet: n/a · 3 expected: ok (275.5 s of 420 s) · 4 exit: ok (0)
- 5 handoff: ok (committed native scheduling handoff names the ticket, queue logs and ds1 outputs) · 6 pushed: ok (main even with origin/main, no branch copies among 391,020 ignored files)
- 7 docs: n/a · 8 no waiting agent: ok (Factory Log detached, noninteractive output) · 9 outside work: ok (cpu-heavy held, no timing overlap)
- The isolated native test passed. Binary and trace hashes matched the ds1 receipt for 168 records.

## 2026-12-17 20:51 — Anchored scheduling policy (002727-due-policy)
- verdict: clean
- 1 lane: ok (Git only) · 2 quiet: n/a · 3 expected: ok (1.3 s of 1 min) · 4 exit: ok (0)
- 5 handoff: n/a · 6 pushed: ok (main and origin/main contain c567d89a, zero branch copies among 391,020 ignored files)
- 7 docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a
- All seven paths matched the claim and git show --check passed. The committed native scheduling handoff now names due-near/result.json and due-motion/result.json. Both files exist and contain the respective script hashes.

## 2026-12-18 07:00 — Small full-grade control (002717-sm234)
- verdict: clean
- 1 lane: ok (accuracy training) · 2 quiet: n/a · 3 expected: ok (675m09s, 674 estimated, 840 reserved) · 4 exit: ok (0)
- 5 handoff: ok (live training handoff d9d19008, both pass receipts and packet queue.log) · 6 pushed: ok (main even, pinned source on remote branches, no branch copies among 391,034 ignored files)
- 7 timing docs: n/a · 8 no waiting agent: ok (detached watchdog) · 9 outside work: ok (no timing overlap)
- Both pass orders, offsets and checkpoint digests verified. No scoring admission.

## 2026-12-18 07:07 — Dashboard status protection (002729-factory-status, 002730-factory-status)
- verdict: clean
- 1 lane: ok (plan and Git) · 2 quiet: n/a · 3 expected: n/a (administrative claims) · 4 exit: ok (plan detached, commit 0 in 0.9 s, both released)
- 5 handoff: n/a · 6 pushed: ok (main and origin/main at 7b6c21dc, no branch copies among 391,053 ignored files)
- 7 timing docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a
- The isolated queue suite passed in 78.6 s. The dashboard read preserved the ticket and claim bytes. The scheduler subsequently cleared the stale fixture.

## 2026-12-18 09:14 — Small control dashboard publication (002731-factory-stock)
- verdict: clean
- 1 lane: ok (Git only) · 2 quiet: n/a · 3 expected: n/a (administrative claim) · 4 exit: ok (0 in 0.7 s, released)
- 5 handoff: n/a · 6 pushed: ok (three scoped files in 38b88ee0 on main and origin/main, no branch copies among 391,056 ignored files)
- 7 timing docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a
- The missing training result was added with no accuracy claim. The dashboard sync check reported zero issues.

## 2026-12-18 09:56 — Dynamic replay registration (002733-factory-due200)
- verdict: clean
- 1 lane: ok (Git only) · 2 quiet: n/a · 3 expected: n/a (administrative claim) · 4 exit: ok (0 in 0.5 s, released)
- 5 handoff: n/a · 6 pushed: ok (three scoped files in 9d92c46e on main and origin/main, no stray output conflicts)
- 7 timing docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a

## 2026-12-18 10:05 — Dynamic Small replay (002732-due200)
- verdict: clean
- 1 lane: ok (heavy CPU only) · 2 quiet: n/a · 3 expected: ok (737.6 s of 40 min) · 4 exit: ok (0)
- 5 handoff: ok (9d92c46e names ticket, logs and outputs) · 6 pushed: ok (main even, no stray outputs)
- 7 timing docs: n/a · 8 no waiting agent: ok (detached) · 9 outside work: ok (no timing overlap)
- Trace and adapter hashes matched for 400 choices. The two forced sets shared 191 cards. The threshold paths stopped earlier.

## 2026-12-18 10:11 — Dynamic replay evidence (002734-factory-due200, 002735-factory-due200, 002736-factory-due200)
- verdict: ledger publication gap corrected
- 1 lane: ok (ledger and Git) · 2 quiet: n/a · 3 expected: n/a (administrative claims) · 4 exit: ok (ledger detached, commits 0 in 1.0 and 0.8 s, all released)
- 5 handoff: n/a · 6 pushed: ok (report 359c3481 and scoped ledger addition ec35afcc, main even and no stray output conflicts)
- 7 timing docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a
- The initial report left the ledger entry local. The follow-up claim published only that line and preserved unrelated edits.

## 2026-12-18 18:13 — Small 20% grade weight (002728-sm234)
- verdict: clean
- 1 lane: ok (accuracy training) · 2 quiet: n/a · 3 expected: ok (672m59s, 674 estimated, 840 reserved) · 4 exit: ok (0)
- 5 handoff: ok (7b6c21dc, packet log and both pass receipts) · 6 pushed: ok (main even, pinned source on remote branches, no stray branch copies)
- 7 timing docs: n/a · 8 no waiting agent: ok (detached watchdog) · 9 outside work: ok (no timing or GPU overlap, separate heavy CPU claim)
- Both 22,006-update receipts matched the completion record. The original wrapper released both restored claims. Automatic Small 50% training (002737-sm234) took both at 18:13:24 Brussels. No restart or duplicate exit.

## 2026-12-18 18:17 — Small training publication (002738-factory-mix)
- verdict: clean
- 1 lane: ok (ledger and Git) · 2 quiet: n/a · 3 expected: ok (2.1 s of 1 min) · 4 exit: ok (0, both claims released)
- 5 handoff: n/a · 6 pushed: ok (ea198aaa, five scoped files including one ledger addition, main even and no stray branch copies)
- 7 timing docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a
- Pages run 50347720846 passed. The live snapshot shows one Small 20% result and the running Small 50% arm.

## 2026-12-18 21:26 — Session opening and registration (002739-sessionlock, 002740-factory-sessionlock)
- verdict: clean
- 1 lane: ok (heavy CPU and Git respectively) · 2 quiet: n/a · 3 expected: ok (98.9 s of 30 min and 0.6 s of 1 min) · 4 exit: ok (both 0 and released)
- 5 handoff: ok (b30c264c, queue log and output receipt) · 6 pushed: ok (main even, no separate checkout or stray branch copies)
- 7 timing docs: n/a · 8 no waiting agent: ok (detached pilot) · 9 outside work: ok (no timing overlap, separate GPU and training-source claims)
- Both archived reference checks and all 14 output hashes passed. The operator left the frozen-score analysis to its owner.

## 2026-12-18 21:31 — Session-opening publication (002741-factory-sessionlock, 002742-factory-sessionlock)
- verdict: clean
- 1 lane: ok (ledger and Git) · 2 quiet: n/a · 3 expected: ok (2.1 s and 1.6 s of 1 min each) · 4 exit: ok (both 0 and released)
- 5 handoff: n/a · 6 pushed: ok (048d098d and f3a13ef0 on main, no stray branch copies)
- 7 timing docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a
- Pages run 50382361791 passed. Verified one aggregate result and its due-count table on the live dashboard.

## 2026-12-18 23:20 — Periodic Small queue refresh (002743-sessioncadence)
- verdict: clean
- 1 lane: ok (CPU-heavy only) · 2 quiet: n/a · 3 expected: ok (279.8 s of 30 min) · 4 exit: ok (0, released)
- 5 handoff: ok (aa821f40 and receipt) · 6 pushed: ok (main current, no stray outputs)
- 7 timing docs: n/a · 8 no waiting agent: ok (detached pilot) · 9 outside work: ok (separate training lane)
- All 14 output hashes passed. The same-pass analysis separates the earlier 82% snapshot discrepancy from refresh jumps.

## 2026-12-19 05:26 — Small with 50% grade weight (002737-sm234)
- verdict: clean
- 1 lane: ok (GPU and training-source) · 2 quiet: n/a · 3 expected: ok (673m16s of 674 estimated, 840 reserved) · 4 exit: ok (0, released)
- 5 handoff: ok (live training and dispatch log) · 6 pushed: ok (main even, isolated trainer clean)
- 7 timing docs: n/a · 8 no waiting agent: ok (detached) · 9 outside work: ok (both concurrent analyses held separate CPU-heavy claims)
- Both training passes verified. The timing records give no speed verdict.

## 2026-12-19 10:24 — Tiny with 10% grade weight (002744-sm235)
- verdict: clean
- 1 lane: ok (GPU and training-source) · 2 quiet: n/a · 3 expected: ok (297m28s elapsed, 296 estimated, 380 reserved) · 4 exit: ok (0, released)
- 5 handoff: ok (5f99c501 and packet log) · 6 pushed: ok (main even, isolated trainer clean)
- 7 timing docs: n/a · 8 no waiting agent: ok (detached watchdog dispatch) · 9 outside work: ok (no overlapping timed work)
- Both training passes and checkpoint checks passed. No scoring or speed verdict.

## 2026-12-19 17:42 — Big trainer clarification (002745-factory-pr8-source)
- verdict: clean
- 1 lane: n/a · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main at ed38f1ea, includes 16ce7ec0, zero stray branch copies)
- 7 timing docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a
- Git claim only. History records detachment at acquisition and the claim was released. Both commits passed git show --check. Synthetic tests still require review and permission.

## 2026-12-19 19:42 — Tiny selector plan and status (002746-factory-w01-plan, 002748-factory-w01-status)
- verdict: clean. The scan after Tiny timing found no stray copies.
- 1 lane: n/a · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (plan 68707e25 and dashboard correction aa97e463 on main, no commits ahead)
- 7 timing docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a
- Git claims only. Both detached at acquisition and released. The publisher now includes the approved Tiny owner in the queue summary as well as the graph.

## 2026-12-19 19:53 — Tiny selector timing (002747-w01device)
- verdict: clean
- 1 lane: ok (timing, GPU, training source, heavy CPU) · 2 quiet: ok · 3 expected: ok (681.8 s of 720 s, children 680.84 s of 695 s) · 4 exit: ok (0, released)
- 5 handoff: ok (68707e25 and queue.log) · 6 pushed: ok (main and Tiny reference current, zero stray branch copies)
- 7 timing docs: ok ([paired timing](w01-device/HANDOFF.md)) · 8 no waiting agent: ok (detached) · 9 outside work: ok (no overlapping heavy claims, CPU/GPU at most 10%/0% at start)
- All 16 processes preserved the archived updates and final digest. No allocator retries or out-of-memory events. Training speed remained inconclusive. Keep the control.

## 2026-12-19 19:57 — Tiny timing verdict and session reserve (002749-factory-session-reserve)
- verdict: clean
- 1 lane: n/a · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main and origin/main at 2b4ecbe8, no new track files since the clean scan)
- 7 timing docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a
- Released the Git and ledger claims. The scoped 16-file commit passed whitespace checks.

## 2026-12-19 20:07 — Session evidence and Tiny verdict (002751-factory-session-evidence)
- verdict: clean
- 1 lane: n/a · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main and origin/main at 4cd11a46, no track changes since clean scan)
- 7 timing docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a
- Git claim detached at acquisition and released. The scoped 14-file commit passed whitespace checks. Pages run 50527637859 succeeded.

## 2026-12-19 20:08 — Long Tiny recurrence fixtures (002752-w03fixture)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (2.0 of 10 min) · 4 exit: ok (0)
- 5 handoff: ok (4cd11a46, queue.log) · 6 pushed: ok (main and SM228, zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 CPU-heavy: ok, no timing overlap
- Independent review confirmed all 30 receipts and the runner hash. CPU checks covered resumed state, reset and six final-window gradients. CUDA parity and speed remain untested.

## 2026-12-19 20:15 — Tiny recurrence verdict and normalization handoff (002753-factory-w03-result)
- verdict: clean
- 1 lane: n/a · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main and origin/main at a1df175b, zero stray copies)
- 7 timing docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a
- Git and ledger claims released. The six-file commit passed whitespace checks. Pages run 50528401082 succeeded.

## 2026-12-19 20:15 — Wide Tiny normalization fixtures (002754-w02fixture)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (76.4 s of 6 min) · 4 exit: ok (0)
- 5 handoff: ok (a1df175b and queue.log) · 6 pushed: ok (main current, zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy held and released)
- All 225 receipts matched 450 distinct aggregate cases and the runner digest matched. Synthetic CPU evidence only.

## 2026-12-19 20:22 — Tiny normalization verdict and session scoring prerequisites (002755-factory-w02-session)
- verdict: clean
- 1 lane: n/a · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main and origin/main at 28062742, zero stray copies)
- 7 timing docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a
- Git and ledger claims released. No command ran under this ticket. The 11-file commit passed whitespace checks. Pages run 50529225654 succeeded.

## 2026-12-19 20:23 — Session history at the answer boundary (002756-sessionprefix)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (2.8 s of 5 min) · 4 exit: ok (0)
- 5 handoff: ok (session prerequisites commit 28062742 and queue.log) · 6 pushed: ok (main current, zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy held and released)
- All three synthetic receipts matched 65,553 rows and six masks each. Runner and source digests matched. No model scoring or timing claim.

## 2026-12-19 20:29 — Session history evidence and mask reload protocol (002757-factory-prefix-proof)
- verdict: clean
- 1 lane: n/a · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main and origin/main at d1ea418d, zero stray copies)
- 7 timing docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a
- Git and ledger claims released. No command ran under this ticket. The 11-file commit passed whitespace checks. Pages run 50529894316 succeeded.

## 2026-12-19 20:30 — Session mask reload (002758-sessionmask)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (3.6 s of 5 min) · 4 exit: ok (0)
- 5 handoff: ok (d1ea418d and queue.log) · 6 pushed: ok (main current, zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released)
- All six synthetic arm receipts matched passed.json. No trained weights or real inputs.

## 2026-12-19 20:37 — Session mask evidence and Instant label trace protocol (002759-factory-session-mask)
- verdict: clean
- 1 lane: n/a · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main and origin/main at 14700aa4, zero stray copies)
- 7 timing docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a
- Git and ledger claims released. No command ran under this ticket. Commit passed whitespace checks. Pages run 50530639805 succeeded.

## 2026-12-19 20:38 — Instant labels before reduction (002760-sessionselector)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (4.6 s of 5 min) · 4 exit: ok (0)
- 5 handoff: ok (14700aa4 and queue.log) · 6 pushed: ok (main current, zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released, no timing overlap)
- Whole and split synthetic histories yielded identical label and packed hashes, 32,787 Instant labels and 7,287 matched benchmark rows.

## 2026-12-19 20:44 — Instant label evidence and matched comparison plan (002761-factory-label-proof)
- verdict: clean
- 1 lane: n/a · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main and origin/main at 9c347af7, zero stray copies)
- 7 timing docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a
- Git and ledger claims released. No command ran under this ticket. Commit passed whitespace checks. Pages run 50531342492 succeeded.

## 2026-12-19 20:45 — Refresh consistency (002762-cadencepack)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (3.5 s of 5 min) · 4 exit: ok (0)
- 5 handoff: ok (9c347af7 and queue.log) · 6 pushed: ok (main matched origin/main, zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released, no timing overlap)
- Synthetic packing matched across 579 shared probes and 1,200 updates. Four injected faults detected. Runner, recorder and both trace hashes matched. No model scores tested.

## 2026-12-19 20:53 — Refresh evidence and clock protocol (002763-factory-refresh-evidence)
- verdict: clean
- 1 lane: n/a · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main and origin/main at 720c23bf, zero stray copies)
- 7 timing docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a
- Git and ledger claims released. No command ran under this ticket. The evidence commit passed whitespace checks. Pages run 50532323359 succeeded.

## 2026-12-19 20:56 — Non-session clocks (002764-sessionclock)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (3.7 s of 5 min) · 4 exit: ok (0)
- 5 handoff: ok (720c23bf and queue.log) · 6 pushed: ok (main matched origin/main, zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released, no timing overlap)
- Nine invented cases recorded, including two overlaps. Worker and all 11 source hashes matched. No model scoring or GPU use.

## 2026-12-19 21:02 — Clock evidence publication (002765-factory-clock-proof)
- verdict: clean
- 1 lane: n/a · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main and origin/main at 31b855cf, zero stray copies)
- 7 timing docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a
- Git and ledger claims released. No command ran under this ticket. The clock evidence commit passed whitespace checks. Pages run 50533124495 succeeded.

## 2026-12-19 21:04 — Long Tiny comparison harness (002766-w03harness)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (12 s of 5 min) · 4 exit: ok (0)
- 5 handoff: ok (committed runbook and ticket log) · 6 pushed: ok (main current, no stray copies)
- 7 docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released)
- All 30 invented captures matched their receipts, both source hashes matched and 838 injected faults were detected. Peak paired tensor storage was 37,741,184 bytes. No device parity or speed claim.

## 2026-12-19 21:09 — Tiny comparator and scheduling guard publication (002767-factory-long-proof)
- verdict: clean
- 1 lane: n/a · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main and origin/main at f9c83b3b, zero stray copies)
- 7 timing docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a
- Git and ledger claims released. No command ran under this ticket. The evidence commit passed whitespace checks. Pages run 50533865636 succeeded.

## 2026-12-19 21:11 — Wide Tiny comparison (002768-w02harness)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (22.4 s of 5 min) · 4 exit: ok (0)
- 5 handoff: ok (f9c83b3b, queue.log identifies ticket) · 6 pushed: ok (main even, zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy claimed and released)
- All 225 receipts matched 450 synthetic cases and 6,750 detected faults. Both source hashes matched. CPU-only evidence establishes comparator behavior. CUDA parity remains untested.

## 2026-12-19 21:17 — Wide Tiny evidence publication (002769-factory-wide-proof)
- verdict: clean
- 1 lane: n/a · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main and origin/main at 275d3bec, zero stray copies)
- 7 timing docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a
- Git and ledger claims released. No command ran under this ticket. The evidence commit passed whitespace checks. Pages run 50534675234 succeeded.

## 2026-12-19 21:19 — Grade cost compatibility (002770-sessionloss)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (2.6 s of 5 min) · 4 exit: ok (0)
- 5 handoff: ok (committed runbook and ticket in queue.log) · 6 pushed: ok (main even, no stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy, no timing overlap)
- Seven synthetic labels. The receipt and log agree. Maximum loss differences were 1.15×10⁻⁷ on ordinary rows and 0.001359 at the clamp edge. Both met diagnostic bounds. Exact parity remains unproven.

## 2026-12-19 21:24 — Grade cost evidence publication (002771-factory-grade-proof)
- verdict: clean
- 1 lane: n/a · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main and origin/main at 8dc1cf54, zero stray copies)
- 7 timing docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a
- Git and ledger claims released. No command ran under this ticket. The evidence commit passed whitespace checks. Pages run 50535439793 succeeded.

## 2026-12-19 21:26 — Ordered evidence (002772-sessionunpack)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (3.6 s of 5 min) · 4 exit: ok (0)
- 5 handoff: ok (committed runbook and ticket in queue.log) · 6 pushed: ok (main even, no stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released, no timing overlap)
- Receipt and log agree on 1,949 invented records, 1,937 labels, 435 benchmark matches and 10 rejected faults. The runner hash matches the receipt.

## 2026-12-19 21:34 — Ordered evidence publication (002773-factory-unpack-proof)
- verdict: clean
- 1 lane: n/a · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main and origin/main at cd0a1920, zero stray copies)
- 7 timing docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a
- Git and ledger claims released. No command ran under this ticket. The publication commit passed whitespace checks. Pages run 50536393699 succeeded.

## 2026-12-19 21:35 — Preserve grade reductions (002774-sessioncost)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (2.8 s of 5 min) · 4 exit: ok (0)
- 5 handoff: ok (committed runbook and ticket in queue.log) · 6 pushed: ok (main even, zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released, no timing overlap)
- Receipt and log agree on 87 selected labels, 65 passes and 27 rejected faults across three invented histories. The runner hash matches the receipt.

## 2026-12-19 21:40 — Grade totals and paired interval correction (002775-factory-cost-proof)
- verdict: clean
- 1 lane: n/a · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main and origin/main at 46a3d801, zero stray copies)
- 7 timing docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a
- Git and ledger claims released. No command ran under this ticket. The publication commit passed whitespace checks. Pages run 50537073614 succeeded.

## 2026-12-19 21:42 — Card and note formats (002776-sessionslots)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (3.9 s of 5 min) · 4 exit: ok (0)
- 5 handoff: ok (committed runbook and ticket in queue.log) · 6 pushed: ok (main even with origin/main at 46a3d801, zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released, no timing overlap)
- Receipt and log agree on four synthetic routes with 17 writes each and six rejected faults. Runner and module hashes match the receipt.

## 2026-12-19 21:46 — Synthetic state routes and paired evidence (002777-factory-slots-proof)
- verdict: clean
- 1 lane: n/a · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main and origin/main at b82672c1, zero stray copies)
- 7 timing docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a
- Git and ledger claims released. No command ran under this ticket. The publication commit passed whitespace checks. Pages run 50537667847 succeeded.

## 2026-12-19 21:48 — Paired recall evidence (002778-sessionjoin)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (2.2 s of 5 min) · 4 exit: ok (0)
- 5 handoff: ok (committed runbook and ticket in queue.log) · 6 pushed: ok (main even with origin/main at b82672c1, zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released, no timing overlap)
- Receipt and log agree on 33,313 invented events, 21,188 pairs and 26 rejected faults. Runner and all five module hashes match.

## 2026-12-19 21:52 — Paired evidence and roster order (002779-factory-join-proof)
- verdict: clean
- 1 lane: n/a · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main and origin/main at 5f053e21, zero stray copies)
- 7 timing docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a
- Git and ledger claims released. No command ran under this ticket. The publication commit passed whitespace checks. Pages run 50538235672 succeeded.

## 2026-12-19 21:54 — Paired grade limits (002780-sessiongrade)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (1.6 s of 5 min) · 4 exit: ok (0)
- 5 handoff: ok (committed runbook and ticket in queue.log) · 6 pushed: ok (main and origin/main at 5f053e21, zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released, no timing overlap)
- Receipt and log agree on five synthetic cases and ten rejected faults. Runner hash matches.

## 2026-12-19 22:02 — Grade limits and trainer prerequisites (002781-factory-grades-proof)
- verdict: clean
- 1 lane: n/a · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main and origin/main at 25b20ed8, zero stray copies)
- 7 timing docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a
- Git and ledger claims released. No command ran under this ticket. The publication commit passed whitespace checks. Pages run 50539207295 succeeded.

## 2026-12-19 22:04 — Paired query adapter (002782-sessionadapter)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (4 s of 5 min) · 4 exit: ok (0)
- 5 handoff: ok (committed runbook and ticket in queue.log) · 6 pushed: ok (main and origin/main at 25b20ed8, zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released, no timing overlap)
- Receipt and log agree on 36 synthetic cases and 36 rejected faults. Runner hash matches.

## 2026-12-19 22:11 — Paired adapter and timing scope (002783-factory-adapter-proof)
- verdict: clean
- 1 lane: n/a · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main and origin/main at 0a0f098e, zero stray copies)
- 7 timing docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a
- Git and ledger claims released. No command ran under this ticket. The paired adapter, budget and report preparation commit (0620334e) passed whitespace checks. Pages run 50540159630 succeeded.

## 2026-12-19 22:13 Brussels — Paired session report (002784-sessionreport)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (0.60 s of 5 min) · 4 exit: ok (0)
- 5 handoff: ok (committed protocol and ticket in queue log) · 6 pushed: ok (main even with origin, zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy claimed and released)
- Synthetic fixtures only. Receipt and queue log verified with 11 pins. No GPU or speed claim.

## 2026-12-19 22:18 Brussels — Session evidence and CPU reserve (002785-factory-session-proof)
- verdict: clean
- 1 lane: n/a · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main even with origin/main, operator’s 22:14 scan found zero strays)
- 7 timing docs: n/a · 8 no waiting agent: n/a · 9 outside work: n/a
- Git and ledger claims released. No command ran under this ticket. Session evidence and CPU reserve commit (6d256e0c) matched scope and passed whitespace checks.

## 2026-12-19 22:19 Brussels — Persistent identity encoding (002786-sessionidentity)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (3.2 s of 5 min) · 4 exit: ok (0)
- 5 handoff: ok (6d256e0c and queue.log) · 6 pushed: ok (main current, zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy held and released)
- Invented records only. Three warm-up answers, five updates and four schedules. Five source pins and runner matched receipt 86cb904de8d67a84.

## 2026-12-19 22:21 Brussels — Persistent identity evidence and live cost preparation (002787-factory-identity-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, operator’s 22:20 scan found zero strays)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Git and ledger claims released. No command ran under this ticket. Identity evidence and live cost preparation (51d20b5c) matched scope and passed whitespace checks.

## 2026-12-19 22:23 Brussels — Live cost consistency (002788-sessionlink)
- verdict: clean flow, fixture failed
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (3.6 s of 5 min) · 4 exit: ok (1, explained and stopped)
- 5 handoff: ok (committed protocol and ticket in queue log) · 6 pushed: ok (main even with origin, zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy held and released)
- The exact-zero assertion at scripts/check_session_link.py line 80 relied on underflow for a −90 logit. STOP preserved, no passed.json, no retry. Fault injection and pooling remain unverified.

## 2026-12-19 22:29 Brussels — Calibration evidence and paired rank preparation (002789-factory-strata-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, operator’s 22:26 scan found zero strays)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Git and ledger claims released. No command ran under this ticket. Cost check stop, synthetic calibration and paired rank preparation (31eecb01) matched scope and passed whitespace checks.

## 2026-12-19 22:31 Brussels — Factory snapshot consistency (002791-factory-snapshot-consistency)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, operator’s 22:26 scan found zero strays)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Git claim released. No command ran under this ticket. Snapshot repair (26314110) restored the missing live cost result, bound the fingerprint to the displayed bytes and included the preceding audit. Whitespace checks passed.

## 2026-12-19 22:34 Brussels — Scalable paired discrimination (002790-sessionaucscale)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (1.1 s of 5 min) · 4 exit: ok (0)
- 5 handoff: ok (31eecb01, ticket in queue.log) · 6 pushed: ok (main even with origin, zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released, no timing overlap)
- Synthetic check matched ten billion pairs, AUC 0.50 and 0.75, and 16 fault cases. No speed claim.

## 2026-12-19 22:37 Brussels — Synthetic rank evidence (002792-factory-ranks-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, operator’s 22:34 scan found zero strays)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Git and ledger claims released. No command ran under this ticket. Synthetic rank evidence and metadata protocol (e9b8b76c) matched scope and passed whitespace checks.

## 2026-12-19 22:39 Brussels — Metadata provenance (002793-sessionmeta)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (1.5 s of 5 min) · 4 exit: ok (0)
- 5 handoff: ok (e9b8b76c and queue.log) · 6 pushed: ok (main even with origin, zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released, no timing overlap)
- Receipt ee40b10e3d2302c5 matched. Two of six synthetic rows changed after an export-only change. Four comparisons were rejected and causal admission stayed closed.

## 2026-12-19 22:42 Brussels — Metadata evidence and batched identities (002794-factory-meta-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, operator’s 22:39 scan found zero strays)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Git and ledger claims released. No command ran under this ticket. Metadata evidence and batched identity preparation (c3ffe390) matched scope and passed whitespace checks.

## 2026-12-19 22:44 Brussels — Batched entity codes (002795-sessionidbatch)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (3.3 s of 5 min) · 4 exit: ok (0)
- 5 handoff: ok (committed plan and output paths in c3ffe390, ticket in queue.log) · 6 pushed: ok (main current, zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy held and released)
- Synthetic checks covered 24 comparisons and 68 columns, rejecting 23 faults. Receipt SHA256 matches 816f6774…8010b. No speed or model verdict.

## 2026-12-19 22:47 Brussels — Batch evidence and paired idle scheduling (002796-factory-batch-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, operator’s 22:44 scan found zero strays)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Git and ledger claims released. No command ran under this ticket. Batch identity evidence and paired idle scheduling preparation (ff996021) matched scope and passed whitespace checks.

## 2026-12-19 22:47 Brussels — Paired idle scheduling report (002797-sessionpool)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (0.7 s of 5 min) · 4 exit: ok (0)
- 5 handoff: ok (committed plan and output paths in ff996021, ticket in queue.log) · 6 pushed: ok (main current, zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy held and released)
- Synthetic checks covered three histories, 19 clocks and 12 rejected cases. Receipt SHA256 matches 6cc61dd6…5032e. No speed or model verdict.

## 2026-12-19 22:52 Brussels — Paired idle evidence and four-cell collector (002798-factory-pool-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, operator’s 22:51 scan found zero strays)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Git and ledger claims released. No command ran under this ticket. Synthetic idle evidence and Small collector preparation (5f8b434b) matched scope and passed whitespace checks.

## 2026-12-19 22:54 Brussels — Four-cell Small recall collector (002799-sessionfactorial)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (2 s of 5 min) · 4 exit: ok (0)
- 5 handoff: ok (5f8b434b, ticket from queue.log) · 6 pushed: ok (main even with origin, zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released, no timing overlap)
- Synthetic checks covered four cells, six contrasts, 2,000 draws and 23 faults. Receipt SHA256 begins 8dbe0ce8c193aabd. No model scoring or speed result.

## 2026-12-19 22:58 Brussels — Four-cell evidence and metadata preparation (002800-factory-four-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, operator’s 22:57 scan found zero strays)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Git and ledger claims released. No command ran under this ticket. Synthetic recall evidence and prior metadata preparation (e637c9fb) matched scope and passed whitespace checks.

## 2026-12-19 22:58 Brussels — Prior metadata (002801-sessionmetaprefix)
- verdict: clean
- 1 lane: ok (synthetic CPU) · 2 quiet: n/a · 3 expected: ok (0.6 s of 5 min) · 4 exit: ok (0)
- 5 handoff: ok (committed plan e637c9fb and queue.log) · 6 pushed: ok (main even, zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released, no timing overlap)
- Receipt 079db92279d31065 matches the handoff. Nine invented updates, 18 variants and 25 rejections. Missing evidence on updates 4 and 6 affected paired rows 8 and 9. No measured model effect.

## 2026-12-19 23:04 Brussels — Prior metadata evidence and identity restoration preparation (002802-factory-meta-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, operator’s 23:01 scan found zero strays)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Git and ledger claims released. No command ran under this ticket. Metadata evidence and synthetic identity restoration preparation (2e5fb0a5) matched scope and passed whitespace checks.

## 2026-12-19 23:04 Brussels — Restored identities (002803-sessionidrestore)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (6.1 s of 5 min) · 4 exit: ok (0)
- 5 handoff: ok (committed runbook and ticket in queue.log) · 6 pushed: ok (main and sm195-run current, zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released, no timing overlap)
- Synthetic restore receipt 7df0f0ba matched the runner and seven pins, 32 probes by 68 columns, five states and nine rejected faults. No production persistence or model-state claim.

## 2026-12-19 23:09 Brussels — Identity rollback evidence and paired ranking preparation (002804-factory-restore-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, operator’s 23:07 scan found zero strays)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Git and ledger claims released without running a command. Identity rollback evidence and synthetic ranking preparation (f58083f8) matched scope and passed whitespace checks.

## 2026-12-19 23:11 Brussels — Stream paired recall rankings (002805-sessionrankstream)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (3.2 s of 5 min) · 4 exit: ok (0)
- 5 handoff: ok (f58083f8, ticket in queue.log) · 6 pushed: ok (main even, zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released, no timing overlap)
- Synthetic check matched the handoff’s four histories, 14 live and 10 boundary rows, 1,073,741,824 wide pairs and 21 faults. Receipt SHA256 matched the operator handoff.

## 2026-12-19 23:15 Brussels — Publish paired rankings and build 126 scheduling checks (002806-factory-rank-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, operator’s 23:12 scan found zero strays)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Git and ledger claims released without running a command. Paired ranking results, queue coverage and synthetic checks (ec50da67) matched scope and passed whitespace checks.

## 2026-12-19 23:22 Brussels — Live prediction cache isolation (002807-duecache)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (1 s of 5 min) · 4 exit: ok (0)
- 5 handoff: ok (ec50da67, ticket in queue.log) · 6 pushed: ok (main even, zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released, no timing overlap)
- Receipt and both source hashes matched. Synthetic shared-cache collision reproduced. Isolated roles passed 120,960 cases, including 60,480 stale rejections, 60,480 accepted delayed writes and 80,640 restored reads. Native behavior remains untested.

## 2026-12-19 23:31 Brussels — Publish cache isolation and prepare minimum-pull checks (002808-factory-cache-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, operator scan found 400,845 ignored files and zero strays)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Git and ledger claims released without running a command. Cache isolation and minimum-pull checks (0e6f89d0) matched scope and passed whitespace checks.

## 2026-12-19 23:31 Brussels — Minimum-pull identity (002809-duepulls)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (1.4 s of 5 min) · 4 exit: ok (0)
- 5 handoff: ok (0e6f89d0, ticket in queue.log) · 6 pushed: ok (main even with origin/main, zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released, no timing overlap)
- Both source pins and runner hash matched. All 31,104 synthetic cases and three examples passed. No native behavior or uncapped totals established.

## 2026-12-19 23:37 Brussels — Publish minimum pulls and Small state evidence (002810-factory-pulls-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, operator scan found 400,851 ignored files and zero strays)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Git and ledger claims released without running a command. Minimum pulls, Small state sizes and atomic queue checks (fc9828ca) matched scope and passed whitespace checks.

## 2026-12-19 23:37 Brussels — Atomic queue publication (002811-duepublish)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (1.3 s of 5 min) · 4 exit: ok (0)
- 5 handoff: ok (fc9828ca, ticket in queue.log) · 6 pushed: ok (main even with origin/main, zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released, no timing overlap)
- Source and runner hashes matched. All 36,864 synthetic traces, 73,728 rejections and 552,960 reads met expectations. Desktop behavior remains untested.

## 2026-12-19 23:44 Brussels — Publish atomic queue and rollback evidence (002812-factory-atomic-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, operator scan found 400,859 ignored files and zero strays)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Git and ledger claims cleared without running a command. Atomic queue evidence and float32 boundary preparation (2d44d5a1) matched scope and passed whitespace checks.

## 2026-12-19 23:44 Brussels — Float32 eligibility (002813-duef32)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (0.9 s of 5 min) · 4 exit: ok (0)
- 5 handoff: ok (2d44d5a1, ticket in queue.log) · 6 pushed: ok (main even with origin/main, zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released, no timing overlap)
- All five source hashes and runner matched. Across 243 synthetic pools, 130 memberships and 30 empty states changed as expected. All 21 controls passed.

## 2026-12-19 23:49 Brussels — Publish float32 eligibility evidence (002814-factory-f32-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, operator scan found 400,868 ignored files and zero strays)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Git and ledger claims cleared without running a command. Float32 evidence and sibling suppression preparation (8462e351) matched scope and passed whitespace checks.

## 2026-12-19 23:49 Brussels — Sibling suppression (002815-duesiblings)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (0.7 seconds of 5 minutes) · 4 exit: ok (0)
- 5 handoff: ok (8462e351, ticket in queue.log) · 6 pushed: ok (main matches origin/main, zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released, no timing overlap)
- Source and runner hashes matched. All 61,440 synthetic configurations and six examples passed.

## 2026-12-19 23:57 Brussels — Publish sibling and recovery evidence (002816-factory-sibling-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, operator scan found 400,875 ignored files and zero strays)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Git and ledger claims cleared without running a command. Recovery evidence and shown-card preparation (638e0741) matched scope and passed whitespace checks.

## 2026-12-19 23:57 Brussels — Shown card after refresh (002817-duepin)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (1.2 seconds of 5 minutes) · 4 exit: ok (0)
- 5 handoff: ok (638e0741, ticket in queue.log) · 6 pushed: ok (main matches origin/main, zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released, no timing overlap)
- Source and runner hashes matched. All 17,010 synthetic pairs, 34,020 orders and seven worked examples passed.

## 2026-12-20 00:07 Brussels — Publish shown card and anchor recovery evidence (002818-factory-pin-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 400,894 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Git and ledger claims cleared. Scoped recovery evidence and session input checks (3d1d7a03) passed whitespace checks.

## 2026-12-20 00:07 Brussels — Deleted card metadata precision (002819-sessionmetadtype)
- verdict: 1 violation
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (1.9 seconds of 5 minutes) · 4 exit: ok (0)
- 5 handoff: VIOLATION (the design in 3d1d7a03 omitted the ticket and private output paths)
- 6 pushed: ok · 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy, no timing overlap)
- Corrected in the session selector handoff with the ticket, runbook, log, receipt and outcome. Include the runbook and both outputs before future launches. No rerun.

## 2026-12-20 00:09 Brussels — Metadata outcome publication (002820-factory-meta-outcome)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 400,896 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Metadata publication (1c7fa481) corrected the missing handoff references and recorded the next runbook.

## 2026-12-20 00:12 Brussels — Review clock identity (002821-sessiontimejoin)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (2.6 seconds of 5 minutes) · 4 exit: ok (0)
- 5 handoff: ok (1c7fa481, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 400,904 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Receipt and source pins matched. All 24 safe arrangements aligned, 552 reassignments escaped historical checks and five other faults were rejected.

## 2026-12-20 00:15 Brussels — Publish review clock identity (002822-factory-clock-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 400,904 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Clock evidence and exact metadata preparation (7c174816) verified.

## 2026-12-20 00:17 Brussels — Exact metadata joins (002823-sessionmetaexact)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (3.7 seconds of 5 minutes) · 4 exit: ok (0)
- 5 handoff: ok (7c174816, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 400,910 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Receipt and source pins matched. All 5,760 synthetic rows matched the reference and 13 unsafe cases were rejected.

## 2026-12-20 00:20 Brussels — Publish exact metadata evidence (002824-factory-exact-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 400,910 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Exact join evidence and reader checks (7e29187d) verified.

## 2026-12-20 00:21 Brussels — Reader eligibility (002825-sessionmetaadmit)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (0.9 seconds of 5 minutes) · 4 exit: ok (0)
- 5 handoff: ok (7e29187d, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 400,916 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Receipt and source pins matched. The complete join preserved all three identities. The mixed join failed four of five synthetic rows.

## 2026-12-20 00:24 Brussels — Publish reader eligibility (002826-factory-reader-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 400,916 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Reader evidence and clock controls (45473b82) verified.

## 2026-12-20 00:25 Brussels — Clock provenance (002827-sessiontimesource)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (1 second of 5 minutes) · 4 exit: ok (0)
- 5 handoff: ok (45473b82, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 400,923 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Receipt and source pins matched. All 2,304 positions matched across 576 arrangements and 19 faults were rejected.

## 2026-12-20 00:28 Brussels — Publish clock provenance (002828-factory-provenance-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 400,923 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Clock provenance and preprocessing controls (81e5fa28) verified.

## 2026-12-20 00:30 Brussels — Clock ownership through preprocessing (002829-sessiontimeframe)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (2.7 seconds of 5 minutes) · 4 exit: ok (0)
- 5 handoff: ok (81e5fa28, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 400,930 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Receipt and source pins matched. Normal order held. Only the injected swap moved the session break and changed four packed positions.

## 2026-12-20 00:35 Brussels — Publish preprocessing trace (002830-factory-frame-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 400,930 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Preprocessing evidence and optimizer checks (f8a30a0a) verified.

## 2026-12-20 00:35 Brussels — Optimizer ownership (002831-sessionmuonmap)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (9.8 seconds of 5 minutes) · 4 exit: ok (0)
- 5 handoff: ok (f8a30a0a, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 400,937 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Receipt and source pins matched. All 12 layouts matched within size. External name checks rejected all 12 synthetic swaps.

## 2026-12-20 00:38 Brussels — Publish optimizer ownership (002832-factory-muon-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 400,937 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Optimizer evidence and carry checks (25a604b1) verified.

## 2026-12-20 00:40 Brussels — State ownership across chunks (002833-sessioncarrykey)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (3.4 seconds of 5 minutes) · 4 exit: ok (0)
- 5 handoff: ok (25a604b1, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 400,945 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Receipt and source pins matched. Two synthetic users and 68 windows, all 340 keys and 16 recoveries verified.

## 2026-12-20 00:46 Brussels — Publish carry evidence (002834-factory-carry-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 400,945 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Carry evidence and optimizer rate check (f134d236) verified.

## 2026-12-20 00:48 Brussels — Effective optimizer rates (002835-sessionmuonrate)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (0.6 seconds of 5 minutes) · 4 exit: ok (0)
- 5 handoff: ok (f134d236, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 400,951 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Receipt and source pins matched. All 44,012 synthetic positions matched across six groups. Six faults rejected.

## 2026-12-20 00:51 Brussels — Publish optimizer rates (002836-factory-rate-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 400,951 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Optimizer rates and CPU reserve publication (420045b1) verified.

## 2026-12-20 00:53 Brussels — Low-rank factor arithmetic (002837-sessionfactorcodec)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (3.7 seconds of 5 minutes) · 4 exit: ok (0)
- 5 handoff: ok (420045b1, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 400,958 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Receipt and source pins matched. Both CPU formats passed all 24 vector and 10 matrix cases. No device claim.

## 2026-12-20 00:56 Brussels — Publish low-rank evidence (002838-factory-factor-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 400,958 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Low-rank evidence and comparison checks (b9de36c3) verified.

## 2026-12-20 00:58 Brussels — Matched endpoint provenance (002839-sessionpairpins)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (1.1 seconds of 5 minutes) · 4 exit: ok (0)
- 5 handoff: ok (b9de36c3, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 400,966 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Receipt, runner and three source pins matched. All four combinations of descriptive endpoints passed. The check rejected 114 invalid inputs.

## 2026-12-20 01:01 Brussels — Publish matched endpoint evidence (002840-factory-pair-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 400,966 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Endpoint and queue evidence (571d2dc3) verified.

## 2026-12-20 01:04 Brussels — Training cost collection (002841-sessionpasscost)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (0.3 seconds of 5 minutes) · 4 exit: ok (0)
- 5 handoff: ok (571d2dc3, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 400,974 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Receipt and source pins matched. Two synthetic pass durations and 25 rejection cases verified. No timing claim.

## 2026-12-20 01:07 Brussels — Publish training cost evidence (002842-factory-cost-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 400,974 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Cost accounting and receipt handoff (a3f2278c) verified.

## 2026-12-20 01:10 Brussels — Receipt handoff (002843-sessionreceiptbridge)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (1.7 seconds of 5 minutes) · 4 exit: ok (0)
- 5 handoff: ok (a3f2278c, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 400,982 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- The runner and all five source pins matched. Six synthetic endpoints bound, no descriptive controls, 48 invalid handoffs rejected.

## 2026-12-20 01:12 Brussels — Publish receipt handoff (002844-factory-bridge-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 400,982 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Receipt handoff and primary recall plan (c430df42) verified.

## 2026-12-20 01:15 Brussels — Primary recall comparison (002845-sessionprimary)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (0.4 seconds of 5 minutes) · 4 exit: ok (0)
- 5 handoff: ok (c430df42, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 400,988 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- All 14 source pins and the runner matched. Nine clamped fields and both interval ranks verified. No model verdict.

## 2026-12-20 01:17 Brussels — Publish primary recall comparison (002846-factory-primary-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 400,988 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Primary recall and stateful storage plan (66ad58e8) verified.

## 2026-12-20 01:20 Brussels — Stateful factor storage (002847-sessionfactorchain)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (2.9 seconds of 5 minutes) · 4 exit: ok (0)
- 5 handoff: ok (66ad58e8, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 400,995 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Receipt and source pins matched. All 74 synthetic CPU restores matched uninterrupted storage across both widths.

## 2026-12-20 01:25 Brussels — Publish stateful storage and Tiny layout plan (002848-factory-chain-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 400,995 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Stateful storage and Tiny layout plan (3e8e1722) verified.

## 2026-12-20 01:28 Brussels — Tiny backward memory layout (002849-w05layout)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (4.9 seconds of 5 minutes) · 4 exit: ok (0)
- 5 handoff: ok (3e8e1722, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 401,002 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Verified receipt, source pins and six CPU inventory cases. No timing or peak device memory claim.

## 2026-12-20 01:31 Brussels — Publish Tiny layout and rolling snapshot plan (002850-factory-layout-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 401,002 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Tiny layout and rolling snapshot plan (be8b7da3) verified.

## 2026-12-20 01:34 Brussels — Tiny snapshot retention (002851-t24retention)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (1.1 seconds of 5 minutes) · 4 exit: ok (0)
- 5 handoff: ok (be8b7da3, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 401,009 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Verified receipt, runner and two input pins. All 1,746 recoveries matched and 468 injected faults were rejected.

## 2026-12-20 01:37 Brussels — Publish Tiny retention and four-head plan (002852-factory-retention-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 401,009 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Tiny retention and four-head plan (43911d54) verified.

## 2026-12-20 01:39 Brussels — Four-head Tiny collector (002853-w03stream)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (10.7 seconds of 5 minutes) · 4 exit: ok (0)
- 5 handoff: ok (43911d54, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 401,016 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Verified runner, checker, prior and receipt. All 30 cases passed. Peak paired capture storage was 9,445,376 bytes.

## 2026-12-20 01:42 Brussels — Publish four-head storage and metadata plan (002854-factory-stream-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 401,016 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Four-head storage and metadata plan (e57079f7) verified.

## 2026-12-20 01:45 Brussels — Mixed metadata through encoding (002855-sessionmetapipe)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (4.2 seconds of 5 minutes) · 4 exit: ok (0)
- 5 handoff: ok (e57079f7, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 401,024 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Verified runner, all nine pins and receipt. All 24 synthetic comparisons passed and 12 metadata faults were rejected.

## 2026-12-20 01:48 Brussels — Publish metadata and streaming report plan (002856-factory-meta-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 401,024 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Metadata and streaming report plan (14ac4077) verified.

## 2026-12-20 01:51 Brussels — Streaming paired recall (002857-sessionreportstream)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (4.3 seconds of 5 minutes) · 4 exit: ok (0)
- 5 handoff: ok (14ac4077, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 401,031 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Verified runner, 13 source pins and receipt. All three synthetic blocks released their buffers and sampled events. Rejected 15 faults.

## 2026-12-20 01:54 Brussels — Publish streaming recall and newest-first snapshot plan (002858-factory-report-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 401,031 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Streaming recall and newest-first plan (ac793735) verified.

## 2026-12-20 01:56 Brussels — Newest-first Tiny snapshots (002859-t24reverse)
- verdict: clean workflow, failed fixture
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (0.6 seconds of 5 minutes) · 4 exit: ok (1 handled, STOP preserved, no receipt or retry)
- 5 handoff: ok (ac793735, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 401,037 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- The orphan test removed no dependency from its reversed map. No recovery verdict. The original source and failed log remain available.

## 2026-12-20 01:59 Brussels — Publish snapshot stop and indexing preparation (002860-factory-reverse-stop)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 401,037 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Snapshot stop and indexing preparation (5552b75e) verified.

## 2026-12-20 02:03 Brussels — Tiny recurrence indexing (002861-w03index)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (1.2 seconds of 5 minutes) · 4 exit: ok (0)
- 5 handoff: ok (5552b75e, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 401,045 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Verified runner, source pins, both generated source digests and receipt. Each route rejected three injected faults.

## 2026-12-20 02:08 Brussels — Publish Tiny indexing and gradient trace plan (002862-factory-index-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 401,045 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Tiny indexing evidence (cf4bc5bd) verified.

## 2026-12-20 02:11 Brussels — Tiny gradient copies (002863-w05gradflow)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (3.6 seconds of 5 minutes) · 4 exit: ok (0)
- 5 handoff: ok (cf4bc5bd, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 401,052 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Verified runner, both source pins and six cases. All 12 direct controls detected the expected copies.

## 2026-12-20 02:14 Brussels — Publish Tiny gradient trace and sparse coverage plan (002864-factory-gradient-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 401,052 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Tiny gradient evidence (3fdef3f5) verified.

## 2026-12-20 02:16 Brussels — Sparse scheduling coverage (002865-sessioncoverage)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (0.4 seconds of 5 minutes) · 4 exit: ok (0)
- 5 handoff: ok (3fdef3f5, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 401,059 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Verified runner, 11 pins and receipt. The strict report stopped on both undefined comparisons and the reader rejected 30 injected faults.

## 2026-12-20 02:19 Brussels — Publish sparse coverage and queue candidate plan (002866-factory-coverage-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 401,059 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Sparse scheduling evidence (3ade0c35) verified.

## 2026-12-20 02:22 Brussels — Queue candidate identities (002867-dueroster)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (1.6 seconds of 5 minutes) · 4 exit: ok (0)
- 5 handoff: ok (3ade0c35, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 401,066 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Verified runner, both source pins and receipt. All 55,296 synthetic refreshes matched the full rebuilds.

## 2026-12-20 02:24 Brussels — Publish queue identities and benchmark membership plan (002868-factory-roster-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 401,066 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Queue identity result (321d56e2) verified.

## 2026-12-20 02:27 Brussels — Benchmark membership (002869-sessionmaskbind)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (0.6 seconds of 5 minutes) · 4 exit: ok (0)
- 5 handoff: ok (321d56e2, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 401,073 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Verified runner, 12 source pins and receipt. Three invalid inputs stopped before reading predictions. Both history blocks released.

## 2026-12-20 02:30 Brussels — Publish benchmark membership and scoring identity plan (002870-factory-membership-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 401,073 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Benchmark membership result (c635fbca) verified.

## 2026-12-20 02:32 Brussels — Scoring packet identity (002871-sessionscorepins)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (1.1 seconds of 5 minutes) · 4 exit: ok (0)
- 5 handoff: ok (c635fbca, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 401,080 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Verified runner, five source pins, four historical source hashes and receipt. All eight synthetic configurations passed and all 256 faults were rejected.

## 2026-12-20 02:35 Brussels — Publish scoring verification and shift plan (002872-factory-score-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 401,080 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Scoring identity result (0057ef65) verified.

## 2026-12-20 02:37 Brussels — Previous-answer shift storage (002873-sessionshift)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (3.4 seconds of 5 minutes) · 4 exit: ok (0)
- 5 handoff: ok (0057ef65, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 401,087 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Verified runner, two script pins, two historical source hashes and receipt. All 720 synthetic reads and 700 splits matched. The check detected all 16 faults.

## 2026-12-20 02:43 Brussels — Publish shift evidence and paired report plan (002874-factory-shift-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 401,087 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Shift evidence (32bfd365) verified.

## 2026-12-20 02:44 Brussels — Matched reports from scoring files (002875-sessionscorereport)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (0.8 seconds of 5 minutes) · 4 exit: ok (0)
- 5 handoff: ok (32bfd365, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 401,094 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Verified runner, 17 source pins and receipt. Four synthetic reports matched and all 28 corrupted inputs were rejected.

## 2026-12-20 02:47 Brussels — Publish matched report evidence and clock plan (002876-factory-report-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 401,094 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Matched report evidence (ca212987) verified.

## 2026-12-20 02:50 Brussels — Small gap effects at both clocks (002877-sessiongapclock)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (1.1 seconds of 5 minutes) · 4 exit: ok (0)
- 5 handoff: ok (ca212987, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 401,100 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Verified runner, 18 source pins and receipt. All 24 estimates matched, two synthetic reversals occurred and all 20 faulty inputs were rejected.

## 2026-12-20 02:53 Brussels — Publish clock evidence and wide Tiny address plan (002878-factory-gap-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 401,100 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Clock evidence (e8a51da5) verified.

## 2026-12-20 02:55 Brussels — Wide Tiny normalization addresses (002879-w02address)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (1 second of 5 minutes) · 4 exit: ok (0)
- 5 handoff: ok (e8a51da5, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 401,108 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Verified runner, two script pins, historical source hash and receipt. All six layouts matched, with 4,096 slots and reads per layout. All six faults were rejected.

## 2026-12-20 03:00 Brussels — Publish Tiny address evidence and session plan (002880-factory-address-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 401,108 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Tiny address evidence (78c2d76e) verified.

## 2026-12-20 03:02 Brussels — Remaining session clocks (002881-sessionfullclock)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (0.6 seconds of 5 minutes) · 4 exit: ok (0)
- 5 handoff: ok (78c2d76e, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 401,115 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Verified runner, 17 source pins and receipt. Primary losses stayed unchanged in eight configurations. All 24 optional checks matched and 40 faulty inputs were rejected.

## 2026-12-20 03:05 Brussels — Publish session evidence and prepare paired scheduling risk (002882-factory-full-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 401,115 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Optional session evidence (5a59868d) verified.

## 2026-12-20 03:09 Brussels — Scheduling accuracy at matched review times (002883-sessionboundaryrisk)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (1.2 seconds of 5 minutes) · 4 exit: ok (0)
- 5 handoff: ok (5a59868d, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 401,122 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Verified runner, 15 source pins and receipt. All four synthetic cases passed. The report withheld 16 unsupported intervals and rejected all 20 faulty inputs.

## 2026-12-20 03:11 Brussels — Publish scheduling uncertainty and shared Tiny preparation (002884-factory-risk-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 401,122 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Scheduling uncertainty evidence (2ba62418) verified.

## 2026-12-20 03:14 Brussels — Shared Tiny records (002885-t24shared)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (1.2 seconds of 5 minutes) · 4 exit: ok (0)
- 5 handoff: ok (2ba62418, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 401,129 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Verified runner, two script pins, prior and current receipts. All 532 synthetic restores matched and all 1,596 faulty stores were rejected.

## 2026-12-20 03:17 Brussels — Publish shared Tiny records and gradient plan (002886-factory-shared-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 401,129 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Shared Tiny evidence (08b4e5ed) verified.

## 2026-12-20 03:20 Brussels — Tiny gradients across capture boundaries (002887-w03seams)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (9.5 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok (08b4e5ed, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 401,136 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Verified runner, two script pins, historical source digests and receipt. Both cases matched ten fields. All four injected faults were detected.

## 2026-12-20 03:26 Brussels — Publish Tiny gradient comparisons and packed query plan (002888-factory-seams-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 401,136 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Tiny gradient evidence (24191cd2) verified.

## 2026-12-20 03:28 Brussels — Previous-answer ownership through packed queries (002889-sessionshiftselect)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (2.6 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok (24191cd2, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 401,143 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Verified runner, two script pins, three historical sources and receipt. All 350 warm and 270 restored reads matched. Both negative controls had the expected wrong reads.

## 2026-12-20 03:31 Brussels — Publish packed query evidence and matched queue score plan (002890-factory-shift-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 401,143 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Packed query evidence (59be49d2) verified.

## 2026-12-20 03:33 Brussels — Matched queue scores (002891-sessionpoolbridge)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (0.9 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok (59be49d2, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 401,150 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Verified runner, 20 script pins and receipt. All 32 eligible predictions and 1,728 transitions matched. The check excluded 32 observations and rejected 120 injected faults.

## 2026-12-20 03:36 Brussels — Publish matched queue evidence and Tiny snapshot plan (002892-factory-pool-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 401,150 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Matched queue evidence (0a7df19e) verified.

## 2026-12-20 03:39 Brussels — Safe replacement of shared Tiny snapshots (002893-t24commit)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (5 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok (0a7df19e, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 401,157 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Verified runner, three script pins and receipt. Six comparisons covered 7,796 interruptions and 600 injected faults. Both sparse windows passed.

## 2026-12-20 03:41 Brussels — Publish Tiny replacement evidence and complete encoder plan (002894-factory-commit-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 401,157 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Tiny recovery evidence (2751be33) verified.

## 2026-12-20 03:45 Brussels — Complete batched scheduling inputs (002895-sessionencoder)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (3.4 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok (2751be33, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 401,164 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Verified runner, 28 pins and receipt. All 98 fields matched across 5,184 masked queries in 72 batches. Eight injected faults were detected.

## 2026-12-20 03:47 Brussels — Publish encoder evidence and shift restoration plan (002896-factory-encoder-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 401,164 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Encoder evidence (c1ae8771) verified.

## 2026-12-20 03:50 Brussels — Previous answers across packed batches (002897-sessionshiftrestore)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (2.9 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok (c1ae8771, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 401,171 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Verified runner, four script pins, five historical sources and receipt. Twelve cuts preserved 1,680 mixer reads and 1,260 layer updates. All 60 faults were detected.

## 2026-12-20 03:54 Brussels — Publish restoration evidence and Tiny recurrence plan (002898-factory-restore-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 401,171 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Restoration evidence (f18dda46) verified.

## 2026-12-20 03:59 Brussels — Tiny recurrence launch arguments (002899-w03abi)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (1.6 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok (f18dda46, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 401,178 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Verified runner, three script pins, prior receipt, four historical sources and two kernel hashes. Both host routes passed 140 simulated calls and rejected 356 invalid cases.

## 2026-12-20 04:02 Brussels — Publish Tiny recurrence evidence and targeted snapshot plan (002900-factory-abi-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 401,178 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Tiny recurrence evidence (b25836cb) verified.

## 2026-12-20 04:05 Brussels — Targeted Tiny snapshot reads (002901-t24lookup)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (1.1 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok (b25836cb, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 401,185 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Verified runner, four script pins and previous receipt. All 3,192 synthetic queries matched full recovery. All 750 faults and 114 evicted points rejected.

## 2026-12-20 04:09 Brussels — Publish Tiny lookup evidence and scheduling update plan (002902-factory-lookup-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 401,185 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Tiny lookup evidence (e6f8f2ab) verified.

## 2026-12-20 04:12 Brussels — Completed answers through scheduling probes (002903-sessionupdates)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (3.9 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok (e6f8f2ab, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 401,192 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Verified runner, 29 pins and receipt. All 98 fields matched on 1,152 synthetic answer rows. The check rejected 28 injected faults.

## 2026-12-20 04:15 Brussels — Publish completed-answer evidence and joint state plan (002904-factory-updates-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 401,192 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Completed-answer evidence (167e5cd2) verified.

## 2026-12-20 04:18 Brussels — Joint scheduling state restoration (002905-sessionstaterestore)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (3.5 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok (167e5cd2, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 401,199 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Verified runner, seven script pins, two earlier receipts and three historical source hashes. All 160 subsequent writes matched. The check rejected 280 injected faults.

## 2026-12-20 04:21 Brussels — Publish joint state evidence and normalization plan (002906-factory-joint-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 401,199 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Joint state evidence (2179fb9c) verified.

## 2026-12-20 04:23 Brussels — Wide Tiny normalization launch arguments (002907-w02abi)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (1.3 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok (2179fb9c, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 401,206 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Verified runner, two script pins, prior receipt and historical source. Both native fallbacks and all 20 simulated wide calls matched. The check rejected 80 injected faults.

## 2026-12-20 04:27 Brussels — Publish wide Tiny evidence and scheduling context plan (002908-factory-wide-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 401,206 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Wide Tiny evidence (231166a2) verified.

## 2026-12-20 04:29 Brussels — Scheduling context admission (002909-sessionpackadmit)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (3.1 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok (231166a2, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 401,213 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Verified wrapper, six scripts, prior receipt and five historical source hashes. Six synthetic packets preserved all 104 mandatory queries and rejected 108 faults.

## 2026-12-20 04:36 Brussels — Publish scheduling context and changed decision checks (002910-factory-pack-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 401,213 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Scheduling context evidence (c4cb1c50) verified.

## 2026-12-20 04:37 Brussels — Accuracy on changed due decisions (002911-sessiondisagree)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (1.1 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok (c4cb1c50, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 401,220 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Verified wrapper, 21 scripts, six synthetic reversals, 27 paired resamples per case, 12 empty-group checks and 24 rejected faults. No real model verdict.

## 2026-12-20 04:42 Brussels — Publish changed due decisions and separate screens (002912-factory-disagree-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 401,220 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Changed decision evidence (b2e91aac) verified.

## 2026-12-20 04:43 Brussels — Separate live and scheduling decisions (002913-sessiondecision)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (0.8 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok (b2e91aac, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 401,227 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Verified wrapper, 26 scripts, 24 synthetic comparisons, 32 holds and 16 rejected faults. No real model verdict.

## 2026-12-20 04:46 Brussels — Publish decision evidence and live gain protocol (002914-factory-decision-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 401,227 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Decision evidence (c951682b) verified.

## 2026-12-20 04:49 Brussels — Live gain retained without the gap (002915-sessionretain)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (0.7 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok (c951682b, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 401,234 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Verified wrapper, 18 scripts, 32 synthetic cases, 16 interpretable fractions, 2,000 paired draws and eight rejected swaps. No model verdict.

## 2026-12-20 04:51 Brussels — Publish live gain and calibration evidence (002916-factory-retain-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 401,234 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Gain and calibration evidence (07ff0bc2) verified.

## 2026-12-20 04:56 Brussels — Live accuracy screen sensitivity (002917-sessionpower)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (7.6 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok (07ff0bc2, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 401,242 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Verified wrapper, three scripts, 18 synthetic cases, 4,096 trials, 2,000 paired draws and three rejected pairing faults. No real model verdict.

## 2026-12-20 04:57 Brussels — Publish sensitivity and source reviews (002918-factory-power-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 401,242 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Sensitivity and source reviews (fa93094a) verified.

## 2026-12-20 05:05 Brussels — Scorer request integrity (002919-sessionrequest)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (0.6 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok (fa93094a, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 401,252 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Verified wrapper, two scripts, historical scorer source, ten markers, two synthetic requests, 12 ordered pairs and 62 rejected faults. No scorer invocation.

## 2026-12-20 05:07 Brussels — Publish scorer request and admission reviews (002920-factory-request-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 401,252 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Scorer request and admission reviews (d5c58b9e) verified.

## 2026-12-20 05:15 Brussels — Mask-safe compressed projection (002921-sessionw8mask)
- verdict: handoff violation corrected with this entry
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (0.6 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: VIOLATION (d5c58b9e omitted the ticket and explicit log and output paths, added to the [track handoff](session-selector/HANDOFF.md#mask-safe-compressed-projection-session-w8-mask)) · 6 pushed: ok (main matches origin/main, 401,262 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Verified wrapper, two script pins and historical writer. Six synthetic arms, 30 rows, 12 pre-mask scale changes and six active row changes. Native parity untested.

## 2026-12-20 05:17 Brussels — Publish mask evidence and revision review (002922-factory-mask-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 401,262 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Mask and source evidence (423504f3) verified.

## 2026-12-20 05:22 Brussels — Common-source grade capture (002923-sessiongradecapture)
- verdict: clean flow, failed test
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (3 seconds of five minutes) · 4 exit: ok (1, explained and stopped)
- 5 handoff: ok (423504f3, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 401,270 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Wrapper, checker and both source digests matched. Mixed indentation stopped compilation before any comparison. STOP retained without a pass receipt. No retry.

## 2026-12-20 05:24 Brussels — Publish grade stop and Tiny scheduling review (002924-factory-grade-stop)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 401,270 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Grade stop and Tiny scheduling review (afe0dd67) verified.

## 2026-12-20 05:30 Brussels — Benchmark membership reconstruction (002925-sessionequalize)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (4.8 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok (afe0dd67, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 401,278 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Verified all three pins and 240 invented mappings across 11 cases and 55 temporal splits. No real membership claim.

## 2026-12-20 05:32 Brussels — Publish benchmark membership and projection review (002926-factory-membership-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 401,278 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Benchmark membership and projection review (a6d014e1) verified.

## 2026-12-20 05:38 Brussels — Session resets and scheduling loss (002927-sessionresetloss)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (0.5 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok (a6d014e1, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 401,286 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Verified wrapper, five source pins and both loss contrasts independently. Nine synthetic pairs, five exclusions, two absent strata and four rejected faults. No real model verdict.

## 2026-12-20 05:39 Brussels — Publish reset attribution and lane isolation (002928-factory-reset-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 401,286 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Reset attribution and scoring lane review (1d028062) verified.

## 2026-12-20 05:44 Brussels — Ascending R discrimination within sessions (002929-sessionranklocal)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (0.8 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok (1d028062, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 401,294 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Verified wrapper, three source pins, exact ranking counts at both clocks, one clock exclusion and ten rejected faults. No real model verdict.

## 2026-12-20 05:46 Brussels — Publish local ranking evidence and calibration protocol (002930-factory-local-rank-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 401,294 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Within-session ranking and calibration protocol (97232a9f) verified.

## 2026-12-20 05:52 Brussels — Calibration around due thresholds (002931-sessioncalmargin)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (0.8 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok (97232a9f, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 401,301 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Verified wrapper, twelve script pins, 320 invented observations per clock, local errors, bin migration and ten rejected faults. No empirical model verdict.

## 2026-12-20 05:53 Brussels — Publish calibration evidence and queue margins (002932-factory-cal-margin-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 401,301 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Calibration evidence and queue stability margins (1a901976) verified.

## 2026-12-20 05:58 Brussels — Queue stability margins (002933-sessionqueuemargin)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (0.6 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok (1a901976, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 401,308 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Verified wrapper, five source pins, 81 invented pools, 30,375 exhaustive comparisons and five rejected faults. No empirical model verdict.

## 2026-12-20 05:59 Brussels — Publish queue stability margins (002934-factory-queue-margin-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 401,308 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Queue stability and next-card evidence (0e03899b) verified.

## 2026-12-20 06:03 Brussels — Evidence for the next-card choice (002935-sessionchoicesupport)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (0.3 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok (0e03899b, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 401,315 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Verified wrapper, two pins, six invented paired choices, three abstentions, 64 patterns of 64 assignments and eleven rejected faults. No policy verdict.

## 2026-12-20 06:04 Brussels — Publish next-card evidence (002936-factory-choice-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 401,315 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Next-card evidence and history sensitivity (413b0d7b) verified.

## 2026-12-20 06:08 Brussels — History-level sensitivity of the scheduling verdict (002937-sessioninfluence)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (0.8 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok (413b0d7b, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 401,322 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Verified wrapper, two pins, six invented histories, four defined AUCs, reversal distances 1/3/1, 81 patterns and ten rejected faults. No model verdict.

## 2026-12-20 06:10 Brussels — Publish history sensitivity and native compatibility (002938-factory-history-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 401,322 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. History sensitivity and native compatibility (e6f50390) verified.

## 2026-12-20 06:19 Brussels — Strict export validator (002939-sessionweightguard)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (0.3 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok (e6f50390, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 401,332 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Verified wrapper, three pins, 12 valid containers, 198 invalid containers or schemas, 12 inherited and 56 session column rejections. No model verdict.

## 2026-12-20 06:21 Brussels — Publish export and storage evidence (002940-factory-export-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 401,337 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Export and storage evidence (a1271981) verified.

## 2026-12-20 06:31 Brussels — Independent export inventory (002941-sessionexportschema)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (9.2 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok (a1271981, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 401,342 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Verified wrapper, five source pins and two clean source revisions. All six masks matched. Small 420 tensors and Tiny 210. Rejected 24 structural faults. No model verdict.

## 2026-12-20 06:32 Brussels — Record export inventory and compatibility evidence (002942-factory-inventory-proof)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 401,347 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Inventory publication (d0d8ea83) verified.

## 2026-12-20 06:40 Brussels — Full export round trip (002943-sessionexporttrip)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (5.1 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok (d0d8ea83, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 401,352 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Independent review confirmed all six pins and the exporter. All twelve synthetic exports matched. Six errors vanished under quantization and four mask substitutions passed the layout check. No real weights used.

## 2026-12-20 06:41 Brussels — Record export result and queue lifecycle plan (002944-factory-export-lifecycle)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, 401,354 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Export and lifecycle publication (b5800bdd) verified.

## 2026-12-20 06:46 Brussels — Anchored queue lifecycle (002945-duelifecycle)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (0.6 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok (b5800bdd, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 401,359 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- All six registered counts, wrapper and three source hashes matched. Synthetic evidence only.

## 2026-12-20 06:48 Brussels — Record anchored queue lifecycle and prepare benchmark cache evidence (002946-factory-lifecycle-cache)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, preceding scan 401,359 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Lifecycle and cache publication (16912340) verified.

## 2026-12-20 06:52 Brussels — Benchmark cache provenance (002947-sessioncachebind)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (5.2 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok (16912340, ticket in queue.log) · 6 pushed: ok (main matches origin/main, 401,366 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Verified wrapper, six source pins and serializer. Three synthetic histories, 15 folds, 60 selected events, 36 stale and 21 invalid cases rejected. No real membership verdict.

## 2026-12-20 06:53 Brussels — Record cache evidence and prepare export binding (002948-factory-cache-export)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, preceding scan 401,366 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Cache and export publication (af2d3947) verified.

## 2026-12-20 06:58 Brussels — Training receipt to export (002949-sessionexportbind)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (5 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok (af2d3947, ticket in queue.log) · 6 pushed: ok (no ahead commits, 401,373 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Verified wrapper, nine pins, both helpers, exporter and schema fingerprints. All six synthetic roles bound. Twelve exports and 48 rejections. Six hidden changes each to active and disabled columns.

## 2026-12-20 06:59 Brussels — Record training receipt to export and reserve eligibility (002950-factory-export-reserve)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, preceding scan 401,373 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Export and reserve publication (c026e36d) verified.

## 2026-12-20 07:07 Brussels — Shown-card recovery after refresh (002951-duepinrecovery)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (0.8 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok (c026e36d, ticket in queue.log) · 6 pushed: ok (no ahead commits or stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Verified wrapper, checker and three build 126 source blobs. All 1,728 invented cases and 1,728 failed-install controls passed. Eighteen conflicting heads required a rebuild.

## 2026-12-20 07:08 Brussels — Record shown-card recovery and prepare wide Tiny arithmetic (002952-factory-pin-arithmetic)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, preceding scan found zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Shown-card recovery and arithmetic publication (b7f6ae2a) verified.

## 2026-12-20 07:12 Brussels — Wide Tiny reduction arithmetic (002953-w02arithmetic)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (0.2 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok (b7f6ae2a, ticket in queue.log) · 6 pushed: ok (no ahead commits, 401,388 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released without timing overlap)
- Verified wrapper, checker and historical source. All twelve altered arithmetic cases were distinguished and all four rounding ties matched. No numerical device or timing claim.

## 2026-12-20 07:13 Brussels — Record wide Tiny arithmetic, session feasibility and cost reviews (002954-factory-arithmetic-tiny)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, preceding scan 401,388 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Tiny arithmetic publication (009cd7c3) verified.

## 2026-12-20 07:21 Brussels — Tiny gap mask proof (002955-tinygapmask)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (2.5 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok (009cd7c3, ticket in queue.log) · 6 pushed: ok (no ahead commits, 401,406 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (cpu-heavy released, non-timing training only)
- Verified wrapper, checker and trainer. Four paired encoder checks passed with twelve rejected faults on invented inputs.

## 2026-12-20 07:22 Brussels — Small without session inputs (002750-sm238)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (685.1 minutes against 674 estimated, 840 reserved) · 4 exit: ok (0)
- 5 handoff: ok (4cd11a46 and queue.log) · 6 pushed: ok (both checkouts and shared scan, 401,406 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (GPU and training-source released)
- Verified both passes, source, seven masked columns, order, continuation, checkpoint and optimizer pins. No evaluation or speed claim.

## 2026-12-20 07:23 Brussels — Record Small control and Tiny mask evidence and advance scoring controls (002957-factory-history-tiny)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, preceding scan 401,406 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Small control and Tiny mask publication (ffd53f9c) verified.

## 2026-12-20 07:32 Brussels — Tiny eight-bit query and restore (002958-tinyf8seams)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (2.5 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok · 6 pushed: ok (401,422 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (CPU claim released, no timing overlap)
- Verified source pins and receipt 51b0e4fa. Three invented streams, 68 writes, 204 queries, 15 restores and 90 rejected changes.

## 2026-12-20 07:33 Brussels — Record Tiny query restore and prepare independent endpoint reader (002959-factory-tiny-state)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, preceding scan 401,422 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Tiny restore publication (3da93a0e) verified.

## 2026-12-20 07:39 Brussels — Tiny endpoint reader (002960-tinygapreceipt)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (1.2 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok · 6 pushed: ok (401,426 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (CPU claim released, no timing overlap)
- Verified all three source pins and receipt 44f9380b. Two invented arms, four passes and 30 rejections.

## 2026-12-20 07:43 Brussels — Tiny endpoint publication (002961-factory-tiny-endpoint)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, preceding scan 401,426 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Tiny endpoint publication (84a21184) verified.

## 2026-12-20 07:44 Brussels — Tiny gap contrasts (002962-tinygapreport)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (0.8 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok · 6 pushed: ok (401,433 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (CPU claim released, no timing overlap)
- Verified wrapper, three source pins and receipt 9f22f6d5. Eight cells, 256 paired draws and 105 rejections.

## 2026-12-20 07:46 Brussels — Tiny controls publication (002963-factory-tiny-controls)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, preceding scan 401,433 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Paired Tiny controls (af5db5b4) verified.

## 2026-12-20 07:50 Brussels — Tiny candidate preflight (002964-tinygappreflight)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (1.1 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok · 6 pushed: ok (401,441 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (CPU claim released, no timing overlap)
- Verified three source pins and receipt 9101a7c2. Both configuration digests matched and four output destinations were absent.

## 2026-12-20 07:51 Brussels — Tiny shift preparation (002965-factory-tiny-shifts)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, preceding scan 401,441 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Tiny preflight publication (e0016b83) verified.

## 2026-12-20 07:55 Brussels — Tiny packed shifts (002966-tinyf8shift)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (5 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok · 6 pushed: ok (401,450 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (CPU claim released, no timing overlap)
- Verified pinned sources and receipt ddec6fcb. The 130 swaps and two forced re-encodings were effective.

## 2026-12-20 07:58 Brussels — Tiny control guard (002967-factory-tiny-guard)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, preceding scan 401,450 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative claim only. Both claims cleared. Tiny control guard publication (bdef1495) verified.

## 2026-12-20 07:59 Brussels — Control ordering correction (002968-factory-guard-order)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, preceding scan 401,450 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Git claim cleared. Ordering correction (b738eca0) verified before first test dispatch.

## 2026-12-20 08:00 Brussels — Tiny control enforcement prototype (002969-tinygapguard)
- verdict: 1 violation
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (2.2 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: VIOLATION (the committed reserve runbook had paths, but the track handoff lacked the reference)
- 6 pushed: ok (401,455 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (CPU claim released, no timing overlap)
- Added the ticket, runbook, log and output to the session selector handoff. Verified seven source pins and receipt e8af30bd. No rerun.

## 2026-12-20 08:01 Brussels — Tiny adapter administration (002970-factory-tiny-adapter)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, preceding scan 401,455 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Both claims cleared. Tiny guard publication (4e525dd2) verified.

## 2026-12-20 08:06 Brussels — Tiny scoring adapter (002971-tinyf8adapter)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (2.9 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok · 6 pushed: ok (401,465 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (CPU claim released, no timing overlap)
- Verified wrapper, three sources, historical codec and receipt ef77023d. Four dummy arms, 272 writes, 272 probes and 24 rejected faults.

## 2026-12-20 08:10 Brussels — Small driver administration (002972-factory-small-driver)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, preceding scan 401,465 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Both claims cleared. Small driver publication (430b8f4a) verified.

## 2026-12-20 08:11 Brussels — Small scheduling driver (002973-smalldriver)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (3.6 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok · 6 pushed: ok (401,469 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (CPU claim released, no timing overlap)
- Verified wrapper, 35 pins and receipt 38f0906c. Four masks, 96 updates, 144 queries, eight pools and 12 induced rank changes.

## 2026-12-20 08:18 Brussels — Session packet administration (002974-factory-session-packet)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (main matches origin/main, preceding scan 401,469 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Both claims cleared. Small driver and protocol publication (5a55975f) verified.

## 2026-12-20 08:20 Brussels — Anchor import administration (002975-factory-anchor-import)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (origin/main includes 940b64e9, preceding scan 401,469 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Both claims cleared. Corrected the circular import and updated both pins before submitting any work.

## 2026-12-20 08:21 Brussels — Tiny control evidence integration (002976-tinygapanchors)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (1.3 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok · 6 pushed: ok (401,477 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (CPU claim released, no timing overlap)
- Verified wrapper, nine pins and receipt c8d0c322. Two synthetic controls, four passes and 22 blocked attempts. No live credit.

## 2026-12-20 08:27 Brussels — Tiny control administration (002977-factory-tiny-clocks)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (origin/main includes 3c2a35c7, preceding scan 401,477 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Both claims cleared. Tiny control evidence and synthetic scheduling driver published.

## 2026-12-20 08:28 Brussels — Tiny scheduling driver (002978-tinyf8driver)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (4 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok · 6 pushed: ok (401,485 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (CPU claim released, no timing overlap)
- Verified wrapper, 35 pins and receipt 23a86877. All 272 writes matched. Six synthetic rank changes and six threshold crossings.

## 2026-12-20 08:31 Brussels — Tiny handover administration (002979-factory-tiny-handover)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (origin/main includes 73041500, preceding scan 401,485 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Both claims cleared. Tiny scheduling result and simulated candidate handoff published.

## 2026-12-20 08:33 Brussels — Tiny candidate handoff (002980-tinygaphandover)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (1.3 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok · 6 pushed: ok (401,492 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (CPU claim released, no timing overlap)
- Verified wrapper, eight pins and receipt 8683b60f. Two simulated orders, 20 invalid states and four duplicate attempts rejected.

## 2026-12-20 08:38 Brussels — Tiny snapshot administration (002981-factory-tiny-snapshot)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (origin/main includes 03c30a39, preceding scan 401,492 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Both claims cleared. Tiny handoff evidence and development split review published.

## 2026-12-20 08:39 Brussels — Tiny snapshot guard administration (002982-factory-snapshot-guard)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (origin/main includes c13e5d69, preceding scan 401,492 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Both claims cleared. Mid-read guard corrected before the first submission.

## 2026-12-20 08:40 Brussels — Shared Tiny control records (002983-tinygapsnapshot)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (1.3 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok · 6 pushed: ok (401,500 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (CPU claim released, no timing overlap)
- Verified wrapper, checker, reader and receipt 6cfc00ff. Two synthetic controls, four passes and 15 rejected faults including three during verification.

## 2026-12-20 08:45 Brussels — Benchmark mapping administration (002984-factory-session-crosswalk)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (origin/main includes 086823dc, preceding scan 401,500 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Both claims cleared. Shared Tiny evidence and synthetic event mapping test published.

## 2026-12-20 08:46 Brussels — Benchmark event crosswalk (002985-sessioncrosswalk)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (5.6 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok · 6 pushed: ok (both branches current, zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (CPU claim released, no timing overlap)
- Verified wrapper, 23 source pins and six receipt counts. Ten injected faults rejected.

## 2026-12-20 08:47 Brussels — Small control inspection administration (002986-factory-master-mask)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (origin/main includes c1c79e70, preceding scan found zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Both claims cleared. Synthetic benchmark crosswalk and completed Small control inspection protocol published.

## 2026-12-20 08:53 Brussels — Small control projection weights (002987-sessionmastermask)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (1.8 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok · 6 pushed: ok (401,517 ignored files, zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (CPU claim released, no timing overlap)
- Verified committed runbook, wrapper, checker and receipt e4ef1f96. Both passes require explicit preset masking.

## 2026-12-20 08:54 Brussels — Card mapping administration (002988-factory-card-map)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (origin/main includes 7fdba3cc, preceding scan 401,517 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Both claims cleared. Small preset weight findings and public card mapping protocol published.

## 2026-12-20 08:58 Brussels — Cross-export card mapping (002989-sessioncardmap)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (2.4 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok · 6 pushed: ok (401,524 ignored files, zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (CPU claim released, no timing overlap)
- Verified committed runbook, wrapper, checker and receipt e607b607. Both directions found 3,724 ambiguous cards. Admission remains blocked.

## 2026-12-20 08:59 Brussels — Masked export administration (002990-factory-mask-derive)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (origin/main includes a1448113, preceding scan 401,524 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Both claims cleared. Aggregate mapping findings and synthetic masked export protocol published.

## 2026-12-20 09:04 Brussels — Masked export provenance (002991-sessionmaskderive)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (6.1 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok · 6 pushed: ok (401,528 ignored files, zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (CPU claim released, no timing overlap)
- Verified committed runbook, wrapper, ten modules, both helpers and receipt e5cc3f19. Eight synthetic containers matched and 48 faults were rejected.

## 2026-12-20 09:05 Brussels — Low-rank cutoff administration (002992-factory-factor-cutoff)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (origin/main includes 68e5c814, preceding scan 401,528 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Both claims cleared. Synthetic masked export findings and cutoff protocol published.

## 2026-12-20 09:09 Brussels — Low-rank cutoff sensitivity (002993-sessionfactorcutoff)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (2.8 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok · 6 pushed: ok (401,538 ignored files, zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (CPU claim released, no timing overlap)
- Verified committed runbook, wrapper, loader, checker and receipt 03ed5faf. Both controls passed. Rank diverged in 17 synthetic cases.

## 2026-12-20 09:10 Brussels — Tiny recurrence preparation (002994-factory-w03-codegen)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a · 5 handoff: n/a
- 6 pushed: ok (origin/main includes d6402d19, preceding scan 401,538 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Both claims cleared. Cutoff rank differences and offline recurrence protocol published.

## 2026-12-20 09:16 Brussels — Tiny recurrence instruction order (002995-w03codegen)
- verdict: clean flow, failed isolation check
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (1.4 seconds of five minutes) · 4 exit: explained (1)
- 5 handoff: ok · 6 pushed: ok (401,543 ignored files, zero stray copies)
- 7 timing docs: n/a · 8 detached: ok · 9 outside work: ok (CPU claim released, no timing overlap)
- A driver module was present after generic forward compilation and disassembly, absent at entry. The precise load point and implicit activity are unknown. No explicit context or kernel launch requested. Preserve STOP and exclude partial outputs. No retry.

## 2026-12-20 09:27 Brussels — Tiny isolation stop publication (002996-factory-offline-stop)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a
- 5 handoff: n/a · 6 pushed: ok (5cd9b4cf, preceding scan 401,543 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Detached administrative record with no worker command. Both Git and ledger claims cleared.

## 2026-12-20 09:30 Brussels — Native routing and compiler limits (002997-factory-route-limits)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a
- 5 handoff: n/a · 6 pushed: ok (afee8649, preceding scan 401,543 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Both administrative claims cleared. No worker command.

## 2026-12-20 11:57 Brussels — Tiny lapse registration (002998-factory-tiny-lapse)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a
- 5 handoff: n/a · 6 pushed: ok (7537eb72, 401,553 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Detached Git claim only. Ticket and claim cleared. No worker command.

## 2026-12-20 12:05 Brussels — Tiny lapse ledger and implementation (002999-sm240, 003000-sm240)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a
- 5 handoff: n/a · 6 pushed: ok (1f0dede8, preceding scan 401,553 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Queue history records two detached edit locks. Both released without a worker command. The three-file implementation is on main. Shared optimization ledgers remain local.

## 2026-12-20 12:06 Brussels — Tiny lapse admission (003001-factory-lapse-admit)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a
- 5 handoff: n/a · 6 pushed: ok (716b5b54, preceding scan 401,553 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Detached Git claim released with no worker command. The Tiny screen has a single future permit.

## 2026-12-20 18:55 Brussels — Small with position and recent lapses (002956-sm238)
- verdict: clean after same-ticket bookkeeping recovery
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (693.0 minutes, 674 estimated, 840 reserved) · 4 exit: ok (0)
- 5 handoff: ok · 6 pushed: ok (401,566 ignored files scanned and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: ok · 9 outside work: ok
- Both passes recorded 22,006 updates. A restricted process view caused an erroneous stale retirement at 11:51 Brussels. The preserved record matched the original wrapper, child, creation time and start. Host verification confirmed both restored claims on the same ticket. No duplicate or timing overlap. Both lanes transferred to Small gap (003002-sm238) at 18:55:35, the same second as exit.

## 2026-12-20 19:03 Brussels — Small history receipt (003003-factory-history-receipt)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a
- 5 handoff: n/a · 6 pushed: ok (630665e4, preceding scan 401,566 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- The administrative lock released Git and ledger without a worker command.

## 2026-12-20 19:04 Brussels — Small history projection weights (003004-sessionhistorymask)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (3.2 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok · 6 pushed: ok (630665e4, 401,574 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: ok · 9 outside work: ok
- Single detached CPU ticket released its claim. No timing overlap. Receipt and source pins matched. Both passes met the session mask expectations. Preset weights still block unmasked export.

## 2026-12-20 19:08 Brussels — Small history projection records (003005-factory-history-mask)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a
- 5 handoff: n/a · 6 pushed: ok (baed23e1, preceding scan 401,574 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative Git and ledger claims released without a worker command.

## 2026-12-20 19:10 Brussels — Tiny lapse paired evidence verifier (003006-sm240receipt)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (1.7 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok · 6 pushed: ok (baed23e1, 401,581 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: ok · 9 outside work: ok
- Single detached CPU ticket released its claim. The three source pins matched. All 18 injected faults were rejected and all three loss guards passed on invented records.

## 2026-12-20 19:14 Brussels — Tiny lapse receipt records (003007-factory-lapse-receipt)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a
- 5 handoff: n/a · 6 pushed: ok (2ffecd60, preceding scan 401,581 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative Git and ledger claims released without a worker command.

## 2026-12-20 19:15 Brussels — Tiny lapse arm identity (003008-sm240identity)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (1.2 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok · 6 pushed: ok (2ffecd60, 401,587 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: ok · 9 outside work: ok
- Single detached CPU ticket released its claim. Both pins matched. Only four intended synthetic patterns and one order passed. All 14 additional faults were rejected.

## 2026-12-20 19:16 Brussels — Tiny lapse identity records (003009-factory-lapse-identity)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a
- 5 handoff: n/a · 6 pushed: ok (429665e6, preceding scan 401,587 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative Git and ledger claims released without a worker command.

## 2026-12-20 19:19 Brussels — Tiny outcome coverage records (003010-factory-lapse-source)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a
- 5 handoff: n/a · 6 pushed: ok (5d92964d, preceding scan 401,587 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative Git and ledger claims released without a worker command.

## 2026-12-20 19:22 Brussels — Tiny lapse outcome coverage (003011-sm240coverage)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (0.9 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok · 6 pushed: ok (5d92964d, 401,595 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: ok · 9 outside work: ok
- Single detached CPU ticket released its claim. Pins and receipt matched. All 16 injected faults were rejected. The equal-count substitution control confirmed a limit on verifying timing membership.

## 2026-12-20 19:25 Brussels — Tiny coverage records (003012-factory-lapse-coverage)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a
- 5 handoff: n/a · 6 pushed: ok (30325eb1, preceding scan 401,595 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative Git and ledger claims released without a worker command.

## 2026-12-20 19:27 Brussels — Tiny lapse checkpoint structure (003013-sm240schema)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (5.2 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok · 6 pushed: ok (30325eb1, 401,602 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: ok · 9 outside work: ok
- Single detached CPU ticket released its claim. Wrapper and three source pins matched. All four synthetic arms passed. Nine faults were rejected. Structure alone cannot detect equal-shaped exchanges.

## 2026-12-20 19:29 Brussels — Tiny schema records (003014-factory-lapse-schema)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a
- 5 handoff: n/a · 6 pushed: ok (5b27f59b, preceding scan 401,602 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative Git and ledger claims released without a worker command.

## 2026-12-20 19:32 Brussels — Tiny lapse loss arithmetic (003015-sm240loss)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (2.0 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok · 6 pushed: ok (5b27f59b, 401,608 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: ok · 9 outside work: ok
- Single detached CPU ticket released its claim. Three pins matched. Rounding changed 44 bin assignments across 240 synthetic observations and one illustrative calibration comparison. No real model verdict.

## 2026-12-20 19:33 Brussels — Tiny synthetic loss publication (003016-factory-lapse-loss)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a
- 5 handoff: n/a · 6 pushed: ok (acc22d2b, preceding scan 401,608 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative Git and ledger claims released without a worker command.

## 2026-12-20 19:36 Brussels — Reserve review publication (003017-factory-reserve-review)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a
- 5 handoff: n/a · 6 pushed: ok (af60e0ca, preceding scan 401,608 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative Git and ledger claims released without a worker command.

## 2026-12-20 21:51 Brussels — Tiny lapse checkpoint verification (003018-sm240bind)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: ok (7.3 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: ok · 6 pushed: ok (main current at 3216d103, 401,613 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: ok · 9 outside work: ok
- Single detached CPU ticket released its claim. Five pins and the receipt matched. Six file faults stopped before loading and the learned-column check caught a relabeled pair. Invented data only.

## 2026-12-20 21:54 Brussels — Tiny checkpoint publication (003019-factory-lapse-bind)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a
- 5 handoff: n/a · 6 pushed: ok (196ba5d6, preceding scan 401,613 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative Git and ledger claims released without a worker command.

## 2026-12-21 00:48 Brussels — Monday plan publication (003020-factory-weekly-dec21)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a
- 5 handoff: n/a · 6 pushed: ok (5ac2ab9c, 401,615 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative Git claim released without a worker command.

## 2026-12-21 01:58 Brussels — Offline scheduling plan (003021-sm241)
- verdict: clean
- 1 lane: n/a · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a
- 5 handoff: n/a · 6 pushed: plan commit 145ff7a6 included in this publication, 401,615 ignored files and zero stray copies
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative Git and ledger claims released. No worker command, experimental ticket or reserve allocation.

## 2026-12-21 02:02 Brussels — Offline plan publication (003022-factory-sm241-plan)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a
- 5 handoff: n/a · 6 pushed: ok (23e6d182, preceding scan 401,615 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative Git claim released without a worker command.

## 2026-12-21 06:17 Brussels — Small gap training (003002-sm238) and projection verification (003024-sessiongapmask)
- verdict: clean
- 1 lane: ok, training and CPU inspection only · 2 quiet: n/a · 3 expected: ok (678.3 GPU minutes against 674 estimated and 840 reserved, 2.3 CPU seconds of five minutes) · 4 exit: ok (both 0)
- 5 handoff: ok, both receipts and the CPU outcome documented in this publication · 6 pushed: ok, both trees current before publication and 401,623 ignored files with zero stray copies
- 7 timing docs: n/a · 8 waiting agent: ok · 9 outside work: ok
- Both training passes matched the control order. GPU and source claims transferred at 06:13:51 to combined Small (003023). CPU verification released its separate claim. No overlap of GPU jobs or timing work.

## 2026-12-21 06:19 Brussels — Small gap publication (003025-factory-gap-result)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a
- 5 handoff: n/a · 6 pushed: ok (507b2778, preceding scan 401,623 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative Git and ledger claims released without a worker command.

## 2026-12-21 06:21 Brussels — Small gap reserve review (003026-factory-gap-review)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a
- 5 handoff: n/a · 6 pushed: ok (1ea5de22, preceding scan 401,623 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- Administrative Git claim released with no worker command.

## 2026-12-21 17:26 Brussels — Small gap and history training (003023-sm238)
- verdict: clean
- 1 lane: ok, accuracy training · 2 quiet: n/a · 3 expected: ok (670.8 GPU minutes against 674 estimated and 840 reserved) · 4 exit: ok (0)
- 5 handoff: ok, [operator handoff](FACTORY_SESSION_RESERVE.md#operator-handoff) names ticket and both output paths · 6 pushed: ok, main current and training revision 5bacb654 on remote branches, 401,639 ignored files and zero stray copies
- 7 timing docs: n/a · 8 waiting agent: ok, detached watchdog · 9 outside work: ok
- The completion receipt (8ee80493) records both passes. The queue released GPU and training-source at 17:24:36 Brussels. No scoring or speed result.

## 2026-12-21 17:28 Brussels — Combined Small projection verification (003028-sessionbothmask)
- verdict: 1 documentation violation at review
- 1 lane: ok, CPU inspection · 2 quiet: n/a · 3 expected: ok (2.3 seconds of five minutes) · 4 exit: ok (0)
- 5 handoff: VIOLATION, the [selector handoff](session-selector/HANDOFF.md) at 1f1ffc71 ends with the gap-only check. Include this ticket and its outputs in the result publication. · 6 pushed: ok, main current and 401,644 ignored files with zero stray copies
- 7 timing docs: n/a · 8 waiting agent: ok, detached · 9 outside work: ok
- The CPU claim released at 17:27:03. Local evidence under `artifacts/factory-page/codex/session-both-mask/` includes `queue.log` and `passed.json` (7508e95d). No scoring or rerun needed.
- Resolved in the result publication. The [checkpoint review](session-selector/HANDOFF.md#small-session-checkpoint-review-sm238-review) now records the ticket, both local evidence paths and the receipt hash.

## 2026-12-21 17:30 Brussels — Small session results publication (003029-factory-small-result)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a
- 5 handoff: n/a · 6 pushed: ok (d7a0404d on origin/main, preceding scan 401,644 ignored files and zero stray copies)
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- The operator released the Git and ledger claims without launching a worker. The publication includes the corrected [selector handoff](session-selector/HANDOFF.md#small-session-checkpoint-review-sm238-review).

## 2026-12-21 17:33 Brussels — Small training priorities review (003030-factory-small-review)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a
- 5 handoff: n/a · 6 pushed: ok, reserve update (d78c00be) on origin/main. The preceding scan (003028) found zero stray copies among 401,644 ignored files.
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- The operator released the Git claim. Only documentation changed and the claim launched no worker.

## 2026-12-21 22:25 Brussels — Tiny training without session inputs (003027-sm239)
- verdict: clean
- 1 lane: ok, accuracy training · 2 quiet: n/a · 3 expected: ok (299.0 GPU minutes against 296 estimated and 380 reserved) · 4 exit: ok (0)
- 5 handoff: ok, [operator handoff](FACTORY_SESSION_RESERVE.md#operator-handoff) names the ticket and both output paths · 6 pushed: ok, main current and training revision 5bacb654 on remote branches, 401,656 ignored files and zero stray copies
- 7 timing docs: n/a · 8 waiting agent: ok, detached watchdog · 9 outside work: ok, concurrent CPU inspection held its own claim
- The queue released GPU and training-source at 22:23:39 Brussels. The completion receipt (02e7a211) matches this ticket. No scoring or speed result.

## 2026-12-21 22:27 Brussels — Tiny control projection verification (003033-tinycontrolmask)
- verdict: 1 violation
- 1 lane: ok, CPU verification · 2 quiet: n/a · 3 expected: ok (2.2 seconds of 5 minutes) · 4 exit: ok (0)
- 5 handoff: VIOLATION, the committed [selector handoff](session-selector/HANDOFF.md#tiny-control-projection-weights-sm239-control-mask) at 55a79089 lacks the ticket and output paths. The local update names the ticket, `queue.log` and `passed.json`. Include it in the pending publication.
- 6 pushed: ok, main current and zero stray copies among 401,664 ignored files · 7 timing docs: n/a · 8 waiting agent: ok, detached launcher · 9 outside work: ok, held cpu-heavy throughout
- The receipt (b9e883d9) matches the log. Both passes require the preset mask.
- Resolved in the result publication. The selector handoff now includes the ticket, both output paths and receipt hash.

## 2026-12-21 22:29 Brussels — Tiny control publication (003032-factory-tiny-control)
- verdict: clean
- 1 lane: ok · 2 quiet: n/a · 3 expected: n/a · 4 exit: n/a
- 5 handoff: n/a · 6 pushed: ok, Tiny control publication (4967d32d) on origin/main. The projection check scan found zero stray copies among 401,664 ignored files.
- 7 timing docs: n/a · 8 waiting agent: n/a · 9 outside work: n/a
- The operator released both Git and ledger claims without launching a worker. The publication includes the corrected [selector handoff](session-selector/HANDOFF.md#tiny-control-projection-weights-sm239-control-mask).

## 2026-12-22 12:57 Brussels — Tiny history scoring (003068-sm239score) and paired readout (003069-sm239read)
- Scoring **clean**. 1 timing ok · 2 quiet ok · 3 106.1 min of 210 estimated and 300 reserved · 4 exit 0 · 5 committed admission and paths (639b70d7) · 6 main and scorer aligned, zero strays · 7 paired result recorded · 8 detached · 9 released.
- Readout **handoff violation corrected**. 1 CPU ok · 2 n/a · 3 55.4 s of 45 min · 4 exit 0 · 5 ticket, receipt and paths added to the [track handoff](session-selector/HANDOFF.md) with the verdict · 6 main aligned, zero strays · 7 n/a · 8 detached · 9 CPU-heavy released after exclusive execution.
- Separate fresh reviews. All 1,446 files matched. [Tiny history](session-selector/TINY-RESULT.md) missed the live gain and calibration criteria. No retry or promotion.

## 2026-12-22 13:00 Brussels — Tiny result publication (003070-factory-tiny-result)
- Verdict **clean**. 1 metadata only · 2–5 n/a · 6 main aligned, zero strays · 7–8 n/a · 9 Git and ledger claims released.
- Verified scope of the Tiny verdict (49593f3e). No compute or launcher change.
