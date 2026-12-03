# One extra continued-training pass on the next-family candidates (SM197): handoff

Status: DONE 2026-12-03 10:09 (SM197 DONE, report exit 0, all four arms GO; read-out in RESULT.md). Earlier status: RUNNING. Launched Thu 2026-12-03 06:24 hidden via WMI (outer pid 40872), commit `5d666d87`, run tree `wt/sm195-run` = `7b7a86c7` (read-only, SM195's; no `wt/sm197-run`). Part 1 (CPU, committed rows) is done: `RESULT-part1.md`, `part1-result.json`. Design and rule pre-registered in `design.md` before any Part 2 score. The GPU smoke PASSED 06:25 (1.4 min, `gpu/check-gpu-sm197.json`): S1 peaks on gate user 6810 are 5,725 MiB (Small Instant-Only control at 40,960 reviews) and 6,571 MiB (Tiny two-head control at 81,920, so `gpu/max-reviews-tth` = 81920); S2 the run tree reproduces the committed starting rows exactly (difference 0.0 on both heads) for Small Instant-Only (SM185) REF, Tiny two-head (SM183) REF and Tiny two-head (SM183) T24 (SM186's rows). `train sm197-sio-ctl` started 06:25. (The launcher's `smoke:` log line shows the queue's exit line instead of the smoke's JSON; cosmetic.)

## Part 1 in one line

Extra pass vs own start, instant: Small two-head with session inputs (SM185) -0.167% [-0.206, -0.133] (732 REF), -0.155% [-0.197, -0.123] (decisive REF), -0.165% (F6), curve not worse; six-layer Tiny Instant-Only with session inputs (SM183) -0.151% (732 REF and T24; decisive start never scored); release six-layer Tiny Instant-Only (SM130) -0.001% / +0.001% (no gain). All like-for-like. Gate met, Part 2 launched.

## Tickets (one launcher, owner sm197, purpose prefix `One extra pass on the next-family candidates (SM197): `)

| order | step | expected |
|---|---|---|
| 1 | GPU smoke `sm197_gpu_check.py` (S1 training memory of both controls on gate user 6810 -> `gpu/max-reviews-tth`; S2 scorer reproduces SM185 / SM183 / SM186 committed starting rows) | 15 min |
| 2 | train `sm197-sio-ctl`: Small Instant-Only with session inputs (SM185) + one pass, `--loss instant`, 40,960 reviews | 80 |
| 3 | score `sio-ctl` 732 REF / decisive REF / 732 F6, and the start `start-sm185-io` at 732 F6 | 95 |
| 4 | train `sm197-tth-ctl`: six-layer Tiny two-head with session inputs (SM183) + one pass, `--loss both`, 81,920 reviews (smoke may choose 40,960) | 60 |
| 5 | score `tth-ctl` 732 REF / decisive REF / 732 T24 | 55 |
| 6 | score the start `start-sm183-io` (six-layer Tiny Instant-Only with session inputs (SM183)) on the decisive users, REF | 22 |
| 7 | read-out `sm197_report.py report`, `SM197 DONE` | 2 |

Expected minutes add up to 327; measured speeds suggest about 4.2-4.8 h. Budget `BUDGET_TOTAL=480` (8 h hard stop): no ticket starts if its expected minutes would cross it; a budget stop after `sio` still runs the read-out. **ETA `SM197 DONE` about 10:30-11:30 Thu 12-03.**

## Paths and patterns

- Log: `C:/Users/jonat/workspace/wt/sm197/artifacts/small-model/sm197/gpu/launch-sm197-gpu.log` (raw stdout `gpu/launch-sm197-gpu.nohup`; smoke `gpu/smoke.out` + `gpu/check-gpu-sm197.json`; trainers `gpu/train-<name>.out`, results copied to `gpu/train-<name>-result.json`; scorer `gpu/score.out`; GPU minutes `gpu/gpu-minutes.jsonl`; report `gpu/report.out`).
- Checkpoints: `C:/Users/jonat/workspace/wt/sm197/work/sm197-train/sm197-{sio,tth}-ctl/` (`master.pth`, `result.json`). `work/` is NOT git-ignored: never `git add -A`, never commit `work/`, `.pth`, `.npz`.
- Rows: `gpu/sm197-rows-732.jsonl`, `gpu/sm197-rows-decisive.jsonl` (labels `sio-ctl/…`, `start-sm185-io/…`, `tth-ctl/…`, `start-sm183-io/…`).
- Patterns: done `SM197 DONE`; stopped or failed `SM197 STOP` (cause on an earlier line starting `STOP:`); `report exit` gives the read-out.
- Alive (PowerShell): `Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*sm197*' } | Select ProcessId, Name`. Queue: `C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py status`.
- Wait without polling, matching only NEW lines (Bash, run_in_background):
  `L=C:/Users/jonat/workspace/wt/sm197/artifacts/small-model/sm197/gpu/launch-sm197-gpu.log; n=$(wc -l < $L); until tail -n +$((n+1)) $L | grep -qE 'SM197 (DONE|STOP)'; do sleep 300; done; tail -8 $L`
- Stop: `touch C:/Users/jonat/workspace/wt/sm197/artifacts/small-model/sm197/gpu/STOP` (no new ticket starts; a running training finishes its ticket; a queue cancel does not stop the launcher).
- Resume after a stop or a machine restart (complete trainings, `gpu/smoke-ok`, `gpu/max-reviews-tth` and scored users are kept; an interrupted training restarts from scratch; remove `gpu/STOP` first; check that no sm197 process is alive):
  `$si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0}; Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='"C:\Program Files\Git\usr\bin\bash.exe" -c "export PATH=/usr/bin:/mingw64/bin:$PATH; bash C:/Users/jonat/workspace/wt/sm197/artifacts/small-model/sm197/launch-sm197-gpu.sh >> C:/Users/jonat/workspace/wt/sm197/artifacts/small-model/sm197/gpu/launch-sm197-gpu.nohup 2>&1"'; ProcessStartupInformation=$si}`
  (Without the `>> ... 2>&1` redirect the hidden bash hangs before its first line.) The GPU minutes already used count against the budget on a resume.
- If the smoke fails: read `gpu/check-gpu-sm197.json` and `C:/Users/jonat/workspace/wt/sm197/work/sm197-gpu-check/*.log`; report to the main session (no source fix in `wt/sm195-run`; a fix needs a new run tree `wt/sm197-run`).

## Read-out steps (fresh agent, Sonnet, medium effort; after `SM197 DONE` or `SM197 STOP`)

1. `git -C C:/Users/jonat/workspace/wt/sm197 fetch` (merge `origin/sm197` if it moved). On a STOP, read the `STOP:` line and the tail of the matching `gpu/*.out`; fix nothing in source; report to the main session.
2. The `report exit` line gives exit 0 (decided) or 2 (pending) and the verdict lines. Tables: `sm197-result.json`, `sm197-result.md`. By hand: `cd C:/Users/jonat/workspace/wt/sm197/artifacts/small-model/sm197 && OMP_NUM_THREADS=2 C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe -X utf8 sm197_report.py report`. If pending: read `arms.<arm>.sets.<set>.rule_users` / `nonfinite_any`; for missing users rerun the launcher once (resume command) and report.
3. Write `RESULT.md` from `sm197-result.json` and `RESULT-part1.md`: the question; the rule in plain sentences (free in the app, GPU cost per release, bar 0.05%; instant at most -0.05% with the CI upper bound below 0 on the 732 set and the decisive users at REF, kept at the shipped format F6 (Small) / T24 (Tiny); two-head curve not worse = CI upper bound at most +0.05% on both REF sets); per arm the verdict and, per set and format, BOTH heads' change vs the starting model with CI and both LogLosses; the post hoc lines (Small two-head with session inputs (SM185) + SM195's pass; six-layer Tiny Instant-Only with session inputs (SM183) + SM189's pass, now with its decisive users); the release Tiny (SM130) null result and what it says (the gain is tied to the session-input models, likely under-trained by one cool-down; the gate users are a subset of the cool-down users, so no new data); training reviews/s, minutes, peak memory and GPU minutes per ticket; the Big cost estimate from design.md (about 4.5-5 GPU hours per Big model). Every model as "plain name (ID)"; "%" never "points"; full plain sentences.
4. Update the status at the top of this file. Commit with `git add -f`: `RESULT.md`, `HANDOFF.md`, `sm197-result.json`, `sm197-result.md`, `gpu/check-gpu-sm197.json`, `gpu/max-reviews-tth`, `gpu/smoke-ok`, `gpu/sm197-rows-*.jsonl`, `gpu/gpu-minutes.jsonl`, `gpu/launch-sm197-gpu.log`, `gpu/launch-sm197-gpu.nohup`, `gpu/smoke.out`, `gpu/train-*.out`, `gpu/train-*-result.json`, `gpu/score.out` (if < 20 MB, else its last 2,000 lines), `gpu/report.out`. Never `work/`, `data/`, `.npz`, `.pth`, `quiet.json`, `.claude/`, `docs/GPU_OPTIMIZATIONS_LOG.md`. Identity `git -c user.name="Jonathan Schoreels" -c user.email="jonathan.schoreels@gmail.com" commit`, message ending with a blank line and `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`; `git fetch` + merge `origin/sm197` right before the push; push `sm197`. No force-push, no hook bypass.
5. Do NOT edit `pages/` or `docs/decisions/` (the main session does that). Report: each arm's verdict with both heads per set and format, the post hoc lines, training speed, GPU hours, the commit. Next steps to name: if GO, fold one extra pass (or a longer cool-down for the session inputs) into the next family's recipe for every session-input model; Big two-head (SM187) and Big Instant-Only (SM188) would need about 4.5-5 GPU hours each.
