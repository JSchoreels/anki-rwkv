# ID-leak audit (SM192): handoff

Status: LAUNCHED Wed 2026-12-02 10:08:51 hidden via WMI (outer pid 28904), launcher commit `59bc682c` on branch `sm192`, waiting for SM191 since 10:08:51; the launcher first WAITS for the seed-noise check (SM191) to log `SM191 DONE` or `SM191 STOP` (polled every 5 minutes; SM191 expected about 11:40, range 11:15-13:00), then runs its GPU tickets. Scoring only, existing checkpoint, no training. Design, CPU audit answers and the pre-registered rule in `design.md` (written before any GPU score). CPU proofs `check-cpu-sm192.json` ALL OK (10:02).

## Done

- Worktree `C:/Users/jonat/workspace/wt/sm192`, branch `sm192` (from `origin/main` `732312f9`). Files: `design.md` (Part 1 audit with file:line answers, Part 2 design, rule), `sm192_codes.py` (wrapper: imports the scorer of the run tree unchanged and replaces the 68 random input columns: `SM192_CODES=train|redraw|all|torch`), `sm192_check.py` -> `check-cpu-sm192.json`, `sm192_gpu_smoke.py`, `sm192_report.py`, `launch-sm192-gpu.sh`, `users-train-765.json` (copy of SM187's `users-decisive-big.json`, sha256 `d57b43f1...`).
- Model: six-layer Tiny Instant-Only with session inputs (SM183), retrained by the write-back screen's control recipe (SM189 `b-ctl`), checkpoint `wt/sm189/work/sm189-train/sm189-b-ctl/master.pth` (sha256 `e0816e5a...`, read-only). Run tree `wt/sm189-run` at `37b5561b`, read-only (SM191 uses it too: never edit it).

## Tickets (one launcher, owner sm192, purpose prefix `ID-leak audit (SM192): `)

| order | step | expected GPU minutes |
|---|---|---|
| 0 | wait for `SM191 DONE` / `SM191 STOP` | 0 |
| 1 | GPU smoke `sm192_gpu_smoke.py` (S1 wrapper `torch` codes = SM189 b-ctl rows within 1.5e-6 on 3 users; S2 `train` / `redraw` rows finite and different) | 5 |
| 2-3 | training users (765) with T = training codes, then I = ID codes redrawn | 2 x 14 |
| 4-5 | 732 set (723) with T, then I | 2 x 13 |
| 6 | training users with N = the stock scorer's normal codes | 13 |
| 7-8 | report only: A = ID codes and day baselines redrawn, training users then 732 set (first to be dropped by the budget) | 14 + 13 |
| 9 | read-out `sm192_report.py report` | CPU, about 1 min |

Each scoring step has up to 3 passes (cap 0.8, then 0.92 for users that ran out of memory). GPU estimate about 1.4 h, hard stop 2.5 h (`BUDGET_TOTAL` 150). **ETA `SM192 DONE` about 13:15 Wed 12-02 (12:45-14:45)**, depending on when SM191 ends.

## Paths and patterns

- Log: `C:/Users/jonat/workspace/wt/sm192/artifacts/small-model/sm192/gpu/launch-sm192-gpu.log` (raw stdout `gpu/launch-sm192-gpu.nohup`; smoke `gpu/smoke.out` + `gpu/check-gpu-sm192.json`; scorer `gpu/score.out`; GPU minutes `gpu/gpu-minutes.jsonl`; report `gpu/report.out`).
- Rows: `gpu/sm192-rows-732.jsonl` (tags `b-ctl-T`, `b-ctl-I`, `b-ctl-A`), `gpu/sm192-rows-train.jsonl` (`b-ctl-T`, `b-ctl-I`, `b-ctl-N`, `b-ctl-A`); the 732 set with normal codes is SM189's `wt/sm189/artifacts/small-model/sm189/gpu/sm189-rows-732.jsonl` (`b-ctl`, read-only).
- Patterns: done `SM192 DONE`; stopped or failed `SM192 STOP` (cause on an earlier line starting `STOP:`); `report exit` gives the verdict line.
- Alive (PowerShell): `Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*sm192*' } | Select ProcessId, Name`. Queue: `C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py status`.
- Wait without polling, matching only NEW lines (Bash, run_in_background):
  `LOG=C:/Users/jonat/workspace/wt/sm192/artifacts/small-model/sm192/gpu/launch-sm192-gpu.log; N=$(wc -l < $LOG); until tail -n +$((N+1)) $LOG | grep -qE 'SM192 (DONE|STOP)'; do sleep 300; done; tail -8 $LOG`
- Stop: `touch C:/Users/jonat/workspace/wt/sm192/artifacts/small-model/sm192/gpu/STOP` (no new ticket starts, also while waiting for SM191; a running scoring ticket finishes; a queue cancel does not stop the launcher). The launcher checks the quiet window (`wt/sm189-run/artifacts/small-model/sm135/sm135_block.py`) before every ticket.
- Resume after a stop or a machine restart (scored users are kept; `gpu/smoke-ok` skips the smoke; remove `gpu/STOP` first; check that no sm192 process is alive):
  `$si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0}; Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='"C:\Program Files\Git\usr\bin\bash.exe" -c "export PATH=/usr/bin:/mingw64/bin:$PATH; bash C:/Users/jonat/workspace/wt/sm192/artifacts/small-model/sm192/launch-sm192-gpu.sh >> C:/Users/jonat/workspace/wt/sm192/artifacts/small-model/sm192/gpu/launch-sm192-gpu.nohup 2>&1"'; ProcessStartupInformation=$si}`
  (Without the `>> ... 2>&1` redirect the hidden bash hangs before its first line.)
- If a fix is needed: never in the run tree `wt/sm189-run`; wrapper, launcher or report fixes go to branch `sm192` (commit before resuming: the launcher refuses uncommitted edits of its files).

## Read-out steps (fresh agent, Sonnet, medium effort; after `SM192 DONE` or `SM192 STOP`)

1. `git -C C:/Users/jonat/workspace/wt/sm192 fetch` (merge `origin/sm192` if it moved). On a STOP, read the `STOP:` line and the tail of `gpu/smoke.out` or `gpu/score.out`; fix nothing in source; report to the main session.
2. The `report exit` line gives exit 0 (decided) or 2 (pending) and the verdict. Tables: `sm192-result.json`, `sm192-result.md`. By hand: `cd C:/Users/jonat/workspace/wt/sm192/artifacts/small-model/sm192 && OMP_NUM_THREADS=2 C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe -X utf8 sm192_report.py report`. If pending: read `comparisons` -> `users` / `nonfinite_users`; for missing users rerun the launcher once (resume command) and report.
3. Write `RESULT.md` from `sm192-result.json` and `design.md`: the user's question; the Part 1 answers in short (the IDs enter as routing keys and as random codes; the base lineage fed the same hashed codes for about 27 passes, so memorisation was possible in principle; scoring uses other codes; the published sets are held out, with the documented caveats); the rule in plain sentences; the verdict with D (I versus T) and its 95% CI; one table: set x comparison (I-vs-T, A-vs-T, N-vs-T) with users, both LogLosses, change and 95% CI; the three D values; report only: the generalisation gap (T and N), the by-prior-answers table, GPU minutes. If MEMORISATION: the next step of `design.md` (training arm redrawing codes every epoch, about 5 GPU hours) as a proposal only. Name the model "six-layer Tiny Instant-Only with session inputs (SM183), retrained by the write-back screen's control recipe (SM189)"; every other model as "plain name (ID)"; "%" never "points"; full plain sentences; never name the outside research's author.
4. Update the status at the top of this file. Commit with `git add -f`: `RESULT.md`, `HANDOFF.md`, `sm192-result.json`, `sm192-result.md`, `gpu/check-gpu-sm192.json`, `gpu/smoke-ok`, `gpu/sm192-rows-*.jsonl`, `gpu/gpu-minutes.jsonl`, `gpu/launch-sm192-gpu.log`, `gpu/launch-sm192-gpu.nohup`, `gpu/smoke.out`, `gpu/score.out` (if < 20 MB, else its last 2,000 lines), `gpu/report.out`. Never `work/`, `data/`, `.npz`, `.pth`, `quiet.json`, `.claude/`, `docs/GPU_OPTIMIZATIONS_LOG.md`. Identity `git -c user.name="Jonathan Schoreels" -c user.email="jonathan.schoreels@gmail.com" commit`, message ending with a blank line and `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`; `git fetch` + merge `origin/sm192` right before the push; push `sm192`. No force-push, no hook bypass.
5. Do NOT edit `pages/` or `docs/decisions/` (the main session does that). Report: the verdict, D with its CI, the held-out change alone (does the model depend on specific code values), the A and N context, the generalisation gap, the side finding of `design.md` point 5g (deleted cards' notes share one note stream in the scorer, int32 overflow, about 17% of reviews), GPU minutes, the commit.
