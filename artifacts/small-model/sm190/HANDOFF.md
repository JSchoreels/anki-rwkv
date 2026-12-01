# Five-layer Tiny with write-back (SM190): handoff

Status: LAUNCHED Tue 2026-12-01 23:36 hidden via WMI (outer pid 4332), commit `aa8affd3`, run tree `sm190-run` = `9ed021a8`. GPU smoke PASSED 23:38 (95 s, queue ticket 001976): G2 five-layer write-back training at 81,920 reviews peaked at 7,664 MiB (SM189 six-layer: 7,757), G3 five-layer = six-layer with deck:1 zeroed on 3 users with difference 0.0 at REF, REF + writers and T24 + writers, writers live (3.6e-3). Training `sm190-b5-wb` started 23:38 (ticket 001977), 65,915 reviews/s in phase A at 100 users (SM189's six-layer writer arm: 58,843). Design pre-registered in `design.md` (write-back idea and code: Logic, Anki RWKV Discord; the deck:1 cut was also their suggestion).

## Done

- Worktree `C:/Users/jonat/workspace/wt/sm190`, branch `sm190` (from `origin/main` `02ae4458`): `design.md` (question, cost table, pre-registered rule and its relation to the Tiny budgets), CPU proofs `check-cpu-sm190.json` (ALL OK: cut, five layers = six layers with deck:1 zeroed bitwise incl. gradients and the write-back path, writers wiring and causality, scorer REF with and without writers, trainer smoke), GPU smoke script, report (`verify` = SM189 reuse identity; selftest on SM189's rows gives its -0.090% / -0.079% / -0.058%), launcher, this file, `users-decisive.json` (SM189's copy, same sha256).
- Run tree `C:/Users/jonat/workspace/wt/sm190-run`, branch `sm190-run` = `9ed021a8` = SM189's `37b5561b` + the trainer's `--arch` / `--drop` (only `scripts/sm189_train.py` changed). Never edit it while this runs.
- Reused read-only (never edit): SM189's rows `wt/sm189/artifacts/small-model/sm189/gpu/sm189-rows-{732,decisive}.jsonl`, dumps `wt/sm189/work/sm189-dump/`, checkpoints `wt/sm189/work/sm189-train/`.

## Tickets (one launcher, owner sm190, purpose prefix `Five-layer Tiny with write-back (SM190): `)

| order | step | expected GPU minutes |
|---|---|---|
| 1 | GPU smoke `sm190_gpu_check.py` (five-layer write-back training at 81,920 reviews on user 6810; scorer five-layer = six-layer with deck:1 zeroed on 3 users, REF / REF + writers / T24 + writers) | 10-20 |
| 2 | train `sm190-b5-wb` (five-layer + writers, session base) | 80-90 |
| 3 | score b5-wb: REF 732 (dump), REF decisive (dump), T24 732 | 90-100 |
| 4 | train `sm190-b5-ctl` (five-layer, no writers, session base), score the same three | 80-90 |
| 5 | arm B read-out without dumps (log line `arm B read-out`) | CPU |
| 6 | only if steps 1-4 used <= 330 GPU min: train `sm190-a5-wb` (release base), score REF / T24 on the 732 set; then only if <= 480 min: `sm190-a5-ctl`, same scorings | 160-230 |
| 7 | read-out `sm190_report.py report` (with dumps) | CPU, 10-15 |

ETA: arm B read-out about 04:30 Wed 12-02; **`SM190 DONE` about 08:30 Wed 12-02 (07:00-10:00)**. GPU estimate about 8.5 h, hard stop 11 h (`BUDGET_TOTAL` 660).

## Paths and patterns

- Log: `C:/Users/jonat/workspace/wt/sm190/artifacts/small-model/sm190/gpu/launch-sm190-gpu.log` (raw stdout `gpu/launch-sm190-gpu.nohup`; reuse check `gpu/verify.out`; smoke `gpu/smoke.out` + `gpu/check-gpu-sm190.json` + `C:/Users/jonat/workspace/wt/sm190/work/sm190-gpu-check/*.log`; trainers `gpu/train-<name>.out`; scorer `gpu/score.out`; GPU minutes `gpu/gpu-minutes.jsonl`; reports `gpu/report-b.out`, `gpu/report.out`).
- Checkpoints: `C:/Users/jonat/workspace/wt/sm190/work/sm190-train/sm190-{b5,a5}-{wb,ctl}/` (`master.pth`, `writers.pth`, `result.json`); dumps `wt/sm190/work/sm190-dump/{732,decisive}/`. `work/` is NOT git-ignored in this worktree: never `git add -A`, never commit `work/`, `.pth`, `.npz`.
- Rows: `gpu/sm190-rows-732.jsonl`, `gpu/sm190-rows-decisive.jsonl` (tags `b5-wb`, `b5-ctl`, `a5-wb`, `a5-ctl`).
- Patterns: done `SM190 DONE`; stopped or failed `SM190 STOP` (cause on an earlier line starting `STOP:`); `report exit` gives the read-out.
- Alive (PowerShell): `Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*sm190*' } | Select ProcessId, Name`. Queue: `C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py status`.
- Wait without polling, matching only NEW lines (Bash, run_in_background):
  `LOG=C:/Users/jonat/workspace/wt/sm190/artifacts/small-model/sm190/gpu/launch-sm190-gpu.log; N=$(wc -l < $LOG); until tail -n +$((N+1)) $LOG | grep -qE 'SM190 (DONE|STOP)'; do sleep 300; done; tail -8 $LOG`
- Stop: `touch C:/Users/jonat/workspace/wt/sm190/artifacts/small-model/sm190/gpu/STOP` (no new ticket starts; a running training finishes its ticket; a queue cancel does not stop the launcher). The launcher checks the quiet/break window (`sm135_block.py`) before every ticket.
- Resume after a stop or a machine restart (finished trainings with `result.json` status complete, `gpu/smoke-ok` and scored users are kept; an interrupted training restarts from scratch; remove `gpu/STOP` first; check that no sm190 process is alive):
  `$si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0}; Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='"C:\Program Files\Git\usr\bin\bash.exe" -c "export PATH=/usr/bin:/mingw64/bin:$PATH; bash C:/Users/jonat/workspace/wt/sm190/artifacts/small-model/sm190/launch-sm190-gpu.sh >> C:/Users/jonat/workspace/wt/sm190/artifacts/small-model/sm190/gpu/launch-sm190-gpu.nohup 2>&1"'; ProcessStartupInformation=$si}`
  (Without the `>> ... 2>&1` redirect the hidden bash hangs before its first line.)
- If a source fix is needed: new commit in `wt/sm190-run` only while no SM190 ticket runs, then `RUN_COMMIT` in the launcher (or `RUN_COMMIT_OVERRIDE`), rerun `sm190_check.py cpu` (note: `sm190_report.py verify` requires the run tree to differ from `37b5561b` only in `scripts/sm189_train.py`), commit, resume.

## Read-out steps (fresh agent, Sonnet, medium effort; after `SM190 DONE` or `SM190 STOP`)

1. `git -C C:/Users/jonat/workspace/wt/sm190 fetch` (merge `origin/sm190` if it moved). On a STOP, read the `STOP:` line and the tail of the matching `gpu/*.out`; fix nothing in source; report to the main session.
2. The `report exit` line gives exit 0 (decided) or 2 (pending) and the three verdict lines. Tables: `sm190-result.json`, `sm190-result.md`. By hand: `cd C:/Users/jonat/workspace/wt/sm190/artifacts/small-model/sm190 && OMP_NUM_THREADS=2 C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe -X utf8 sm190_report.py report` (a few minutes; `--no-dumps` skips the gap bins and AUC). If pending: read `comparisons` -> `rule_users` / `nonfinite_users` and `reuse.problems`; for missing users rerun the launcher once (resume command) and report.
3. Write `RESULT.md` from `sm190-result.json`: the question (design.md); the cost table (design.md "Cost"); the rule in plain sentences and how it relates to the Tiny budgets (design.md); the verdict and, per set and format, five-layer + writers vs the six-layer control with CI and both LogLosses; then vs six-layer + writers (the price of the cut with writers), five-layer without writers vs the six-layer control ("five-layer without writers enough" flag), the writers' gain on five layers (b5-wb vs b5-ctl, next to SM189's -0.090% on six layers), arm A if it ran; report-only: 128+ answers, gap bins, within-user AUC; training reviews/s, minutes, peak memory; GPU minutes. Every model as "plain name (ID)", e.g. "five-layer Tiny Instant-Only with session inputs and write-back (SM190)", "six-layer Tiny Instant-Only with session inputs (SM183)"; "%" never "points"; full plain sentences; credit "suggested by Logic (Anki RWKV Discord)"; never name the outside research's author.
4. Update the status at the top of this file. Commit with `git add -f`: `RESULT.md`, `HANDOFF.md`, `sm190-result.json`, `sm190-result.md`, `gpu/check-gpu-sm190.json`, `gpu/max-reviews`, `gpu/smoke-ok`, `gpu/sm190-rows-*.jsonl`, `gpu/gpu-minutes.jsonl`, `gpu/launch-sm190-gpu.log`, `gpu/launch-sm190-gpu.nohup`, `gpu/verify.out`, `gpu/smoke.out`, `gpu/train-*.out`, `gpu/score.out` (if < 20 MB, else its last 2,000 lines), `gpu/report-b.out`, `gpu/report.out`, and each `work/sm190-train/*/result.json` copied to `gpu/train-<name>-result.json`. Never `work/`, `data/`, `.npz`, `.pth`, `quiet.json`, `.claude/`, `docs/GPU_OPTIMIZATIONS_LOG.md`. Identity `git -c user.name="Jonathan Schoreels" -c user.email="jonathan.schoreels@gmail.com" commit`, message ending with a blank line and `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`; `git fetch` + merge `origin/sm190` right before the push; push `sm190`. No force-push, no hook bypass.
5. Do NOT edit `pages/` or `docs/decisions/` (the main session does that). Report: the verdict, the three primary read-outs with CI, the price vs six-layer + writers, the "five-layer without writers enough" flag, arm A, training speed, GPU hours, the commit.
