# Top-down write-back on Small (SM195): handoff

Status: DONE 2026-12-03 03:30, read out in RESULT.md: no go (instant -0.019%, curve -0.005%; report PENDING by one user, 719 of 720 on the 732 set). Earlier status: RUNNING. Launched Wed 2026-12-02 20:41 hidden via WMI (outer pid 30516), commit `da846294`, run tree `wt/sm195-run` = `7b7a86c7`. The first launch (20:35, pid 9520) stopped at the smoke on one curve row 2e-6 off at the zero gate (tolerance 1.5e-6); the REF tolerance became 3e-6 per user / 1.5e-6 mean (design.md note, `gpu/check-gpu-sm195-first.json`). The rerun smoke PASSED 20:45 (`gpu/check-gpu-sm195.json`): cap 40,960 reviews, write-back peak 6,813 MiB on the longest user (7,626 MiB over 40 users), 38,962 / 16,671 reviews/s control / write-back over 40 users, scorer zero gate within 2e-6 (REF) and 2.4e-5 (F6), SM185's rows reproduced exactly. `train sm195-th-ctl` started 20:45 (queue ticket 002058). Design and rules pre-registered in `design.md` before any score (idea and writer code: suggested by Logic, Anki RWKV Discord; SM189's port).

## Done

- Worktree `C:/Users/jonat/workspace/wt/sm195`, branch `sm195` (from `origin/main`): `design.md`, CPU proofs `check-cpu-sm195.json` (ALL OK, 199 s), GPU smoke `sm195_gpu_check.py`, report `sm195_report.py` (selftest on SM185's two-head rows: -0.549% instant, -0.034% curve, as SM185), launcher `launch-sm195-gpu.sh`, `users-decisive.json` (SM185's / SM189's copy), this file.
- Run tree `C:/Users/jonat/workspace/wt/sm195-run`, branch `sm195-run` = `7b7a86c7` (SM189's `37b5561b` + `scripts/sm195_train.py`). Never edit it while this runs. `wt/sm189-run` is untouched.

## Arms

- **th (decides):** Small two-head with session inputs (SM185) (`sm185-th-ses-p2`) + write-back (`sm195-th-wb`) vs its matched control (`sm195-th-ctl`), both trained with SM189's matched continued-training recipe (5,000 gate users, seed 2025, stock two-head loss, no teacher, 40,960 reviews per user), writers reading after user:2.
- **io:** Small Instant-Only with session inputs (SM185) + write-back vs its matched control. The launcher starts it only if the GPU minutes used + 420 fit in 600, so tonight it will log `arm io skipped` (expected): it is a follow-up.

## Tickets (one launcher, owner sm195, purpose prefix `Top-down write-back on Small (SM195): `)

| order | step | expected |
|---|---|---|
| 1 | GPU smoke `sm195_gpu_check.py` (kernel, memory -> `gpu/max-reviews`, speed, scorer hook both heads, SM185 rows reproduced) | 10-15 min |
| 2 | train `sm195-th-ctl` | 70-85 min |
| 3 | train `sm195-th-wb` | 155-175 min |
| 4 | score th-ctl / th-wb: REF 732 (dump), REF decisive (dump), F6 732 | 3-3.5 h |
| 5 | io arm only if the budget allows (expected: skipped) | - |
| 6 | read-out `sm195_report.py report`, `SM195 DONE` | 5 min |

ETA: control trained about 21:55, write-back about 00:40, **`SM195 DONE` about 04:00-05:30 Thu 12-03** (GPU about 7-8.5 h; hard stop 600 GPU minutes, no ticket starts if its expected minutes would cross it).

## Paths and patterns

- Log: `C:/Users/jonat/workspace/wt/sm195/artifacts/small-model/sm195/gpu/launch-sm195-gpu.log` (raw stdout `gpu/launch-sm195-gpu.nohup`; smoke `gpu/smoke.out` + `gpu/check-gpu-sm195.json`; trainers `gpu/train-<name>.out`; scorer `gpu/score.out`; GPU minutes `gpu/gpu-minutes.jsonl`; report `gpu/report.out`).
- Checkpoints: `C:/Users/jonat/workspace/wt/sm195/work/sm195-train/sm195-th-{ctl,wb}/` (`master.pth`, `writers.pth`, `result.json`); dumps `wt/sm195/work/sm195-dump/{732,decisive}/`. `work/` is NOT git-ignored: never `git add -A`, never commit `work/`, `.pth`, `.npz`.
- Rows: `gpu/sm195-rows-732.jsonl`, `gpu/sm195-rows-decisive.jsonl` (labels `th-ctl/…`, `th-wb/…`).
- Patterns: done `SM195 DONE`; stopped or failed `SM195 STOP` (cause on an earlier line starting `STOP:`); `report exit` gives the read-out.
- Alive (PowerShell): `Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*sm195*' } | Select ProcessId, Name`. Queue: `C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py status`.
- Wait without polling, matching only NEW lines (Bash, run_in_background):
  `L=C:/Users/jonat/workspace/wt/sm195/artifacts/small-model/sm195/gpu/launch-sm195-gpu.log; n=$(wc -l < $L); until tail -n +$((n+1)) $L | grep -qE 'SM195 (DONE|STOP)'; do sleep 300; done; tail -8 $L`
- Stop: `touch C:/Users/jonat/workspace/wt/sm195/artifacts/small-model/sm195/gpu/STOP` (no new ticket starts; a running training finishes its ticket; a queue cancel does not stop the launcher).
- Resume after a stop or a machine restart (complete trainings, `gpu/smoke-ok`, `gpu/max-reviews` and scored users are kept; an interrupted training restarts from scratch; remove `gpu/STOP` first; check that no sm195 process is alive):
  `$si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0}; Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='"C:\Program Files\Git\usr\bin\bash.exe" -c "export PATH=/usr/bin:/mingw64/bin:$PATH; bash C:/Users/jonat/workspace/wt/sm195/artifacts/small-model/sm195/launch-sm195-gpu.sh >> C:/Users/jonat/workspace/wt/sm195/artifacts/small-model/sm195/gpu/launch-sm195-gpu.nohup 2>&1"'; ProcessStartupInformation=$si}`
  (Without the `>> ... 2>&1` redirect the hidden bash hangs before its first line.) For the Instant-Only follow-up only: put `ARMS=io ` before `bash C:/…/launch-sm195-gpu.sh` inside the `-c` string (its budget counts from the minutes already used: raise `BUDGET_TOTAL=1100` with the main session's OK).
- If the smoke fails: read `gpu/check-gpu-sm195.json` and `C:/Users/jonat/workspace/wt/sm195/work/sm195-gpu-check/*.log`; a source fix goes into the run tree as a new commit, then `RUN_COMMIT` in the launcher (or `RUN_COMMIT_OVERRIDE`), rerun the CPU proofs (`sm195_check.py cpu`), commit, resume.

## Read-out steps (fresh agent, Sonnet, medium effort; after `SM195 DONE` or `SM195 STOP`)

1. `git -C C:/Users/jonat/workspace/wt/sm195 fetch` (merge `origin/sm195` if it moved). On a STOP, read the `STOP:` line and the tail of the matching `gpu/*.out`; fix nothing in source; report to the main session.
2. The `report exit` line gives exit 0 (decided) or 2 (pending) and the verdict lines. Tables: `sm195-result.json`, `sm195-result.md`. By hand: `cd C:/Users/jonat/workspace/wt/sm195/artifacts/small-model/sm195 && OMP_NUM_THREADS=2 C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe -X utf8 sm195_report.py report` (`--no-dumps` skips the gap bins and AUC). If pending: read `sets.th.<key>.rule_users` / `nonfinite_users`; for missing users rerun the launcher once (resume command) and report.
3. Write `RESULT.md` from `sm195-result.json`: the question (design.md); the rules in plain sentences (costed change, bar 0.05%; instant passes at <= -0.05% with the CI upper bound below 0 on both REF sets and kept at F6; curve labels "curve helps" / "curve not worse" (CI upper bound <= +0.05%) / "curve worse"; GO needs the curve not worse); the two-head verdict and curve label; per set and format, BOTH heads' change vs the matched control with CI and both LogLosses; F6 vs REF (format cost of both models); report-only: gap bins per head (gap 4096+ next to SM189's Tiny -0.154%), 128+ answers, within-user AUC; next to SM189's Tiny result (-0.090% instant on the six-layer Tiny Instant-Only with session inputs (SM183)); training reviews/s, minutes, peak memory of both models (`training`) and the scoring minutes of each ticket (`gpu/gpu-minutes.jsonl`), GPU minutes in all; the cost: +85,136 parameters (+25.6% of Small's 332,279), +0 B per card and note, +83,968 multiply-adds per update row; that the Instant-Only arm was skipped for budget (a follow-up). Every model as "plain name (ID)", e.g. Small two-head with session inputs (SM185); "%" never "points"; full plain sentences; credit "suggested by Logic (Anki RWKV Discord)"; never name the outside research's author.
4. Update the status at the top of this file. Commit with `git add -f`: `RESULT.md`, `HANDOFF.md`, `sm195-result.json`, `sm195-result.md`, `gpu/check-gpu-sm195.json`, `gpu/max-reviews`, `gpu/smoke-ok`, `gpu/sm195-rows-*.jsonl`, `gpu/gpu-minutes.jsonl`, `gpu/launch-sm195-gpu.log`, `gpu/launch-sm195-gpu.nohup`, `gpu/smoke.out`, `gpu/train-*.out`, `gpu/score.out` (if < 20 MB, else its last 2,000 lines), `gpu/report.out`, and each `work/sm195-train/*/result.json` copied to `gpu/train-<name>-result.json`. Never `work/`, `data/`, `.npz`, `.pth`, `quiet.json`, `.claude/`, `docs/GPU_OPTIMIZATIONS_LOG.md`. Identity `git -c user.name="Jonathan Schoreels" -c user.email="jonathan.schoreels@gmail.com" commit`, message ending with a blank line and `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`; `git fetch` + merge `origin/sm195` right before the push; push `sm195`. No force-push, no hook bypass.
5. Do NOT edit `pages/` or `docs/decisions/` (the main session does that). Report: the verdict and curve label, per set and format both heads' change with CI, the gap bins, training speed, GPU hours, the commit. Next steps to name: if GO, the Instant-Only arm (`ARMS=io`), a Picard K = 4 check on 60 users, and folding the writers into the next family's cool-down; the fork's writer step for Small.
