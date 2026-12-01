# Top-down write-back to card and note states (SM189): handoff

Status: DONE 2026-12-01 23:18, read out in `RESULT.md` (verdict GO; arm A reproduced; 525 GPU minutes). Older status line: LAUNCHED Mon 2026-11-30 23:00 hidden via WMI (outer pid 47964), commit `820c149f`; waiting for SM188's launcher to log `SM188 DONE` (expected 13:30-16:00 Tue 12-01). Design pre-registered in `design.md` (idea and code: Logic, Anki RWKV Discord; ported from `Logiquo/anki-rwkv@e3ea08ff`).

## Done

- Worktree `C:/Users/jonat/workspace/wt/sm189`, branch `sm189` (from `origin/main`): design, CPU proofs `check-cpu-sm189.json` (ALL OK), GPU smoke script, report (selftest on SM183's rows: -0.589% [-0.699, -0.484], as SM183), launcher, this file, `users-decisive.json` (SM183's copy).
- Run tree `C:/Users/jonat/workspace/wt/sm189-run`, branch `sm189-run` = `43ed0f07` (on `05c20ad5`): `expertium/model/sm189_writeback.py` (writers, write step, Picard, write-aware REF / T24 codecs, scorer hook), `scripts/sm189_train.py` (Logic's EXP-010 recipe), a 6-line opt-in hook in `scripts/small_model_heldout.py` (`SM189_WRITERS`). Never edit it while this runs.
- Logic's branch is fetched read-only as remote `logiquo` (push URL disabled). Do not run anything from it.

## Tickets (one launcher, owner sm189, purpose prefix `Top-down write-back (SM189): `)

| order | step | expected |
|---|---|---|
| 0 | wait for `SM188 DONE` in `wt/sm188/artifacts/small-model/sm188/gpu/launch-sm188-gpu.log` (or `gpu/GO`) | until ~13:30-16:00 Tue |
| 1 | GPU smoke `sm189_gpu_check.py` (kernel long-T, training memory -> `gpu/max-reviews`, scorer hook on 3 users) | 20-35 min |
| 2 | train `sm189-b-ctl`, `sm189-b-wb` (session base, 5,000 gate users) | 1.5-3.8 h |
| 3 | score b-ctl / b-wb: REF 732 (dump), REF decisive (dump), T24 732 | 2.8-4.7 h |
| 4 | only if steps 1-3 used <= 420 GPU min: train `sm189-a-ctl`, `sm189-a-wb` (release base), score REF / T24 on the 732 set | 3.5-5.3 h |
| 5 | b-wb at K = 4 on 60 users (`gpu/sm189-rows-732-k4.jsonl`), read-out | 0.3 h |

ETA: arm B scored about 23:00 Tue 12-01; **`SM189 DONE` about 04:00 Wed 12-02** (21:00 Tue-10:00 Wed; earlier if arm A is skipped). GPU estimate about 11 h (8.5-14.5), hard stop 20 h.

## Paths and patterns

- Log: `C:/Users/jonat/workspace/wt/sm189/artifacts/small-model/sm189/gpu/launch-sm189-gpu.log` (raw stdout `gpu/launch-sm189-gpu.nohup`; smoke `gpu/smoke.out` + `gpu/check-gpu-sm189.json`; trainers `gpu/train-<name>.out`; scorer `gpu/score.out`; GPU minutes `gpu/gpu-minutes.jsonl`; report `gpu/report.out`).
- Checkpoints: `C:/Users/jonat/workspace/wt/sm189/work/sm189-train/sm189-{b,a}-{ctl,wb}/` (`master.pth`, `writers.pth`, `result.json`); dumps `wt/sm189/work/sm189-dump/{732,decisive}/`. `work/` is NOT git-ignored: never `git add -A`, never commit `work/`, `.pth`, `.npz`.
- Rows: `gpu/sm189-rows-732.jsonl`, `gpu/sm189-rows-decisive.jsonl`, `gpu/sm189-rows-732-k4.jsonl`.
- Patterns: done `SM189 DONE`; stopped or failed `SM189 STOP` (cause on an earlier line starting `STOP:`); `report exit` gives the read-out.
- Alive (PowerShell): `Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*sm189*' } | Select ProcessId, Name`. Queue: `C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py status`.
- Wait without polling (Bash, run_in_background): `until grep -qE 'SM189 (DONE|STOP)' C:/Users/jonat/workspace/wt/sm189/artifacts/small-model/sm189/gpu/launch-sm189-gpu.log; do sleep 300; done; tail -8 C:/Users/jonat/workspace/wt/sm189/artifacts/small-model/sm189/gpu/launch-sm189-gpu.log`
- If SM188 logs `SM188 STOP` and the main session decides not to resume it: `touch C:/Users/jonat/workspace/wt/sm189/artifacts/small-model/sm189/gpu/GO`.
- Stop: `touch C:/Users/jonat/workspace/wt/sm189/artifacts/small-model/sm189/gpu/STOP` (no new ticket starts; a running training finishes its ticket; a queue cancel does not stop the launcher).
- Resume after a stop or a machine restart (finished trainings `result.json` status complete, `gpu/smoke-ok`, scored users are kept; an interrupted training restarts from scratch; remove `gpu/STOP` first; check that no sm189 process is alive):
  `$si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0}; Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='"C:\Program Files\Git\usr\bin\bash.exe" -c "export PATH=/usr/bin:/mingw64/bin:$PATH; bash C:/Users/jonat/workspace/wt/sm189/artifacts/small-model/sm189/launch-sm189-gpu.sh >> C:/Users/jonat/workspace/wt/sm189/artifacts/small-model/sm189/gpu/launch-sm189-gpu.nohup 2>&1"'; ProcessStartupInformation=$si}`
  (Without the `>> ... 2>&1` redirect the hidden bash hangs before its first line.)
- If the smoke fails: read `gpu/check-gpu-sm189.json` and `C:/Users/jonat/workspace/wt/sm189/work/sm189-gpu-check/*.log`; a source fix goes into the run tree as a new commit, then `RUN_COMMIT` in the launcher (or `RUN_COMMIT_OVERRIDE`), rerun the CPU proofs (`sm189_check.py cpu`), commit, resume.

## Read-out steps (fresh agent, Sonnet, medium effort; after `SM189 DONE` or `SM189 STOP`)

1. `git -C C:/Users/jonat/workspace/wt/sm189 fetch` (merge `origin/sm189` if it moved). On a STOP, read the `STOP:` line and the tail of the matching `gpu/*.out`; fix nothing in source; report to the main session.
2. The `report exit` line gives exit 0 (decided) or 2 (pending) and the verdict lines. Tables: `sm189-result.json`, `sm189-result.md`. By hand: `cd C:/Users/jonat/workspace/wt/sm189/artifacts/small-model/sm189 && OMP_NUM_THREADS=2 C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe -X utf8 sm189_report.py report` (a few minutes; `--no-dumps` skips the gap bins and AUC). If pending: read `sets.b.<key>.rule_users` / `nonfinite_users`; for missing users rerun the launcher once (resume command) and report.
3. Write `RESULT.md` from `sm189-result.json`: the question (design.md); the rules in plain sentences; the arm B verdict and, per set and format, the instant change vs its matched control with CI and both LogLosses; arm A ("reproduced" or not) next to Logic's -0.106% / -0.113%; T24 vs REF (format cost of control and writers); report-only: 128+ answers, gap bins (gap 4096+ next to Logic's -0.19%), within-user AUC, the K = 4 residual; training reviews/s, minutes, peak memory of each model (`training`), GPU minutes; cost: +85,136 parameters (+46.0%), +0 B per card and note. Every model as "plain name (ID)", e.g. six-layer Tiny Instant-Only with session inputs (SM183); "%" never "points"; full plain sentences; credit "suggested by Logic (Anki RWKV Discord)"; never name the outside research's author.
4. Update the status at the top of this file. Commit with `git add -f`: `RESULT.md`, `HANDOFF.md`, `sm189-result.json`, `sm189-result.md`, `gpu/check-gpu-sm189.json`, `gpu/max-reviews`, `gpu/smoke-ok`, `gpu/sm189-rows-*.jsonl`, `gpu/users-k4.json`, `gpu/gpu-minutes.jsonl`, `gpu/launch-sm189-gpu.log`, `gpu/launch-sm189-gpu.nohup`, `gpu/smoke.out`, `gpu/train-*.out`, `gpu/score.out` (if < 20 MB, else its last 2,000 lines), `gpu/report.out`, and each `work/sm189-train/*/result.json` copied to `gpu/train-<name>-result.json`. Never `work/`, `data/`, `.npz`, `.pth`, `quiet.json`, `.claude/`, `docs/GPU_OPTIMIZATIONS_LOG.md`. Identity `git -c user.name="Jonathan Schoreels" -c user.email="jonathan.schoreels@gmail.com" commit`, message ending with a blank line and `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`; `git fetch` + merge `origin/sm189` right before the push; push `sm189`. No force-push, no hook bypass.
5. Do NOT edit `pages/` or `docs/decisions/` (the main session does that). Report: the verdict, per set and format the change with CI, arm A, the long-history bins, the K = 4 residual, training speed, GPU hours, the commit. If GO: the next steps are the fork's writer step (Rust, with the T24 rule) and its single-thread timing, and the SM190 candidate (design.md "Follow-up").
