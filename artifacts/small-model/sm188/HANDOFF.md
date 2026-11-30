# Big Instant-Only cool-down with session inputs (SM188): handoff

Status: LAUNCHED Mon 2026-11-30 20:56 hidden via WMI (outer pid 65040), commit `65b5b17c`. It waited for SM187's launcher to end (21:32), the smoke ticket passed (21:32, 12.6 s), and G0 (retraining SM99's epoch 1 to 100 users with a bit-for-bit check) has run since 21:32. Watch the log line `G0 control reproduction:`.

## Done

- Worktree `C:/Users/jonat/workspace/wt/sm188`, branch `sm188` from `sm187` (`2c15a517`, SM187's decisive-set fix). Design pre-registered in `design.md` before any GPU ticket.
- Training tree `C:/Users/jonat/workspace/wt/sm179-run` reused unedited (`cd220759`, clean). New folders there (git-ignored; never commit them): `artifacts/small-model/sm188-big-ses-e1` (SM99's epoch 1 from the show-time big model (SM91s2) with 6 zero columns at input 24), `sm188-big-ctlcheck` (SM99's epoch 1 unchanged, flag unset, for G0). The launcher prepares `sm188-big-ses-e2` from `sm188-big-ses-e1`'s master when epoch 1 ends. `sm188_prepare.py pair`: ok.
- Scorer tree `C:/Users/jonat/workspace/wt/sm187-run` = `05c20ad5` (SM187's scorer + `HELDOUT_EXTRA_LABEL_DB`). Decisive labels: `C:/Users/jonat/workspace/wt/sm187/work/label-db-decisive-big` (built by SM187's `sm187_labels.py`; never commit `work/`).
- CPU proofs `check-cpu-sm188.json`: ALL OK (K1, K2, K3 pass, trees clean). Report selftest (SM185's Instant-Only rows relabelled): ok.

## Control choice

The show-time instant-only big model (SM99) is the control if G0 passes (`check-ctl-sm188.json`; log line `G0 control reproduction: pass|fail`). If it fails, the launcher does not stop: the matched control arm `sm188-big-ctl-e1` then `-e2` (flag unset) runs after the session arm (pre-approved), if the GPU minutes used + 900 fit in `BUDGET_TOTAL` = 1800; otherwise `SM188 STOP` with the budget cause, and the main session decides. The report picks the control automatically.

## Tickets (one launcher, owner sm188, purpose prefix `Big Instant-Only cool-down with session inputs (SM188): `)

| order | step | expected |
|---|---|---|
| 0 | wait for SM187's launcher to end (`wt/sm187/artifacts/small-model/sm187/gpu/launcher-end`) | SM187's decisive-set scoring, about 45 min |
| 1 | trainer smoke `sm188-big-ses-e1` | 1-10 min |
| 2 | G0: train `sm188-big-ctlcheck` to 100 users, snapshot stop, `sm188_check.py ctl` | 10-25 min |
| 3 | train `sm188-big-ses-e1` (5,001 users, 370.3M reviews), prepare + pair `sm188-big-ses-e2`, train it | 2 x ~420-450 min |
| 3b | only if G0 failed: `sm188-big-ctl-e1`, `-e2` | 2 x ~450 min |
| 4 | score the control (`sm99-big-inst-release`, or `sm188-big-ctl` = ctl-e2) and `sm188-big-ses` (= ses-e2) on the 732 set, then on the Big decisive users (dumps; cap 0.8, retries 0.92), then one no-dump pass for users that ran out of memory (merged only if the check user matches exactly) | ~1.2 h |
| 5 | read-out (`sm188_report.py report`), then `SM188 DONE` | 1 min CPU |

ETA (G0 passing): G0 started 21:32, epoch 1 ends about 05:00 Tue 12-01, epoch 2 about 12:10, **`SM188 DONE` about 13:30 Tue 12-01** (11:00-16:00 depending on the epoch speed and other tickets). If G0 fails: about 03:30 Wed 12-02. GPU estimate: about 15.5 hours (about 29.5 with the control arm).

## Paths and patterns

- Log: `C:/Users/jonat/workspace/wt/sm188/artifacts/small-model/sm188/gpu/launch-sm188-gpu.log` (raw stdout `gpu/launch-sm188-gpu.nohup`; trainers `gpu/train-<folder>.out`; scorer `gpu/score.out`; smoke `gpu/smoke.out`; GPU minutes `gpu/gpu-minutes.jsonl`; report `gpu/report.out`).
- Rows: `gpu/sm188-rows-732.jsonl`, `gpu/sm188-rows-decisive.jsonl` (no-dump passes: `gpu/sm188-rows-<set>-long.jsonl`, merged into the main files). Dumps: `C:/Users/jonat/workspace/wt/sm188/work/sm188-dump/{732,decisive}/` (never committed; `work/` is NOT git-ignored, so never `git add -A`).
- Patterns: done `SM188 DONE`; stopped or failed `SM188 STOP` (cause on an earlier line starting `STOP:`); `G0 control reproduction:` gives the control choice; `report exit` gives the read-out.
- Alive (PowerShell): `Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*sm188*' } | Select ProcessId, Name`. Queue: `C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py status`.
- Wait without polling (Bash, run_in_background): `until grep -qE 'SM188 (DONE|STOP)' C:/Users/jonat/workspace/wt/sm188/artifacts/small-model/sm188/gpu/launch-sm188-gpu.log; do sleep 300; done; tail -6 C:/Users/jonat/workspace/wt/sm188/artifacts/small-model/sm188/gpu/launch-sm188-gpu.log`
- Stop: `touch C:/Users/jonat/workspace/wt/sm188/artifacts/small-model/sm188/gpu/STOP` (a running training snapshots at the next user boundary and exits; no new ticket starts). A queue cancel does not stop the launcher: touch STOP first.
- Resume after a stop or a machine restart (finished folders, snapshots every 50 users, scored users, `gpu/smoke-*-ok`, `gpu/g0-done` are kept; remove `gpu/STOP` first; check that no sm188 process is alive):
  `$si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0}; Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='"C:\Program Files\Git\usr\bin\bash.exe" -c "export PATH=/usr/bin:/mingw64/bin:$PATH; bash C:/Users/jonat/workspace/wt/sm188/artifacts/small-model/sm188/launch-sm188-gpu.sh >> C:/Users/jonat/workspace/wt/sm188/artifacts/small-model/sm188/gpu/launch-sm188-gpu.nohup 2>&1"'; ProcessStartupInformation=$si}`
  (Without the `>> ... 2>&1` redirect the hidden bash hangs before its first line.)
- Never edit `scripts/`, `rwkv/`, `expertium/` of `wt/sm179-run` or `wt/sm187-run` while this runs (SourceWatch stops the training; the launcher refuses dirty trees). Do not move or clean `wt/sm99`, `wt/sm91s2`, `wt/sm186-run`, `wt/sm187` (its `work/label-db-decisive-big` and `check-labels-*.json` are read), `wt/best-rescore-run` (integrity rows).

## Read-out steps (fresh agent, Sonnet, medium effort; after `SM188 DONE` or `SM188 STOP`)

1. `git -C C:/Users/jonat/workspace/wt/sm188 fetch` (merge `origin/sm188` if it moved). On a STOP, read the `STOP:` line and the tail of the matching `gpu/*.out`; fix nothing in source while unsure; report to the main session.
2. The `report exit` line in the log gives exit 0 (decided) or 2 (pending) and the verdict line. Tables: `sm188-result.json`, `sm188-result.md`. By hand: `cd C:/Users/jonat/workspace/wt/sm188/artifacts/small-model/sm188 && OMP_NUM_THREADS=2 C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe -X utf8 sm188_report.py report` (about a minute; `--no-auc` skips the dumps). If pending: read `chains.big.sets.<set>.integrity`, `rule_users`, `nonfinite_users`; the `(<set>, long users)` log lines say which users the no-dump pass added; for other missing users rerun the launcher once (resume command) and report.
3. Write `RESULT.md` from `sm188-result.json`: the question; the control choice (G0 result, `check-ctl-sm188.json`); the rules (design.md "Rules", plain sentences; the curve head is not trained, so the curve change is reported only); the verdict and per set the change vs the control with CI on both heads, the control's LogLoss; the gain next to Big two-head (SM187) and Small Instant-Only (SM185: -0.619% / -0.595% instant); answer-count buckets (report only); the AUC table (report only, not part of the rule); reviews/s, minutes and peak memory of both epochs vs SM99's (epoch 1: 545 min at 11,334 reviews/s, peak 11,060 MiB allocated / 13,020 MiB reserved; epoch 2 resumed once), GPU minutes from `gpu/gpu-minutes.jsonl`. Every model as "plain name (ID)", e.g. the show-time instant-only big model (SM99); "%" never "points"; full plain sentences; never name the outside research's author.
4. Update the status at the top of this file. Commit with `git add -f`: `RESULT.md`, `HANDOFF.md`, `sm188-result.json`, `sm188-result.md`, `check-ctl-sm188.json`, `gpu/sm188-rows-*.jsonl`, `gpu/users-*-long-*.json`, `gpu/smoke-*-ok`, `gpu/g0-done`, `gpu/gpu-minutes.jsonl`, `gpu/launch-sm188-gpu.log`, `gpu/launch-sm188-gpu.nohup`, `gpu/score.out` (if < 20 MB, else its last 2,000 lines), `gpu/smoke.out`, `gpu/train-*.out` (if < 20 MB), `gpu/report.out`. Never `work/`, `data/`, `.npz`, `.pth`, the run-tree folders, `quiet.json`, `.claude/`, `docs/GPU_OPTIMIZATIONS_LOG.md`. Identity `git -c user.name="Jonathan Schoreels" -c user.email="jonathan.schoreels@gmail.com" commit`, message ending with a blank line and `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`; `git fetch` + merge `origin/sm188` right before the push; push `sm188`. No force-push, no hook bypass.
5. Do NOT edit `pages/` or `docs/decisions/` (the main session does that). Report: the verdict, per set and head the change with CI, AUC (secondary), the control choice, reviews/s of the epochs, GPU hours, the commit.
