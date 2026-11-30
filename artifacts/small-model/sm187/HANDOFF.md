# Big cool-down with session inputs (SM187): handoff

Status: RUNNING. Launched Mon 2026-11-30 10:49 hidden via WMI (outer pid 56260), commit `64ecf10c`. Smoke ticket 001904 passed (10:49, 12 s). **G0 PASSED** 10:57 (ticket 001905: `sm187-big-ctlcheck` matched SM91s2's epoch at its 100-user snapshot bit for bit: 504 master tensors, 1,467 optimizer tensors, all 438 updates; `check-ctl-sm187.json`), so the show-time big model (SM91s2) is the control and no control arm runs. Session-arm epoch `sm187-big-ses` started 10:57 as ticket 001906 (about 12-15k reviews/s at the start).

## Done

- Worktree `C:/Users/jonat/workspace/wt/sm187`, branch `sm187` from `origin/sm185` (`9753daa5`). Design pre-registered in `design.md` before any GPU ticket.
- Scorer tree `C:/Users/jonat/workspace/wt/sm187-run`, branch `sm187-run` = `3709e917` (pushed): `sm186-run` (`2bf73744`) plus one line in `rwkv/model/srs_model.py` (`card_features_dim = 92 + DIMS`), so the `fork::` scorer path loads the Big model with the six session inputs. Flag unset = the model as before (proof K3a).
- Training tree `C:/Users/jonat/workspace/wt/sm179-run` reused unedited (`cd220759`, clean). New folders there (git-ignored; never commit them): `artifacts/small-model/sm187-big-ses` (the session arm: the show-time big model (SM91s2)'s epoch from the leak-free big model (SM72) with 6 zero columns at input 24) and `sm187-big-ctlcheck` (SM91s2's epoch unchanged, flag unset, for G0). `sm187_prepare.py pair`: ok.
- CPU proofs `check-cpu-sm187.json`: ALL OK (K1 5,001 training users + 723 + 765 aligned, finite, no inversions; K2a flag off training tree = `wt/sm91s2` bitwise over 9 updates; K2b flag on step-0 loss equal (relative difference 0), width 98, extra gradients non-zero; K3 scorer: flag unset = `sm186-run` exactly, zero columns = identical predictions, random columns change predictions by up to 0.06). Report selftest on SM185's two-head rows relabelled reproduces SM185's four changes exactly.
- Evaluation sets: the 732 set (723 fit users) and the **Big decisive users** `users-decisive-big.json` (765 users of the 2,225 pool outside the 732 pool, ids < 5000). SM185's decisive users (ids >= 5000) are all training users of the Big models, so they cannot be used here (design.md "Evaluation sets").

## Control choice

The show-time big model (SM91s2) is the control if G0 passes: `sm187-big-ctlcheck` is trained to its 100-user snapshot and compared bit for bit with SM91s2's epoch (`check-ctl-sm187.json`). The log line `G0 control reproduction: pass|fail` says which. **If it fails, the launcher does not stop:** the matched control arm `sm187-big-ctl` (same epoch, same tree, flag unset) runs after the session arm (pre-approved by the main session), and the report picks it as the control automatically.

## Tickets (one launcher, owner sm187, purpose prefix `Big cool-down with session inputs (SM187): `)

| order | step | expected |
|---|---|---|
| 1 | trainer smoke `sm187-big-ses` | 1-10 min |
| 2 | G0: train `sm187-big-ctlcheck` to 100 users, snapshot stop, `sm187_check.py ctl` | 15-25 min |
| 3 | train `sm187-big-ses` (the whole epoch, 5,001 users, 370.3M reviews) | ~575 min |
| 3b | only if G0 failed: prepare + train `sm187-big-ctl` | ~575 min |
| 4 | score the control (`sm91s2-big-release`, or `sm187-big-ctl`) and `sm187-big-ses` on the 732 set, then on the Big decisive users (with dumps; cap 0.8, retries 0.92) | ~4 x 65 min |
| 5 | read-out (`sm187_report.py report`), then `SM187 DONE` | 1 min CPU |

ETA (G0 passed, no control arm): the epoch ends about 20:30 Mon 11-30 (SM91s2: 542 min of training), scoring about 20:30 -> 00:50, **`SM187 DONE` about 01:00 Tue 12-01** (00:00-03:00), later if other tickets interleave. GPU so far 8.2 min; total about 14 GPU hours.

## Paths and patterns

- Log: `C:/Users/jonat/workspace/wt/sm187/artifacts/small-model/sm187/gpu/launch-sm187-gpu.log` (raw stdout `gpu/launch-sm187-gpu.nohup`; trainers `gpu/train-<folder>.out`; scorer `gpu/score.out`; smoke `gpu/smoke.out`; GPU minutes `gpu/gpu-minutes.jsonl`; report `gpu/report.out`).
- Rows: `gpu/sm187-rows-732.jsonl`, `gpu/sm187-rows-decisive.jsonl`. Dumps: `C:/Users/jonat/workspace/wt/sm187/work/sm187-dump/{732,decisive}/` (never committed; `work/` is NOT git-ignored, so never `git add -A`).
- Patterns: done `SM187 DONE`; stopped or failed `SM187 STOP` (cause on an earlier line starting `STOP:`); `G0 control reproduction:` gives the control choice; `report exit` gives the read-out.
- Alive (PowerShell): `Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*sm187*' } | Select ProcessId, Name`. Queue: `C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py status`.
- Wait without polling (Bash, run_in_background): `until grep -qE 'SM187 (DONE|STOP)' C:/Users/jonat/workspace/wt/sm187/artifacts/small-model/sm187/gpu/launch-sm187-gpu.log; do sleep 300; done; tail -6 C:/Users/jonat/workspace/wt/sm187/artifacts/small-model/sm187/gpu/launch-sm187-gpu.log`
- Stop: `touch C:/Users/jonat/workspace/wt/sm187/artifacts/small-model/sm187/gpu/STOP` (a running training snapshots at the next user boundary and exits; no new ticket starts). A queue cancel does not stop the launcher: touch STOP first.
- Resume after a stop or a machine restart (finished folders, snapshots every 50 users, scored users, `gpu/smoke-*-ok`, `gpu/g0-done` are kept; remove `gpu/STOP` first; check that no sm187 process is alive):
  `$si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0}; Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='"C:\Program Files\Git\usr\bin\bash.exe" -c "export PATH=/usr/bin:/mingw64/bin:$PATH; bash C:/Users/jonat/workspace/wt/sm187/artifacts/small-model/sm187/launch-sm187-gpu.sh >> C:/Users/jonat/workspace/wt/sm187/artifacts/small-model/sm187/gpu/launch-sm187-gpu.nohup 2>&1"'; ProcessStartupInformation=$si}`
  (Without the `>> ... 2>&1` redirect the hidden bash hangs before its first line.)
- Never edit `scripts/`, `rwkv/`, `expertium/` of `wt/sm179-run` or `wt/sm187-run` while this runs (SourceWatch stops the training; the launcher refuses dirty trees). Do not move or clean `wt/sm91s2`, `wt/sm72`, `wt/sm72s`, `wt/sm164`, `wt/sm185`, `wt/sm186-run` (read by this run).

## Read-out steps (fresh agent, Sonnet, medium effort; after `SM187 DONE` or `SM187 STOP`)

1. `git -C C:/Users/jonat/workspace/wt/sm187 fetch` (merge `origin/sm187` if it moved). On a STOP, read the `STOP:` line and the tail of the matching `gpu/*.out`; fix nothing in source while unsure; report to the main session.
2. The `report exit` line in the log gives exit 0 (decided) or 2 (pending) and the verdict line. Tables: `sm187-result.json`, `sm187-result.md`. By hand: `cd C:/Users/jonat/workspace/wt/sm187/artifacts/small-model/sm187 && OMP_NUM_THREADS=2 C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe -X utf8 sm187_report.py report` (about a minute; `--no-auc` skips the dumps). If pending: read `chains.big.sets.<set>.integrity`, `rule_users`, `nonfinite_users`; for missing users rerun the launcher once (resume command) and report.
3. Write `RESULT.md` from `sm187-result.json`: the question; the control choice (G0 result, `check-ctl-sm187.json`); why the decisive users differ from SM185's; the rules (design.md "Rules", plain sentences); the verdict and per set the change vs the control with CI on both heads, the control's LogLoss; the gain vs Small two-head (SM185: -0.549% / -0.535% instant) and six-layer Tiny two-head (SM183: -0.499% / -0.474%); answer-count buckets (report only); the AUC table (report only, not part of the rule); reviews/s, minutes and peak memory of the epoch vs SM91s2's (542.0 min at 11,387 reviews/s, peak 11,063 MiB allocated / 13,020 MiB reserved), GPU minutes from `gpu/gpu-minutes.jsonl`. Every model as "plain name (ID)", e.g. the show-time big model (SM91s2); "%" never "points"; full plain sentences; never name the outside research's author.
4. Update the status at the top of this file. Commit with `git add -f`: `RESULT.md`, `HANDOFF.md`, `sm187-result.json`, `sm187-result.md`, `check-ctl-sm187.json`, `gpu/sm187-rows-*.jsonl`, `gpu/smoke-*-ok`, `gpu/g0-done`, `gpu/gpu-minutes.jsonl`, `gpu/launch-sm187-gpu.log`, `gpu/launch-sm187-gpu.nohup`, `gpu/score.out`, `gpu/smoke.out`, `gpu/train-*.out` (if < 20 MB), `gpu/report.out`. Never `work/`, `data/`, `.npz`, `.pth`, the run-tree folders, `quiet.json`, `.claude/`. Identity `git -c user.name="Jonathan Schoreels" -c user.email="jonathan.schoreels@gmail.com" commit`, message ending with a blank line and `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`; `git fetch` + merge `origin/sm187` right before the push; push `sm187`. No force-push, no hook bypass.
5. Do NOT edit `pages/` (the main session does that). Report: the verdict, per set and head the change with CI, AUC (secondary), the control choice, reviews/s of the epoch(s), GPU hours, the commit.
