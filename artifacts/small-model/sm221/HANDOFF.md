# Recall-only cool-down for the Tiny Instant-Only (SM221): handoff

Design and pre-registered rule: `design.md` (this folder). Branch `sm221` (worktree `C:/Users/jonat/workspace/wt/sm221`),
cool-down run tree `sm221-run` (`C:/Users/jonat/workspace/wt/sm221-run`, commit 5bacb654, pushed).

## Running job

- **Launched:** Sat 12-12 11:04 by PowerShell WMI `Win32_Process.Create` (ShowWindow=0), launcher PID **36984**
  (`bash.exe` running `launch-sm221-gpu.sh`). Commit at launch 5efb745c.
- **Smokes passed (11:04-11:14):** trainer smoke (result.json records instant_recall_kappa 0.0); G1 control
  reproduction bit for bit at 400 users (`gpu/check-ctl-sm221.json`, the "exit 1" before it is the expected snapshot
  stop); GPU smoke (`gpu/check-gpu-sm221.json`: K 0 extra pass peak 6,223 MiB; scorer rows and dumps of sm217tio and
  sm217tth reproduced exactly, 0.0 difference). The log's "smoke:" line shows a launcher line instead of the JSON
  (cosmetic); read `gpu/check-gpu-sm221.json`. Cool-down pass 1 (`sm221-rk0-p1`) started 11:14.
- **Log:** `C:/Users/jonat/workspace/wt/sm221/artifacts/small-model/sm221/gpu/launch-sm221-gpu.log`
  (stdout/stderr of the launcher: `gpu/launch-sm221-gpu.nohup`; per-step outputs `gpu/smoke.out`, `gpu/train-*.out`,
  `gpu/score.out`, `gpu/report.out`; GPU minutes `gpu/gpu-minutes.jsonl`).
- **End lines:** `SM221 DONE` (finished, read-out written) or `SM221 STOP` (stopped or failed; the cause is on an
  earlier line starting `STOP:`).
- **Steps and expected GPU minutes:** trainer smoke 8, G1 control reproduction 15, GPU smoke 20, cool-down pass 1 165,
  pass 2 165, extra pass 60, scoring of rk0x 57 (732 REF 15, decisive REF 22, 732 T24 + dump 20), report-only scoring
  of rk0 15. About 505 in total; **hard cap 570** (`BUDGET_TOTAL`).
- **ETA:** about 8.5 hours after launch, so `SM221 DONE` around **Sat 12-12 19:30-20:00** if the queue stays free.
- Every GPU step is a `scripts/r01_queue.py` ticket (owner sm221, purpose prefix "Recall-only Tiny cool-down
  (SM221): "), cap 0.8. quiet.json windows are respected (cool-down passes snapshot-stop and resume).
- Do not edit `scripts/ expertium/ rwkv/` of `wt/sm221-run`, `wt/sm179-run` or `wt/sm195-run` while it runs.

## Stop / resume

- Stop: `touch C:/Users/jonat/workspace/wt/sm221/artifacts/small-model/sm221/gpu/STOP` (a running cool-down pass
  snapshots at the next user boundary and exits; any other running ticket finishes; no new ticket starts).
- Resume (after a STOP, a crash, or a reboot that killed the launcher): `rm -f .../gpu/STOP`, check
  `python scripts/r01_queue.py status` shows no sm221 ticket, then relaunch with the same WMI line:

```powershell
$si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0}; Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='"C:\Program Files\Git\usr\bin\bash.exe" -c "export PATH=/usr/bin:/mingw64/bin:$PATH; bash C:/Users/jonat/workspace/wt/sm221/artifacts/small-model/sm221/launch-sm221-gpu.sh >> C:/Users/jonat/workspace/wt/sm221/artifacts/small-model/sm221/gpu/launch-sm221-gpu.nohup 2>&1"'; ProcessStartupInformation=$si}
```

  Finished steps are skipped (smoke marker files `gpu/smoke-*-ok`, `gpu/g1-done`; cool-down passes resume from their
  last 400-user snapshot; scored users are kept; an unfinished extra pass restarts from scratch). The GPU-minute count
  continues from `gpu/gpu-minutes.jsonl`. If a STOP was a budget stop, raise the cap only with a reason:
  `BUDGET_TOTAL=620 bash launch-sm221-gpu.sh` in the WMI line.
- If G1 fails (`gpu/check-ctl-sm221.json`): the switch's default path does not reproduce SM204 arm I. Do not
  relaunch; report to the main session (the run tree or the GPU stack changed).

## Read-out (for a fresh Sonnet agent, medium effort)

1. `git fetch` in `C:/Users/jonat/workspace/anki-rwkv`; in `wt/sm221` `git pull --ff-only`.
2. Check the log ends with `SM221 DONE`. If it ends with `SM221 STOP`, report the `STOP:` line and stop.
3. The launcher already ran `sm221_report.py report` (exit 0 decided, 2 pending). If `gpu/report.out` is missing or
   old, rerun it: `cd C:/Users/jonat/workspace/wt/sm221/artifacts/small-model/sm221 && OMP_NUM_THREADS=2
   C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe -X utf8 sm221_report.py report` (about 2 min, CPU).
4. Read `sm221-result.md` / `sm221-result.json`. Report, in plain sentences with "plain name (SMxxx)":
   - the verdict line (GO / NO GO with the failing condition / PENDING) and whether it counts for the stopping rule;
   - `rk0x` vs the shipped Tiny Instant-Only (sm217tio) on the three sets (% and 95% CI, users);
   - the ensemble line (new pair vs shipped pair at w 0.68) and the oracle weights;
   - the guards (4-class CE and grade-given-pass vs sm204tio);
   - report-only: rk0 (before the extra pass) vs sm204tio and vs sm217tio, rk0x vs rk0, cards with 128+ answers;
   - training: reviews/s of each pass vs SM204 arm I's passes (`speed_vs_matched`), peak memory, GPU minutes used
     (`gpu/gpu-minutes.jsonl`), and the 8k/2k 10-epoch ETA is not applicable (cool-down only).
5. Commit (explicit paths, `git add -f` because `artifacts/` is ignored): `sm221-result.md`, `sm221-result.json`,
   `gpu/launch-sm221-gpu.log`, `gpu/gpu-minutes.jsonl`, `gpu/check-gpu-sm221.json`, `gpu/check-ctl-sm221.json`,
   `gpu/sm221-rows-732.jsonl`, `gpu/sm221-rows-decisive.jsonl`, `gpu/train-sm221-rk0x-result.json`,
   `gpu/report.out`, `gpu/smoke.out`. Never commit `.pth`, `.npz`, `work/`. Identity
   `git -c user.name="Jonathan Schoreels" -c user.email="jonathan.schoreels@gmail.com" commit`, message ending with
   a blank line + `Co-Authored-By: ...`. Fetch + push.
6. A GO is single-seed: the next step is a second cool-down seed (training_seed 2026 for both passes, about 6 GPU
   hours) before any export; a NO GO closes the recall-only line for the Tiny cool-down.
