# Labels-only cool-down for the Small Instant-Only (SM205, idea from 7huig, issue #2): handoff

Branch `sm205`, worktree `C:/Users/jonat/workspace/wt/sm205`. Design and pre-registered rule: `design.md`.

Run trees (do not edit `scripts/`, `expertium/` or `rwkv/` of either while the launcher runs):
- **Training:** SM185's run tree `C:/Users/jonat/workspace/wt/sm179-run` (`cd220759`, unchanged; no `sm205-run` branch was needed).
- **Scoring:** SM197's tree `C:/Users/jonat/workspace/wt/sm195-run` (`7b7a86c7`).

## Status

- **RUNNING.** Launcher `launch-sm205-gpu.sh` LAUNCHED Sun 12-06 08:05:48 (detached, WMI hidden, WMI pid 1348; launch commit `24a4a6ca`). Before launch `factory_idle_check.py` said IDLE and no other launcher was alive.
- **Arm** (`io-lo`): Small Instant-Only with session inputs, SM185's two-pass cool-down without the teacher (the show-time instant-only big model (SM99)), hard labels only, against the committed Small Instant-Only with session inputs (SM185) (`sm185-io-ses-p2`, sha256 `aa6e61ce...`).
- **Report only:** against the next-family Small Instant-Only, Small Instant-Only with session inputs + one extra pass (SM185, SM197; `sm197sio`, sha256 `d4cdf423...`).
- **Big Instant-Only with session inputs (SM188): not run.** It needs about 1,800 GPU minutes on its own (two 410-430 minute epochs, and a retrained control because its epoch 1 was resumed twice), beyond the 1,300 budget (design.md).
- **Rule:** free change. The instant change must be at most -0.02% with the CI upper bound below 0 on the 732 set at REF, the 732 set at F6 (`w8+lr2.16.4q6x8`, the Small's shipped format) and the decisive users at REF.
- **CPU proofs P0, P1, P2, P4, P5:** `check-cpu-sm205.json` ALL OK (79 s).
  - The control-check folder reproduces SM185's own pass-1 updates bit for bit (loss, terms, gradients).
  - The arm's loss is the hard-label loss bit for bit; the curve terms carry weight 0.
  - The users are clean against `tiers.json`.
  - The report selftest reproduces SM197's and SM185's committed numbers.
- **Trainer smoke PASSED** 08:06 (`sm205-io-lo-p1`, 2 users x 512 reviews, 12 s).
- **G1 PASSED** 08:25 (`gpu/check-ctl-io-sm205.json`, 19.6 GPU min): `wt/sm179-run` retrained SM185's Small Instant-Only teacher cool-down to its 400-user snapshot bit for bit (1,189 updates, all 420 master and 736 optimizer tensors, and the per-update log equal). So the committed SM185 Instant-Only model is what a matched retrain gives.
- **Scorer smoke PASSED** 08:26 (`gpu/check-gpu-sm205.json`). S2 reproduced SM185 Instant-Only's committed rows exactly (max difference 0.0) on the 732 set at REF and F6 and on the decisive users at REF. S3 (report only) reproduced `sm197sio`'s SM197 rows exactly at REF and F6 too.
- **Pass 1** (`sm205-io-lo-p1`) started 08:26:42, about 30,000 reviews/s in its first seconds. GPU minutes so far: 20.8.

## Log and outputs

- **Log:** `C:/Users/jonat/workspace/wt/sm205/artifacts/small-model/sm205/gpu/launch-sm205-gpu.log`. Every line is prefixed `[sm205 MM-DD HH:MM:SS]`. Patterns:
  - done `SM205 DONE`;
  - stopped or failed `SM205 STOP` (the cause is on an earlier line starting `STOP:`);
  - the first-seed read-out `SM205 scored: ...`;
  - near the bar but over budget `SECOND SEED DUE, NOT RUN: ...` (then `SM205 DONE` still follows);
  - `control reproduction (io, G1, wt/sm179-run): pass|fail`.
- **Files in `gpu/`:**
  - raw stdout `launch-sm205-gpu.nohup`;
  - smokes `smoke.out`, `check-ctl-io-sm205.json` (G1), `check-gpu-sm205.json` (scorer S2 / S3);
  - cool-down passes `train-sm205-*.out`;
  - scorer `score.out`;
  - near-bar check `near.out`;
  - GPU minutes `gpu-minutes.jsonl`;
  - reports `report-interim.out` and `report.out`.
- **Checkpoints** (untracked): `C:/Users/jonat/workspace/wt/sm179-run/artifacts/small-model/sm205-io-lo-p{1,2}/expertium/E89-F65e-F77a/master.pth`.
- **Rows:** `gpu/sm205-rows-732.jsonl` (labels `io-lo[-s2]/w8+s8hx8|w8+lr2.16.4q6x8@e2s-query`) and `gpu/sm205-rows-decisive.jsonl` (REF).

## ETA and budget

- **First seed:** about 750-760 GPU minutes: G1 about 21, two cool-down passes of about 335 min each (SM185: 337.7 / 337.0), scoring about 47.
  - pass 1 ends about 14:05, pass 2 about 19:45; `SM205 scored` and `SM205 DONE` about 20:30-21:00 Sun 12-06.
- **A second seed** (near the bar only) needs about 720 more minutes and does not fit the 1,300 cap: the launcher logs `SECOND SEED DUE, NOT RUN` and the main session decides (rerun with the `BUDGET_TOTAL` the line gives).
- **Hard cap:** 1,300 GPU minutes (`BUDGET_TOTAL`).

## Wait (background, wakes only on a NEW end line)

First check it has not already ended: `tail -2 C:/Users/jonat/workspace/wt/sm205/artifacts/small-model/sm205/gpu/launch-sm205-gpu.log`. Then (Bash, `run_in_background: true`):

```bash
L=C:/Users/jonat/workspace/wt/sm205/artifacts/small-model/sm205/gpu/launch-sm205-gpu.log; n0=$(wc -l < $L); until tail -n +$((n0 + 1)) $L | grep -qE 'SM205 (DONE|STOP)[[:space:]]*$'; do sleep 300; done; tail -8 $L
```

## Resume (after a STOP, a reboot or a dead launcher; finished steps are skipped)

- **What is kept:** cool-down passes resume from their last 400-user snapshot. `gpu/smoke-trainer-*-ok`, `gpu/g1-io-done`, `gpu/smoke-ok` and the scored users are kept.
- **Before relaunching:** check that no sm205 process is alive (PowerShell: `Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*sm205*' } | Select ProcessId, Name`), that `scripts/factory_idle_check.py` does not show another launcher, and remove `gpu/STOP` if present.
- **Relaunch** (PowerShell):

```powershell
$si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0}; Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='"C:\Program Files\Git\usr\bin\bash.exe" -c "export PATH=/usr/bin:/mingw64/bin:$PATH; bash C:/Users/jonat/workspace/wt/sm205/artifacts/small-model/sm205/launch-sm205-gpu.sh >> C:/Users/jonat/workspace/wt/sm205/artifacts/small-model/sm205/gpu/launch-sm205-gpu.nohup 2>&1"'; ProcessStartupInformation=$si}
```

(Without the `>> ... 2>&1` redirect the hidden bash hangs before its first line. To run a due second seed after the main session's OK, add `export BUDGET_TOTAL=<value>;` right after `export PATH=/usr/bin:/mingw64/bin:$PATH;` inside the command line.)

- **Stop between tickets:** `touch C:/Users/jonat/workspace/wt/sm205/artifacts/small-model/sm205/gpu/STOP`. A running cool-down pass snapshot-stops at the next user boundary. A queue cancel does not stop the launcher.
- **Queue status:** `C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py status`.
- **If G1 fails** (`STOP: G1 failed`): read `gpu/check-ctl-io-sm205.json`, do not resume, and report to the main session (it decides whether to retrain the teacher-on control in the same run, about 700 more minutes).
- **If the scorer smoke fails:** read `gpu/check-gpu-sm205.json` and `C:/Users/jonat/workspace/wt/sm205/work/sm205-gpu-check/*.log`. A numeric-tolerance failure of S2 (a little over 2e-5 at REF or 2e-4 at F6) is diagnosed as SM201 did (`wt/sm201/artifacts/small-model/sm201/sm201_s3_floor.py`) before any tolerance change, which goes into design.md with the evidence.

## Read-out (fresh Sonnet agent, medium effort; after `SM205 DONE` or `SM205 STOP`)

1. Sync the branch: `cd C:/Users/jonat/workspace/wt/sm205 && git fetch && git merge --ff-only origin/sm205`.
2. Read the end of the log: `tail -40 artifacts/small-model/sm205/gpu/launch-sm205-gpu.log`.
   - If `SM205 STOP`: report the `STOP:` cause. Resume (above) only if it is transient (memory, a dead process, a reboot, a quiet window), not a failed G1, smoke or proof. Fix nothing in source.
   - If `SECOND SEED DUE, NOT RUN` appears: the first seed is near the bar. Report it as "near the bar, a second seed needs about 720 GPU minutes and the main session's OK"; do not relaunch on your own.
3. Read the `report exit` line: 0 = decided, 2 = pending.
   - To rerun by hand: `cd artifacts/small-model/sm205 && OMP_NUM_THREADS=2 C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe -X utf8 sm205_report.py report` (and `sm205_report.py stream` for the update-stream check).
   - If pending: read `rule.S.sets.<set>.rule_users` / `nonfinite_users` in `sm205-result.json`. For missing users, rerun the launcher once (Resume) and report.
4. Write `RESULT.md` from `sm205-result.json` / `sm205-result.md`:
   - **Credit and background:** credit 7huig (GitHub issue #2) as the idea source. Give SM204's finding as the background: the six-layer Tiny Instant-Only with session inputs cooled down without the teacher (SM204) gave instant -0.20% vs the committed SM183 model and -0.05% vs the next-family `sm189tio`.
   - **The arm in plain sentences:** Small Instant-Only with session inputs, cooled down without the teacher (SM205), against Small Instant-Only with session inputs (SM185).
   - **The rule** in plain sentences (above), and "matched recipe, control not retrained in the same run" with the G1 result (`gpu/check-ctl-io-sm205.json`).
   - **An instant table:** set / format, users, control LogLoss, arm LogLoss, change, 95% CI, better / worse, seeds. Then the verdict.
   - **Report only:**
     - the arm vs the next-family Small Instant-Only (SM185 + SM197 extra pass, `sm197sio`), instant, all three sets: would it replace `sm197sio`?
     - the format cost F6 vs REF for each model;
     - 128+ answers (if the rows carry prior buckets);
     - users better / worse;
     - the update-stream check (the same stream as SM185 on every update, other losses);
     - the teacher entry in `result.json` (none);
     - each seed alone (if two).
   - **Costs:** none in the app. Training reviews/s and minutes of each pass vs SM185's (28,719 / 28,780 reviews/s, 337.7 / 337.0 min) and the ratio, peak memory, and GPU minutes in total.
   - **Next step:**
     - If GO: the next family's Small Instant-Only could use a labels-only cool-down (with SM204, the fork's Tiny and Small Instant-Only change together); whether the extra pass is still added, and whether the Big Instant-Only (SM188) gets its own screen, is the main session's call.
     - If NO GO: say on which set and format it failed; the Tiny result (SM204) stands alone.
   - **Style:** every model as "plain name (ID)", e.g. Small Instant-Only with session inputs (SM185). Say "%", never "points". Full plain sentences.
5. Update the Status at the top of this file, then commit.
   - **Add with `git add -f`** (in `artifacts/small-model/sm205/`):
     - `RESULT.md`, `HANDOFF.md`, `sm205-result.json`, `sm205-result.md`;
     - `gpu/check-ctl-io-sm205.json`, `gpu/check-gpu-sm205.json`;
     - `gpu/smoke-trainer-*-ok`, `gpu/g1-io-done`, `gpu/smoke-ok`;
     - `gpu/sm205-rows-*.jsonl`, `gpu/gpu-minutes.jsonl`;
     - `gpu/launch-sm205-gpu.log`, `gpu/launch-sm205-gpu.nohup`, `gpu/smoke.out`;
     - `gpu/train-*.out` (each < 20 MB, else its last 2,000 lines), `gpu/score.out` (if < 20 MB, else its last 2,000 lines);
     - `gpu/near.out`, `gpu/report*.out`.
   - **Never commit** `work/`, `data/`, `.npz`, `.pth`, the run-tree folders, `.claude/` or `docs/GPU_OPTIMIZATIONS_LOG.md`, and never use `git add -A`. Do not edit `pages/` or `docs/decisions/` (the main session does that).
   - **Identity:** `git -c user.name="Jonathan Schoreels" -c user.email="jonathan.schoreels@gmail.com" commit`, with the message ending in a blank line + `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
   - **Push:** `git fetch && git merge origin/sm205` right before `git push origin sm205`. No force-push, no hook bypass. No GitHub comments (do not reply to issue #2).
6. Report to the main session: the verdict, the change with CI per set and format, the seeds, G1, the report-only comparison with `sm197sio`, the training speed ratios, GPU minutes, and the commit.
