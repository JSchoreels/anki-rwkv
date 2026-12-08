# A teacher with session inputs (SM207): handoff

Branch `sm207`, worktree `C:/Users/jonat/workspace/wt/sm207`. Design and pre-registered rule: `design.md`.

Run trees (do not edit `scripts/`, `expertium/` or `rwkv/` of any of them while the launcher runs):
- **Cool-downs:** SM183's run tree `C:/Users/jonat/workspace/wt/sm179-run` (`cd220759`, unchanged).
- **Replay targets:** `C:/Users/jonat/workspace/wt/sm187-run` (`05c20ad5`, unchanged; the tree that scored SM187 and SM188).
- **Scoring:** SM197's tree `C:/Users/jonat/workspace/wt/sm195-run` (`7b7a86c7`).

## Status

- **DONE (read out)** 12-08: both arms NO GO, see `RESULT.md`. (Earlier: WAITING since Sun 12-06 about 12:15.) The launcher is detached and waits for:
  - `SM205 DONE|STOP` (`wt/sm205/.../gpu/launch-sm205-gpu.log`);
  - `SM206 DONE|STOP` (`wt/sm206/.../gpu/launch-sm206-gpu.log`);
  - `sm207_wait.py idle` = IDLE.
- **CPU proofs:** `check-cpu-sm207.json` ALL OK (P0, E1-E4, U1, U2, P4, P5).
- **Arms:**
  - Arm T: six-layer Tiny two-head with session inputs with the teacher Big with session inputs (SM187), against SM183's two-head.
  - Arm I2: six-layer Tiny Instant-Only with session inputs with the teacher Big Instant-Only with session inputs (SM188), against SM204 arm I (labels-only).

## Log and outputs

- **Log:** `C:/Users/jonat/workspace/wt/sm207/artifacts/small-model/sm207/gpu/launch-sm207-gpu.log`. Every line is prefixed `[sm207 MM-DD HH:MM:SS]`. Patterns:
  - done `SM207 DONE`;
  - stopped or failed `SM207 STOP` (the cause is on an earlier line starting `STOP:`);
  - `SM207 gate passed` when the waiting ends;
  - arm T's interim read-out `SM207 T scored: ...`;
  - `targets t187 ok` / `targets t188 ok` after each export's checks.
- **Files in `gpu/`:**
  - raw stdout `launch-sm207-gpu.nohup`;
  - exports `export-t187.out`, `export-t188.out`;
  - target checks `check-targets-sm187-sm207.json`, `check-targets-sm188-sm207.json`, and copies `replay-{manifest,status,verify}-t18{7,8}.json`;
  - smokes `smoke.out`, `check-gpu-sm207.json`;
  - cool-down passes `train-sm207-*.out`;
  - scorer `score.out`;
  - near-bar check `near.out`;
  - GPU minutes `gpu-minutes.jsonl`;
  - reports `report-interim.out` and `report.out`.
- **Replay targets** (git-ignored, about 5.8 GB each, never commit): `C:/Users/jonat/workspace/anki-rwkv/artifacts/cache/kd-replay/sm187-big-ses-showtime-final8k-neighbour-e2s` and `.../sm188-big-inst-ses-final8k-neighbour-e2s`, each with a sidecar `sm207-export.json`.
- **Checkpoints** (untracked): `C:/Users/jonat/workspace/wt/sm179-run/artifacts/small-model/sm207-th-t187-p{1,2}/expertium/E89-F65e-F77a/master.pth` and `.../sm207-io-t188-p{1,2}/...`.
- **Rows:** `gpu/sm207-rows-732.jsonl` (labels `th-t187|io-t188[-s2]/w8+s8hx8|w8+lr2.16.4q8x8@e2s-query`) and `gpu/sm207-rows-decisive.jsonl` (REF).

## ETA and budget

- **First seeds:** about 1,120-1,200 GPU minutes. Each target export takes about 215 min, each two-pass cool-down about 300 min, scoring about 40 min per arm.
  - Starts about 21:45-22:15 Sun 12-06, after SM205 (about 20:30-21:00) and SM206 (about 45 min).
  - SM187 targets about 01:30 Mon.
  - `SM207 T scored` about 07:30-08:30 Mon 12-07.
  - `SM207 DONE` about 17:30-18:30 Mon without a second seed.
- **A second seed** (near the bar only) adds about 340 min per arm: about 00:00-01:00 Tue with one, about 06:00-07:00 Tue with two.
- **Hard cap:** 1,980 GPU minutes (`BUDGET_TOTAL`); SM206 has 120, so the two screens are capped at 2,100 together. The main session raised the cap from about 1,500 when it added arm I2.
- **Disk:** about 11.7 GB of new replay targets on C:.

## Wait (background, wakes only on a NEW end line)

First check it has not already ended: `tail -2 C:/Users/jonat/workspace/wt/sm207/artifacts/small-model/sm207/gpu/launch-sm207-gpu.log`. Then (Bash, `run_in_background: true`):

```bash
L=C:/Users/jonat/workspace/wt/sm207/artifacts/small-model/sm207/gpu/launch-sm207-gpu.log; n0=$(wc -l < $L); until tail -n +$((n0 + 1)) $L | grep -qE 'SM207 (DONE|STOP)[[:space:]]*$'; do sleep 300; done; tail -8 $L
```

(To read arm T early, replace the pattern with `'SM207 T scored|SM207 (DONE|STOP)[[:space:]]*$'`.)

## Resume (after a STOP, a reboot or a dead launcher; finished steps are skipped)

- **What is kept:** the exports skip users that already have a target file. Cool-down passes resume from their last 400-user snapshot. `gpu/targets-t18*-ok`, `gpu/smoke-trainer-*-ok`, `gpu/smoke-ok` and the scored users are kept.
- **Before relaunching:** check that no sm207 process is alive (PowerShell: `Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*sm207*' } | Select ProcessId, Name`), and remove `gpu/STOP` if present.
- **Relaunch** (PowerShell):

```powershell
$si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0}; Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='"C:\Program Files\Git\usr\bin\bash.exe" -c "export PATH=/usr/bin:/mingw64/bin:$PATH; bash C:/Users/jonat/workspace/wt/sm207/artifacts/small-model/sm207/launch-sm207-gpu.sh >> C:/Users/jonat/workspace/wt/sm207/artifacts/small-model/sm207/gpu/launch-sm207-gpu.nohup 2>&1"'; ProcessStartupInformation=$si}
```

(Without the `>> ... 2>&1` redirect the hidden bash hangs before its first line.)

- **Stop between tickets:** `touch C:/Users/jonat/workspace/wt/sm207/artifacts/small-model/sm207/gpu/STOP`. A running cool-down pass snapshot-stops at the next user boundary. A running export ends its ticket at its time limit; a relaunch continues with the missing users. A queue cancel does not stop the launcher.
- **Queue status:** `C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py status`.
- **If an export or its checks fail** (`STOP: export ...` or `STOP: the new targets ...`): read `gpu/export-t18*.out`, `gpu/check-targets-*-sm207.json` and the target folder's `progress.jsonl` (error rows). Do not delete the target folder. Report, and work around nothing.
- **If the scorer smoke fails:** read `gpu/check-gpu-sm207.json` and `C:/Users/jonat/workspace/wt/sm207/work/sm207-gpu-check/*.log`.

## Read-out (fresh Sonnet agent, medium effort; after `SM207 DONE` or `SM207 STOP`)

1. Sync the branch: `cd C:/Users/jonat/workspace/wt/sm207 && git fetch && git merge --ff-only origin/sm207`.
2. Read the end of the log: `tail -40 artifacts/small-model/sm207/gpu/launch-sm207-gpu.log`.
   - If `SM207 STOP`: report the `STOP:` cause. Resume (above) only if it is transient (memory, a dead process, a reboot, a quiet window), not a failed check, smoke or proof. Fix nothing in source.
   - If the STOP came after `SM207 T scored`, arm T can still be read out (step 3), with arm I2 pending.
3. Read the `report exit` line: 0 = decided, 2 = pending.
   - To rerun by hand: `cd artifacts/small-model/sm207 && OMP_NUM_THREADS=2 C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe -X utf8 sm207_report.py report` (and `sm207_report.py stream` for the update-stream check).
   - If pending: read `rule.<T|I2>.sets.<set>.rule_users` / `nonfinite_users` in `sm207-result.json`. For missing users, rerun the launcher once (Resume) and report.
4. Write `RESULT.md` from `sm207-result.json` / `sm207-result.md`:
   - **Background:** removing the session-blind teacher helped instant (SM203: -0.25%) but cost curve (+0.06% / +0.10%), also with the teacher on the curve head only (SM204 arm C: +0.0518%). The hypothesis is that the teacher's session blindness pulls the student's instant head.
   - **The targets:** built with the same tool, users and layout as the old ones, plus session inputs. Cite `gpu/check-targets-*-sm207.json`: all 8,000 users, the same NaN pattern, verify ok, the mean change vs the old targets. Give the export minutes and reviews/s against SM91s2's 213 min at 45,576 reviews/s.
   - **The arms in plain sentences:**
     - Arm T: six-layer Tiny two-head with session inputs, cooled down with the teacher Big with session inputs (SM187) (SM207), against six-layer Tiny two-head with session inputs (SM183).
     - Arm I2: six-layer Tiny Instant-Only with session inputs, cooled down with the teacher Big Instant-Only with session inputs (SM188) (SM207), against the labels-only cool-down (SM204 arm I).
   - **The rule** in plain sentences (design.md), and "matched recipe, control not retrained in the same run" with the reused G1 / G1c evidence (SM203, SM204) and the update-stream check.
   - **Arm T:** a both-heads table (set / format, users, control LogLoss, arm LogLoss, change, 95% CI, better / worse, seeds), then the verdict.
   - **Arm I2:** an instant table, then the verdict.
   - **Report only:**
     - T vs `sm197tth`, vs the labels-only cool-down (SM203), vs SM204 arm C;
     - I2 vs the committed six-layer Tiny Instant-Only with session inputs (SM183) and vs `sm189tio`;
     - the format cost T24 vs REF;
     - 128+ answers;
     - users better / worse;
     - the update stream;
     - the teacher entry in `result.json`;
     - each seed alone (if two).
   - **Costs:** none in the app. Training reviews/s and minutes of each pass vs SM183's (two-head 64,866 / 64,479 reviews/s, 149.5 / 150.4 min; Instant-Only 64,833 / 64,853, 149.6 / 149.6 min), the ratio, peak memory, export minutes, GPU minutes in total and per arm, and the disk of the targets.
   - **Next step:**
     - If T is GO: the next family's Tiny two-head could use the session teacher, and the same could be tried for Small.
     - If I2 is GO: the next family's Tiny Instant-Only would use the SM188 teacher instead of the labels-only cool-down.
     - If NO GO: say which head failed.
   - **Style:** every model as "plain name (ID)". Say "%", never "points". Full plain sentences.
5. Update the Status at the top of this file, then commit.
   - **Add with `git add -f`** (in `artifacts/small-model/sm207/`):
     - `RESULT.md`, `HANDOFF.md`, `sm207-result.json`, `sm207-result.md`;
     - `gpu/check-targets-*-sm207.json`, `gpu/replay-*.json`, `gpu/check-gpu-sm207.json`;
     - `gpu/targets-*-ok`, `gpu/smoke-trainer-*-ok`, `gpu/smoke-ok`;
     - `gpu/sm207-rows-*.jsonl`, `gpu/gpu-minutes.jsonl`;
     - `gpu/launch-sm207-gpu.log`, `gpu/launch-sm207-gpu.nohup`, `gpu/smoke.out`;
     - `gpu/export-*.out`, `gpu/train-*.out` and `gpu/score.out` (each < 20 MB, else its last 2,000 lines);
     - `gpu/near.out`, `gpu/report*.out`.
   - **Never commit** `work/`, `data/`, `.npz`, `.pth`, the replay target folders, the run-tree folders, `.claude/` or `docs/GPU_OPTIMIZATIONS_LOG.md`, and never use `git add -A`. Do not edit `pages/` or `docs/decisions/` (the main session does that).
   - **Identity:** `git -c user.name="Jonathan Schoreels" -c user.email="jonathan.schoreels@gmail.com" commit`, with the message ending in a blank line + `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
   - **Push:** `git fetch && git merge origin/sm207` right before `git push origin sm207`. No force-push, no hook bypass, no GitHub comments.
6. Report to the main session: both verdicts, the change with CI per set and head, the seeds, the export minutes, training speed ratios, GPU minutes, and the commit.
