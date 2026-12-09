# Curve-weighted extra pass on the session-teacher Tiny (SM209): handoff

Branch `sm209`, worktree `C:/Users/jonat/workspace/wt/sm209`. Design and pre-registered rule: `design.md`.

Run trees (do not edit `scripts/`, `expertium/` or `rwkv/` of either while the launcher runs):
- **Extra passes and scoring:** SM197's run tree `C:/Users/jonat/workspace/wt/sm195-run` (`7b7a86c7`, unchanged). The curve weight comes from this branch's `sm209_train.py`, which imports that tree's `scripts/sm195_train.py` unchanged.
- **Bases only (nothing runs there):** `C:/Users/jonat/workspace/wt/sm179-run` (`cd220759`): SM183 `sm183-th-ses-p2`, SM207 arm T `sm207-th-t187-p2` and `sm207-th-t187-s2-p2`.

## Status

- **DONE** Wed 12-09 16:04:31 (501 GPU minutes). Read-out in `RESULT.md`: X2 GO (instant, counts for the stopping rule), X1 GO (instant, counts), C2 NO GO; candidate X2. Control `c1` (G1 near). 761 of 765 decisive users (4 OOM in every model).
- The notes below are from before the read-out.

## Run notes

- **RUNNING** since Wed 12-09 07:42:45 (WMI-launched bash PID 16796, commit `5ba1e887`). The GPU queue was empty at launch.
  - 07:43:53 the GPU smoke passed (ticket 002411, 66 s), `gpu/check-gpu-sm209.json`:
    - S1: the curve-weight-2 extra pass on user 6810 at 81,920 reviews peaked at 6,571 MiB, with finite losses and weight 2.0 recorded;
    - S2: the scorer reproduced the rows of `sm197tth` (REF and T24) and of SM207 arm T (REF) exactly (max difference 0.0).
  - 07:43:53 G1 training of `sm209-c1` started (ticket 002412). Its first logged lines (100 and 200 users) equal SM197's run exactly (loss 0.55152 / 0.49054, curve 0.29717 / 0.26818, same learning rates).
- **CPU proofs:** `check-cpu-sm209.json` ALL OK (K0-K4, 40 s).
- **Arms:**
  - X2: SM207 arm T, both seeds, + SM197's extra pass at curve weight 2.
  - X1: the same at curve weight 1.
  - C2: SM183 + the extra pass at curve weight 2.
  - All three are compared with the next-family Tiny two-head (`sm197tth`), or with its retrained copy `c1` if G1 is "near".

## Log and outputs

- **Log:** `C:/Users/jonat/workspace/wt/sm209/artifacts/small-model/sm209/gpu/launch-sm209-gpu.log`. Every line is prefixed `[sm209 MM-DD HH:MM:SS]`. Patterns:
  - done `SM209 DONE`; stopped or failed `SM209 STOP` (the cause is on an earlier line starting `STOP:`);
  - `smoke: {...}` after the GPU smoke;
  - `G1 control reproduction: bitwise|near|fail (...)` then `rule control: sm197tth|c1`;
  - `sm209-<arm> complete: {...reviews_per_second...}` after each extra pass;
  - `SM209 X2 scored: **x2: ... : <verdict>**` after both X2 seeds are scored (interim);
  - `report exit N (0 decided, 2 pending): **...**` at the end.
- **Files in `gpu/`:**
  - raw stdout `launch-sm209-gpu.nohup`;
  - `smoke.out`, `check-gpu-sm209.json`, `smoke-ok`;
  - `g1.out`, `check-ctl-sm209.json`, `g1-done`, `control`;
  - extra passes `train-sm209-*.out` and `train-sm209-*-result.json`;
  - scorer `score.out`;
  - rows `sm209-rows-732.jsonl` (labels `c1|x1|x1-s2|x2|x2-s2|c2/<REF|T24>@e2s-query`) and `sm209-rows-decisive.jsonl` (REF);
  - `gpu-minutes.jsonl`, `report-interim.out`, `report.out`.
- **Checkpoints** (untracked, never commit): `C:/Users/jonat/workspace/wt/sm209/work/sm209-train/sm209-*/master.pth`.

## ETA and budget

- **Expected:** about 560 GPU minutes (G1 bitwise), or about 615 (G1 near: `c1` scored too).
- **Milestones:** G1 about 08:45; `SM209 X2 scored` about 12:30-13:00; **`SM209 DONE` about 17:30-18:30 Wed 12-09**.
- **Hard cap:** 720 GPU minutes (`BUDGET_TOTAL`).
- **8k 10-epoch ETA:** unchanged (no epoch-trainer change).

## Wait (background, wakes only on a NEW end line)

First check it has not already ended: `tail -2 C:/Users/jonat/workspace/wt/sm209/artifacts/small-model/sm209/gpu/launch-sm209-gpu.log`. Then (Bash, `run_in_background: true`):

```bash
L=C:/Users/jonat/workspace/wt/sm209/artifacts/small-model/sm209/gpu/launch-sm209-gpu.log; n0=$(wc -l < $L); until tail -n +$((n0 + 1)) $L | grep -qE 'SM209 (DONE|STOP)[[:space:]]*$'; do sleep 300; done; tail -12 $L
```

(To read X2 early, use the pattern `'SM209 X2 scored|SM209 (DONE|STOP)[[:space:]]*$'`.)

## Resume (after a STOP, a reboot or a dead launcher; finished steps are skipped)

- **What is kept:**
  - finished extra passes (`result.json` status complete);
  - scored users (the scorer skips users that already have a row);
  - `gpu/smoke-ok`, `gpu/g1-done`, `gpu/control`.
- **What restarts:** an unfinished extra pass restarts from scratch (about 46 min).
- **If a reboot hit during G1** (before `gpu/g1-done` exists), the relaunch simply retrains `c1`.
- **Before relaunching:**
  - check that no sm209 process is alive (PowerShell: `Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*sm209*' } | Select ProcessId, Name, CommandLine`);
  - remove `gpu/STOP` if present.
- **Relaunch** (PowerShell):

```powershell
$si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0}; Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='"C:\Program Files\Git\usr\bin\bash.exe" -c "export PATH=/usr/bin:/mingw64/bin:$PATH; bash C:/Users/jonat/workspace/wt/sm209/artifacts/small-model/sm209/launch-sm209-gpu.sh >> C:/Users/jonat/workspace/wt/sm209/artifacts/small-model/sm209/gpu/launch-sm209-gpu.nohup 2>&1"'; ProcessStartupInformation=$si}
```

(Without the `>> ... 2>&1` redirect the hidden bash hangs before its first line.)

- **Stop between tickets:** `touch C:/Users/jonat/workspace/wt/sm209/artifacts/small-model/sm209/gpu/STOP`. A running ticket finishes; no new one starts. A queue cancel does not stop the launcher.
- **Queue status:** `C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py status`.
- **If the GPU smoke or G1 fails:**
  - read `gpu/check-gpu-sm209.json` and `C:/Users/jonat/workspace/wt/sm209/work/sm209-gpu-check/*.log`, or `gpu/check-ctl-sm209.json`;
  - fix nothing in source; report.

## Read-out (fresh Sonnet agent, medium effort; after `SM209 DONE` or `SM209 STOP`)

1. **Sync the branch:** `cd C:/Users/jonat/workspace/wt/sm209 && git fetch && git merge --ff-only origin/sm209`.
2. **Read the end of the log:** `tail -40 artifacts/small-model/sm209/gpu/launch-sm209-gpu.log`.
   - If `SM209 STOP`: report the `STOP:` cause.
   - Resume (above) only if the cause is transient (memory, a dead process, a reboot, a quiet window), not a failed check or smoke.
   - Fix nothing in source.
3. **Read the `report exit` line:** 0 = decided, 2 = pending.
   - To rerun by hand: `cd artifacts/small-model/sm209 && OMP_NUM_THREADS=2 C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe -X utf8 sm209_report.py report`.
   - If pending: read `rule.<arm>.sets.<set>.rule_users` / `nonfinite_users` in `sm209-result.json`. For missing users, rerun the launcher once (Resume) and report.
4. **Write `RESULT.md`** from `sm209-result.json` / `sm209-result.md`:
   - **The question:** SM207 arm T (the Tiny two-head cooled down with the session-aware teacher, Big with session inputs (SM187)) beat the next-family Tiny two-head (`sm197tth`) on instant by about 0.08-0.10%, but missed the curve limit by a hair (+0.022%). Does it pass once it gets the same extra pass (X1)? Does it pass with the curve weighted twice during that pass (X2)? And does the curve weight alone move the next family's own path (C2)?
   - **The arms in plain sentences**, each as "plain name (SM209 arm X)".
   - **The control:** G1 (`gpu/check-ctl-sm209.json`: bitwise or near, the logged lines and master compared) and which rows the rule used (`gpu/control`).
   - **The rule** in plain sentences (design.md "Rule"): one head gains (<= -0.02%, CI upper < 0) on all three sets, the other no worse (<= +0.02%, CI upper <= +0.05%); the D-1207-01 flag (gain >= 0.05% on the 732 set at REF).
   - **A table per arm** (732 REF, 732 T24, decisive REF): users, control LogLoss, arm LogLoss, change and 95% CI per head, users better / worse; then the verdict and the stopping-rule flag.
   - **Report only:** X1 / X2 vs SM207 arm T; X2 vs X1; vs SM183; `c1` vs `sm197tth` (if scored); each X seed alone; the format cost T24 vs REF; cards with 128+ answers.
   - **Costs:** none in the app. Training reviews/s, minutes and peak memory of each extra pass vs SM197 tth's (81,589 reviews/s, 45.5 min, 8,066 MiB) and the ratio; GPU minutes in total.
   - **Next step:**
     - If an arm is GO: the report's "Candidate for the next family" replaces `sm197tth` as the next family's Tiny two-head. Its export needs an answer-time head refit and a new Tiny instant ensemble weight (as D-1208-02). Small would need the same screen: a Small two-head cool-down with the SM187 teacher first (about 640 GPU minutes).
     - If no arm is GO: say which set and head failed. If C2 moved the curve, say by how much and at what instant cost.
   - **Style:** every model as "plain name (ID)". Say "%", never "points". Full plain sentences.
5. **Update the Status at the top of this file, then commit.**
   - **Add with `git add -f`** (in `artifacts/small-model/sm209/`):
     - `RESULT.md`, `HANDOFF.md`, `sm209-result.json`, `sm209-result.md`, `sm209-interim.json`, `sm209-interim.md`;
     - `gpu/check-gpu-sm209.json`, `gpu/check-ctl-sm209.json`, `gpu/g1.out`, `gpu/g1-done`, `gpu/control`, `gpu/smoke-ok`;
     - `gpu/sm209-rows-*.jsonl`, `gpu/gpu-minutes.jsonl`;
     - `gpu/launch-sm209-gpu.log`, `gpu/launch-sm209-gpu.nohup`, `gpu/smoke.out`;
     - `gpu/train-sm209-*.out`, `gpu/train-sm209-*-result.json`, `gpu/score.out` (each < 20 MB, else its last 2,000 lines);
     - `gpu/report*.out`;
     - and copies of SM207's two row files: `cp C:/Users/jonat/workspace/wt/sm207/artifacts/small-model/sm207/gpu/sm207-rows-*.jsonl gpu/`. They are read by the report and not committed on `sm207`.
   - **Never commit** `work/`, `data/`, `.npz`, `.pth`, the run-tree folders, `.claude/` or `docs/GPU_OPTIMIZATIONS_LOG.md`, and never use `git add -A`. Do not edit `pages/` or `docs/decisions/` (the main session does that).
   - **Identity:** `git -c user.name="Jonathan Schoreels" -c user.email="jonathan.schoreels@gmail.com" commit`, with the message ending in a blank line + `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`.
   - **Push:** `git fetch && git merge origin/sm209` right before `git push origin sm209`. No force-push, no hook bypass, no GitHub comments.
6. **Report to the main session:**
   - the verdict per arm and its stopping-rule flag;
   - the change with CI per set and head;
   - G1 and the control used;
   - the training speed ratio and GPU minutes;
   - the commit.
