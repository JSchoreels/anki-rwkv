# Small two-head with the session-aware teacher + curve-weighted extra pass (SM210): handoff

Branch `sm210`, worktree `C:/Users/jonat/workspace/wt/sm210`. Design and pre-registered rule: `design.md`.

Run trees (do not edit `scripts/`, `expertium/` or `rwkv/` of either while the launcher runs):
- **Cool-down:** SM185's / SM207's run tree `C:/Users/jonat/workspace/wt/sm179-run` (`cd220759`, unchanged). Folders `artifacts/small-model/sm210-th-t187-p1` / `-p2` there.
- **Extra pass and scoring:** `C:/Users/jonat/workspace/wt/sm195-run` (`7b7a86c7`, unchanged). The curve weight and G1's early stop come from this branch's `sm210_train.py`, which imports that tree's `scripts/sm195_train.py` unchanged.

## Status

- **RUNNING** since Wed 12-09 16:24:59 (WMI-launched bash PID 4308, commit `255c454a`). The GPU queue was empty at launch.
  - 16:25:20 trainer smoke of `sm210-th-t187-p1` passed (2 updates, reading the real SM187 targets).
  - 16:26:25 GPU smoke passed (`gpu/check-gpu-sm210.json`):
    - S1: the curve-weight-2 extra pass on user 6810 at 40,960 reviews peaked at 5,894 MiB, finite losses, weight 2.0 recorded;
    - S2: the scorer reproduced the committed rows of SM195 th-ctl (REF and F6) and of SM185 (REF) exactly (max difference 0.0).
  - 16:26:25-16:35:11 G1 (ticket 002444, 8.8 GPU minutes): SM195 th-ctl's extra pass rerun on its first 1,000 users. Verdict **near** (`gpu/check-ctl-sm210.json`): all 10 logged lines have the same phase, users, steps and learning rates; 8 of 10 are identical; phase A is identical; the first difference is at 700 users (loss 0.49906 vs 0.49907), max deviation 1e-5. Rule control: SM195 th-ctl's committed rows (`gpu/control` = `sth`). Speed at 1,000 users 53,575 reviews/s vs SM195's 51,963 (1.03x).
  - 16:35:11 cool-down pass 1 `sm210-th-t187-p1` started (ticket 002445, expected about 338 min).
- **CPU proofs:** `check-cpu-sm210.json` ALL OK (K0, K1, U1, K2, K3, K4, K5; 147 s).
- **The arm:** X2 = Small two-head with session inputs, cooled down with the teacher Big with session inputs (SM187) on SM185's recipe (SM207 arm T for Small), then SM195 th-ctl's extra pass at curve weight 2. One seed. Control: the next-family Small two-head (SM195 th-ctl, SM197 key `sth`), committed rows.

## Log and outputs

- **Log:** `C:/Users/jonat/workspace/wt/sm210/artifacts/small-model/sm210/gpu/launch-sm210-gpu.log`. Every line is prefixed `[sm210 MM-DD HH:MM:SS]`. Patterns:
  - done `SM210 DONE`; stopped or failed `SM210 STOP` (the cause is on an earlier line starting `STOP:`);
  - `G1 control reproduction: bitwise|near|fail (...)` then `rule control: sth`;
  - `sm210-th-t187-p1 complete: ...`, `sm210-th-t187-p2 complete: ...` (reviews/s, minutes, peak, teacher sha256);
  - `SM210 cool-down done; GPU minutes so far N`;
  - `sm210-x2 complete: {...reviews_per_second...}` after the extra pass;
  - `report exit N (0 decided, 2 pending): **x2: ... : <verdict>**` at the end. (The text in parentheses is a fixed legend; N is the exit code.)
- **Files in `gpu/`:**
  - raw stdout `launch-sm210-gpu.nohup`;
  - `smoke.out`, `check-gpu-sm210.json`, `smoke-ok`, `smoke-trainer-sm210-th-t187-p1-ok`;
  - `train-sm210-g1.out`, `g1.out`, `check-ctl-sm210.json`, `g1-done`, `control`;
  - cool-down `train-sm210-th-t187-p1.out`, `train-sm210-th-t187-p2.out`;
  - extra pass `train-sm210-x2.out`, `train-sm210-x2-result.json`;
  - scorer `score.out`;
  - rows `sm210-rows-732.jsonl` (labels `x2/<REF|F6>@e2s-query`) and `sm210-rows-decisive.jsonl` (REF);
  - `gpu-minutes.jsonl`, `report.out`.
- **Checkpoints** (untracked, never commit):
  - cool-down `C:/Users/jonat/workspace/wt/sm179-run/artifacts/small-model/sm210-th-t187-p{1,2}/expertium/E89-F65e-F77a/master.pth`;
  - arm X2 `C:/Users/jonat/workspace/wt/sm210/work/sm210-train/sm210-x2/master.pth`;
  - G1 saves no checkpoint (`work/sm210-train/sm210-g1/partial.json` only).

## ETA and budget

- **Expected:** about 810 GPU minutes (smoke 2, G1 about 13, cool-down 2 x about 338, extra pass about 68, scoring about 47).
- **Milestones:** G1 done 16:35 Wed; pass 1 about 22:15 Wed; `SM210 cool-down done` about 03:55 Thu 12-10; **`SM210 DONE` about 05:45-06:30 Thu 12-10** (later if a quiet window or another ticket interleaves).
- **Hard cap:** 840 GPU minutes (`BUDGET_TOTAL`, 14 hours). A ticket that would cross it stops the launcher with `SM210 STOP` ("STOP: GPU budget: ..."): finished steps are kept, and a relaunch with `BUDGET_TOTAL=<minutes>` (main session's OK) resumes.
- **8k 10-epoch ETA:** unchanged (no epoch-trainer change; Small 57.4 h, deterministic mode on).

## Wait (background, wakes only on a NEW end line)

First check it has not already ended: `tail -2 C:/Users/jonat/workspace/wt/sm210/artifacts/small-model/sm210/gpu/launch-sm210-gpu.log`. Then (Bash, `run_in_background: true`):

```bash
L=C:/Users/jonat/workspace/wt/sm210/artifacts/small-model/sm210/gpu/launch-sm210-gpu.log; n0=$(wc -l < $L); until tail -n +$((n0 + 1)) $L | grep -qE 'SM210 (DONE|STOP)[[:space:]]*$'; do sleep 300; done; tail -14 $L
```

## Resume (after a STOP, a reboot or a dead launcher; finished steps are skipped)

- **What is kept:**
  - `gpu/smoke-ok`, `gpu/smoke-trainer-*-ok`, `gpu/g1-done`, `gpu/control`;
  - cool-down passes: a complete pass is skipped; an unfinished one resumes from its last snapshot (every 400 users; SM207's `cool` function);
  - the finished extra pass (`result.json` status complete);
  - scored users (the scorer skips users that already have a row).
- **What restarts:** an unfinished extra pass restarts from scratch (about 68 min); a G1 that did not finish reruns (about 13 min).
- **Before relaunching:**
  - check that no sm210 process is alive (PowerShell: `Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*sm210*' } | Select ProcessId, Name, CommandLine`);
  - check the queue (`C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py status`);
  - remove `gpu/STOP` if present.
- **Relaunch** (PowerShell):

```powershell
$si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0}; Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='"C:\Program Files\Git\usr\bin\bash.exe" -c "export PATH=/usr/bin:/mingw64/bin:$PATH; bash C:/Users/jonat/workspace/wt/sm210/artifacts/small-model/sm210/launch-sm210-gpu.sh >> C:/Users/jonat/workspace/wt/sm210/artifacts/small-model/sm210/gpu/launch-sm210-gpu.nohup 2>&1"'; ProcessStartupInformation=$si}
```

(Without the `>> ... 2>&1` redirect the hidden bash hangs before its first line. The launcher refuses to start if any `sm210_*.py`, the launcher or `design.md` has uncommitted edits: editing `HANDOFF.md` / `RESULT.md` is fine.)

- **Stop between tickets:** `touch C:/Users/jonat/workspace/wt/sm210/artifacts/small-model/sm210/gpu/STOP`. A running cool-down pass snapshot-stops at the next user boundary; a running extra pass or scoring finishes its ticket; no new ticket starts. A queue cancel does not stop the launcher.
- **If the GPU smoke or G1 fails:** read `gpu/check-gpu-sm210.json` and `C:/Users/jonat/workspace/wt/sm210/work/sm210-gpu-check/*.log`, or `gpu/check-ctl-sm210.json`; fix nothing in source; report.

## Read-out (fresh Sonnet agent, medium effort; after `SM210 DONE` or `SM210 STOP`)

1. **Sync the branch:** `cd C:/Users/jonat/workspace/wt/sm210 && git fetch && git merge --ff-only origin/sm210`.
2. **Read the end of the log:** `tail -40 artifacts/small-model/sm210/gpu/launch-sm210-gpu.log`.
   - If `SM210 STOP`: report the `STOP:` cause.
   - Resume (above) only if the cause is transient (memory, a dead process, a reboot, a quiet window), not a failed check, smoke or budget cap (a budget stop needs the main session's OK for a higher `BUDGET_TOTAL`).
   - Fix nothing in source.
3. **Read the `report exit` line:** 0 = decided, 2 = pending.
   - To rerun by hand: `cd artifacts/small-model/sm210 && OMP_NUM_THREADS=2 C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe -X utf8 sm210_report.py report`.
   - If pending: read `rule.x2.sets.<set>.rule_users` / `nonfinite_users` in `sm210-result.json`. Users that run out of memory in every pass are expected on the decisive set (SM195 to SM209: the same 4 longest users, 761 of 765, the control rows lack them too); the minimum is 743. For other missing users, rerun the launcher once (Resume) and report.
4. **Write `RESULT.md`** from `sm210-result.json` / `sm210-result.md`:
   - **The question:** on Tiny, the session-aware teacher plus the extra pass at curve weight 2 (SM209 arm X2) beat the next-family Tiny two-head by about 0.09% instant with the curve unchanged. Does the same recipe beat the next-family Small two-head (SM195 th-ctl, SM197's `sth`)?
   - **The arm in plain sentences:** "Small two-head with the session-aware teacher plus the extra pass at curve weight 2 (SM210 arm X2)": SM185's Small two-head cool-down with the teacher Big with session inputs (SM187) (SM207 arm T for Small), then SM195 th-ctl's extra pass with the curve loss weighted twice. One seed (two do not fit in 14 GPU hours).
   - **The control:** G1 (`gpu/check-ctl-sm210.json`: bitwise or near over SM195 th-ctl's first 1,000 users; lines identical, max deviation) and that the rule used SM195 th-ctl's committed rows either way (a partial rerun is not scored; design.md "G1").
   - **The rule** in plain sentences (design.md "Rule"): one head gains (<= -0.02%, CI upper < 0) on all three sets (732 REF, 732 F6, decisive REF), the other no worse (<= +0.02%, CI upper <= +0.05%); the D-1207-01 flag (gain >= 0.05% on the 732 set at REF). Say that F6 is Small's shipped format and replaces SM209's T24.
   - **A table** (732 REF, 732 F6, decisive REF): users, control LogLoss, arm LogLoss, change and 95% CI per head, users better / worse; then the verdict and the stopping-rule flag.
   - **Report only:** X2 vs Small two-head with session inputs (SM185); the format cost F6 vs REF; cards with 128+ answers (if present); the comparison with SM209 arm X2 on Tiny (-0.0897% instant, -0.0028% curve on 732 REF).
   - **Costs:** none in the app. Training reviews/s, minutes and peak memory of the two cool-down passes vs SM185's (28,777 / 28,684 reviews/s, 337 / 338 min) and of the extra pass vs SM195 th-ctl's (36,894 reviews/s, 68.0 min, 8,119 MiB), with ratios; GPU minutes in total (cap 840).
   - **Next step:**
     - If GO: X2 replaces `sth` as the next family's Small two-head; export it together with Tiny's SM209 arm X2 (answer-time head refit; the fork changes once), as D-1209-03 planned.
     - If NO GO: say which set and head failed; the next family keeps `sth` for Small (Tiny's X2 can still ship alone).
   - **Style:** every model as "plain name (ID)". Say "%", never "points". Full plain sentences.
5. **Update the Status at the top of this file, then commit.**
   - **Add with `git add -f`** (in `artifacts/small-model/sm210/`):
     - `RESULT.md`, `HANDOFF.md`, `sm210-result.json`, `sm210-result.md`;
     - `gpu/check-gpu-sm210.json`, `gpu/check-ctl-sm210.json`, `gpu/g1.out`, `gpu/g1-done`, `gpu/control`, `gpu/smoke-ok`, `gpu/smoke-trainer-sm210-th-t187-p1-ok`;
     - `gpu/sm210-rows-*.jsonl` (the rows the report reads), `gpu/gpu-minutes.jsonl`;
     - `gpu/launch-sm210-gpu.log`, `gpu/launch-sm210-gpu.nohup`, `gpu/smoke.out`, `gpu/train-sm210-g1.out`;
     - `gpu/train-sm210-*.out`, `gpu/train-sm210-x2-result.json`, `gpu/score.out` (each < 20 MB, else its last 2,000 lines);
     - `gpu/report.out`;
     - and copies of the two cool-down `result.json` files: `cp C:/Users/jonat/workspace/wt/sm179-run/artifacts/small-model/sm210-th-t187-p1/expertium/E89-F65e-F77a/result.json gpu/train-sm210-th-t187-p1-result.json` (same for p2).
   - The control rows the report reads are already committed (`origin/sm195`, `origin/sm185`, `origin/sm186`); nothing else to copy.
   - **Never commit** `work/`, `data/`, `.npz`, `.pth`, the run-tree folders, `.claude/` or `docs/GPU_OPTIMIZATIONS_LOG.md`, and never use `git add -A`. Do not edit `pages/` or `docs/decisions/` (the main session does that).
   - **Identity:** `git -c user.name="Jonathan Schoreels" -c user.email="jonathan.schoreels@gmail.com" commit`, with the message ending in a blank line + `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`.
   - **Push:** `git fetch && git merge origin/sm210` right before `git push origin sm210`. No force-push, no hook bypass, no GitHub comments.
6. **Report to the main session:**
   - the verdict and its stopping-rule flag;
   - the change with CI per set and head;
   - G1 and the control used;
   - the training speed ratios and GPU minutes;
   - the commit.
