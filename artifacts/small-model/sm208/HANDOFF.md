# Big cool-down without the review type (SM208): handoff

Branch `sm208`, worktree `C:/Users/jonat/workspace/wt/sm208`. Design and pre-registered rule: `design.md`.

Run trees (do not edit `scripts/`, `expertium/` or `rwkv/` of either while the launcher runs):
- **Training:** SM187's run tree `C:/Users/jonat/workspace/wt/sm179-run` (`cd220759`, unchanged).
- **Scoring:** SM206's scorer tree `C:/Users/jonat/workspace/wt/sm206-run` (`b4522fe9` = SM187's `sm187-run` `05c20ad5` + the opt-in `SM206_ZERO_INPUTS`).

## Status

- **DONE (read out; STOP was the pending min-users check, not rerun by decision).** Verdict NO GO; see `RESULT.md`.

- **RUNNING** since Tue 12-08 15:47:56 (WMI-launched bash PID 10920, commit `3c427bc5`). Nothing else was in the GPU queue at launch.
  - 15:48:10 trainer smoke of `sm208-big-z22` ok (2 updates, 1,024 reviews, 11.2 s).
  - 15:48:10 G1 training of `sm208-big-ctlcheck` started (queue ticket 002370); its first update equals SM187's (same loss 1.0368626117706299, gradient norm, labels, learning rate). The scorer smoke follows G1 (about 16:30).
- **CPU proofs:** `check-cpu-sm208.json` ALL OK (P0-P5).
- **Arm:** Big two-head with session inputs (SM187)'s epoch repeated with input 22 (the review type) zeroed in training and at scoring (`z22`), against the committed Big two-head with session inputs (SM187). Big Instant-Only (SM188) is not run (budget; design.md).
- **Control:** SM187 itself if G1 passes (its epoch reproduced bit for bit to 400 users); otherwise the launcher trains the matched control arm `ctl` (pre-approved, about +530 min).

## Log and outputs

- **Log:** `C:/Users/jonat/workspace/wt/sm208/artifacts/small-model/sm208/gpu/launch-sm208-gpu.log`. Every line is prefixed `[sm208 MM-DD HH:MM:SS]`. Patterns:
  - done `SM208 DONE`; stopped or failed `SM208 STOP` (the cause is on an earlier line starting `STOP:`);
  - `control reproduction (G1, ...): pass|fail`;
  - `smoke: {...}` after the scorer smoke;
  - `sm208-big-z22 complete: ... reviews/s ...` after the epoch;
  - first-seed read-out `SM208 scored: **Verdict: ...**`;
  - `near-bar check exit N ... SECOND_SEED=z22|none`, and `SECOND SEED DUE, NOT RUN: ...` if it is due but does not fit.
- **Files in `gpu/`:** raw stdout `launch-sm208-gpu.nohup`; `smoke.out`, `check-gpu-sm208.json`, `check-ctl-sm208.json`, `g1-done`, `smoke-trainer-ok`, `smoke-ok`; epochs `train-sm208-big-*.out`; scorer `score.out`; rows `sm208-rows-732.jsonl` (labels `z22|z22s2|sm187-big-ses|ctl/<REF|T24|F6>@e2s-query`) and `sm208-rows-decisive.jsonl` (REF); `gpu-minutes.jsonl`; `report-interim.out`, `near.out`, `report.out`.
- **Checkpoints** (untracked, never commit): `C:/Users/jonat/workspace/wt/sm179-run/artifacts/small-model/sm208-big-{z22,ctlcheck,ctl,z22s2}/expertium/big-showtime/`.

## ETA and budget

- **First seed:** about 620 GPU minutes. G1 about 17:15 Tue 12-08; the epoch (SM187: 415.5 min) ends about 00:30 Wed; **`SM208 scored` / `SM208 DONE` about 03:00 Wed 12-09**.
- **A second seed** (near the bar only) or **the control arm** (G1 failed only): about +520-530 min, done about 12:00 Wed 12-09.
- **Hard cap:** 1,200 GPU minutes (`BUDGET_TOTAL`).

## Wait (background, wakes only on a NEW end line)

First check it has not already ended: `tail -2 C:/Users/jonat/workspace/wt/sm208/artifacts/small-model/sm208/gpu/launch-sm208-gpu.log`. Then (Bash, `run_in_background: true`):

```bash
L=C:/Users/jonat/workspace/wt/sm208/artifacts/small-model/sm208/gpu/launch-sm208-gpu.log; n0=$(wc -l < $L); until tail -n +$((n0 + 1)) $L | grep -qE 'SM208 (DONE|STOP)[[:space:]]*$'; do sleep 300; done; tail -12 $L
```

(To read the first seed early, use the pattern `'SM208 scored|SM208 (DONE|STOP)[[:space:]]*$'`.)

## Resume (after a STOP, a reboot or a dead launcher; finished steps are skipped)

- **What is kept:** the epoch resumes from its last 50-user snapshot (`expertium_decay` run on the same folder; a resumed folder gets `attempts/`). Scored users are kept (the scorer skips users with a row). `gpu/smoke-trainer-ok`, `gpu/g1-done`, `gpu/smoke-ok` are kept.
- **If a reboot hit during G1** (before `gpu/g1-done` exists, ticket "train sm208-big-ctlcheck"): a resumed control check may not be bit-exact and G1 would then read as failed, which triggers the 530-minute control arm. Report this to the main session before relaunching instead of relaunching blindly.
- **Before relaunching:** check that no sm208 process is alive (PowerShell: `Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*sm208*' } | Select ProcessId, Name, CommandLine`), and remove `gpu/STOP` if present.
- **Relaunch** (PowerShell):

```powershell
$si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0}; Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='"C:\Program Files\Git\usr\bin\bash.exe" -c "export PATH=/usr/bin:/mingw64/bin:$PATH; bash C:/Users/jonat/workspace/wt/sm208/artifacts/small-model/sm208/launch-sm208-gpu.sh >> C:/Users/jonat/workspace/wt/sm208/artifacts/small-model/sm208/gpu/launch-sm208-gpu.nohup 2>&1"'; ProcessStartupInformation=$si}
```

(Without the `>> ... 2>&1` redirect the hidden bash hangs before its first line.)

- **Stop between tickets:** `touch C:/Users/jonat/workspace/wt/sm208/artifacts/small-model/sm208/gpu/STOP`. A running epoch snapshot-stops at the next user boundary; a running scorer ends its ticket. A queue cancel does not stop the launcher.
- **Queue status:** `C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py status`.
- **If the scorer smoke fails:** read `gpu/check-gpu-sm208.json` and `C:/Users/jonat/workspace/wt/sm208/work/sm208-gpu-check/*.log`. Fix nothing in source; report.

## Read-out (fresh Sonnet agent, medium effort; after `SM208 DONE` or `SM208 STOP`)

1. Sync the branch: `cd C:/Users/jonat/workspace/wt/sm208 && git fetch && git merge --ff-only origin/sm208`.
2. Read the end of the log: `tail -40 artifacts/small-model/sm208/gpu/launch-sm208-gpu.log`.
   - If `SM208 STOP`: report the `STOP:` cause. Resume (above) only if it is transient (memory, a dead process, a reboot, a quiet window), not a failed check or smoke. Fix nothing in source.
3. Read the `report exit` line: 0 = decided, 2 = pending.
   - To rerun by hand: `cd artifacts/small-model/sm208 && OMP_NUM_THREADS=2 C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe -X utf8 sm208_report.py report`.
   - If pending: read `cells.<cell>.rule_users` / `nonfinite_users` / `missing` in `sm208-result.json`. For missing users, rerun the launcher once (Resume) and report.
4. Write `RESULT.md` from `sm208-result.json` / `sm208-result.md`:
   - **The question:** can Big two-head ignore the review type (input 22) like Small and Tiny? SM206 measured +3.03% instant / +6.90% curve when it is zeroed at evaluation only, an overstatement because zero means "ordinary review" and the model never learned without it.
   - **The arm in plain sentences:** Big two-head with session inputs (SM187)'s epoch repeated with input 22 zeroed in training and at scoring (SM208), against the committed Big two-head with session inputs (SM187).
   - **The control:** G1 (`gpu/check-ctl-sm208.json`: tensors, updates compared) and what it shows; if it failed, the matched control arm.
   - **The rule** in plain sentences (design.md "Rule").
   - **A table** per cell (732 set REF / T24 / F6, decisive REF): users, control LogLoss, arm LogLoss, change and 95% CI per head, users better / worse, passes; then the verdict.
   - **Report only:** the format cost T24 / F6 vs REF of both models; SM206's evaluation-only cost next to the trained cost; each seed alone (if two).
   - **Costs:** none in the app. Training reviews/s, minutes and peak memory of the arm vs SM187's epoch (14,855 reviews/s, 415.5 min, peak allocated 11,069 MiB) and the ratio; GPU minutes in total (`gpu/gpu-minutes.jsonl`).
   - **Next step:** if GO, the next family's Big two-head can take the zeroed input (fork `architecture.json` `zero_features: [22]`, a re-export), and Big Instant-Only (SM188) would need the same screen (about 1,700 GPU minutes with its control retrained, design.md). If NO GO, say which cell and head failed; Big keeps reading the input.
   - **Style:** every model as "plain name (ID)". Say "%", never "points". Full plain sentences.
5. Update the Status at the top of this file, then commit.
   - **Add with `git add -f`** (in `artifacts/small-model/sm208/`):
     - `RESULT.md`, `HANDOFF.md`, `sm208-result.json`, `sm208-result.md`;
     - `gpu/check-ctl-sm208.json`, `gpu/check-gpu-sm208.json`, `gpu/g1-done`, `gpu/smoke-trainer-ok`, `gpu/smoke-ok`;
     - `gpu/sm208-rows-*.jsonl`, `gpu/gpu-minutes.jsonl`;
     - `gpu/launch-sm208-gpu.log`, `gpu/launch-sm208-gpu.nohup`, `gpu/smoke.out`;
     - `gpu/train-*.out` and `gpu/score.out` (each < 20 MB, else its last 2,000 lines);
     - `gpu/near.out`, `gpu/report*.out`.
   - **Never commit** `work/`, `data/`, `.npz`, `.pth`, the run-tree folders, `.claude/` or `docs/GPU_OPTIMIZATIONS_LOG.md`, and never use `git add -A`. Do not edit `pages/` or `docs/decisions/` (the main session does that).
   - **Identity:** `git -c user.name="Jonathan Schoreels" -c user.email="jonathan.schoreels@gmail.com" commit`, with the message ending in a blank line + `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
   - **Push:** `git fetch && git merge origin/sm208` right before `git push origin sm208`. No force-push, no hook bypass, no GitHub comments.
6. Report to the main session: the verdict, the change with CI per cell and head, G1, the seeds, the training speed ratio, GPU minutes, and the commit.
