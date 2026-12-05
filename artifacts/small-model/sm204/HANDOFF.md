# The teacher only where it helps (SM204, idea from 7huig, issue #2): handoff

Branch `sm204`, worktree `C:/Users/jonat/workspace/wt/sm204`. Design and pre-registered rule: `design.md`.

Run trees (do not edit `scripts/`, `expertium/` or `rwkv/` of any of them while the launcher runs):
- **Arm I:** SM183's run tree `C:/Users/jonat/workspace/wt/sm179-run` (`cd220759`, unchanged).
- **Arm C:** `C:/Users/jonat/workspace/wt/sm204-run` (branch `sm204-run`, `2c944cef` = `cd220759` + the opt-in distillation `"heads": "curve"` switch in `scripts/expertium_options.py`).
- **Scoring:** SM197's tree `C:/Users/jonat/workspace/wt/sm195-run` (`7b7a86c7`).

## Status

- **RUNNING.** Launcher `launch-sm204-gpu.sh` LAUNCHED Sat 12-05 14:36 (detached, WMI hidden, WMI pid 42676; launch commit `2adec45c`).
- **Arms:**
  - **I** (`io-lo`): six-layer Tiny Instant-Only with session inputs, SM183's cool-down without the teacher (SM99), against the committed SM183 Instant-Only model.
  - **C** (`th-kc`): six-layer Tiny two-head with session inputs, SM183's cool-down with the teacher (SM91s2) on the curve head only (instant on hard labels), against the committed SM183 two-head model.
  - Order: I, then C.
- **Rule:** free change. The instant change must be at most -0.02% with the CI upper bound below 0 on the 732 set at REF, the 732 set at T24 and the decisive users at REF. Arm C must also keep the curve at most +0.02% with the CI upper bound at most +0.05% on the same three.
- **CPU proofs P0-P5:** `check-cpu-sm204.json` ALL OK.
  - The default path of `wt/sm204-run` is bit-identical to `wt/sm179-run` (loss, terms, gradients) on both chains.
  - Arm I's loss is the hard-label loss bit for bit.
  - Arm C's curve terms are the teacher-mix terms bit for bit, and its instant term is the hard-label term bit for bit (CPU).
  - The users are clean against `tiers.json`, and the report selftests reproduce SM197 and SM189.
- **Trainer smoke PASSED** 14:36 (`sm204-io-lo-p1`, 2 users x 512 reviews, 15 s).
- **G1 PASSED** 14:45 (`gpu/check-ctl-io-sm204.json`): `wt/sm179-run` retrained SM183's Instant-Only teacher cool-down to its 400-user snapshot bit for bit (1,189 updates, all 210 master and 368 optimizer tensors, and the per-update log equal). So the committed SM183 Instant-Only model is what a matched retrain gives.
- **Scorer smoke PASSED** 14:46 (`gpu/check-gpu-sm204.json`). S2 reproduced the committed rows exactly (max difference 0.0) for SM183 Instant-Only (732 REF, 732 T24, decisive REF) and SM183 two-head (732 REF, T24). S3 (report only) reproduced `sm189tio`'s SM189 rows exactly too.
- **Arm I pass 1** (`sm204-io-lo-p1`) started 14:46:57: about 61,000 reviews/s in its first minute, 7.8 GB on the GPU in total.
- **Still to come:** arm C's trainer smoke and G1c (the `wt/sm204-run` default path on the GPU) run after arm I's scoring.

## Log and outputs

- **Log:** `C:/Users/jonat/workspace/wt/sm204/artifacts/small-model/sm204/gpu/launch-sm204-gpu.log`. Every line is prefixed `[sm204 MM-DD HH:MM:SS]`. Patterns:
  - done `SM204 DONE`;
  - stopped or failed `SM204 STOP` (the cause is on an earlier line starting `STOP:`);
  - arm I's interim read-out `SM204 I scored: ...`;
  - `control reproduction (io, G1 ...): pass|fail` and `control reproduction (th, G1c ...): pass|fail`.
- **Files in `gpu/`:**
  - raw stdout `launch-sm204-gpu.nohup`;
  - smokes `smoke.out`, `check-ctl-io-sm204.json` (G1), `check-ctl-th-sm204.json` (G1c), `check-gpu-sm204.json` (scorer S2 / S3);
  - cool-down passes `train-sm204-*.out`;
  - scorer `score.out`;
  - near-bar check `near.out`;
  - GPU minutes `gpu-minutes.jsonl`;
  - reports `report-interim.out` and `report.out`.
- **Checkpoints** (untracked):
  - arm I `C:/Users/jonat/workspace/wt/sm179-run/artifacts/small-model/sm204-io-lo-p{1,2}/expertium/E89-F65e-F77a/master.pth`;
  - arm C `C:/Users/jonat/workspace/wt/sm204-run/artifacts/small-model/sm204-th-kc-p{1,2}/expertium/E89-F65e-F77a/master.pth`.
- **Rows:** `gpu/sm204-rows-732.jsonl` (labels `io-lo|th-kc[-s2]/w8+s8hx8|w8+lr2.16.4q8x8@e2s-query`) and `gpu/sm204-rows-decisive.jsonl` (REF).

## ETA and budget

- **First seeds:** about 715 GPU minutes, 2 x 2 cool-down passes of about 150 min each plus scoring and smokes.
  - `SM204 I scored` about 20:00-21:00 Sat 12-05;
  - `SM204 DONE` about 02:30-03:30 Sun 12-06 without a second seed.
- **A second seed** (near the bar only) adds about 340 min per arm: about 08:30-09:30 Sun with one, about 14:30-15:30 with two.
- **Hard cap:** 1,620 GPU minutes (`BUDGET_TOTAL`).

## Wait (background, wakes only on a NEW end line)

First check it has not already ended: `tail -2 C:/Users/jonat/workspace/wt/sm204/artifacts/small-model/sm204/gpu/launch-sm204-gpu.log`. Then (Bash, `run_in_background: true`):

```bash
L=C:/Users/jonat/workspace/wt/sm204/artifacts/small-model/sm204/gpu/launch-sm204-gpu.log; n0=$(wc -l < $L); until tail -n +$((n0 + 1)) $L | grep -qE 'SM204 (DONE|STOP)[[:space:]]*$'; do sleep 300; done; tail -8 $L
```

(To read arm I early, replace the pattern with `'SM204 I scored|SM204 (DONE|STOP)[[:space:]]*$'`.)

## Resume (after a STOP, a reboot or a dead launcher; finished steps are skipped)

- **What is kept:** cool-down passes resume from their last 400-user snapshot. `gpu/smoke-trainer-*-ok`, `gpu/g1-io-done`, `gpu/g1-th-done`, `gpu/smoke-ok` and the scored users are kept.
- **Before relaunching:** check that no sm204 process is alive (PowerShell: `Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*sm204*' } | Select ProcessId, Name`), and remove `gpu/STOP` if present.
- **Relaunch** (PowerShell):

```powershell
$si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0}; Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='"C:\Program Files\Git\usr\bin\bash.exe" -c "export PATH=/usr/bin:/mingw64/bin:$PATH; bash C:/Users/jonat/workspace/wt/sm204/artifacts/small-model/sm204/launch-sm204-gpu.sh >> C:/Users/jonat/workspace/wt/sm204/artifacts/small-model/sm204/gpu/launch-sm204-gpu.nohup 2>&1"'; ProcessStartupInformation=$si}
```

(Without the `>> ... 2>&1` redirect the hidden bash hangs before its first line.)

- **Stop between tickets:** `touch C:/Users/jonat/workspace/wt/sm204/artifacts/small-model/sm204/gpu/STOP`. A running cool-down pass snapshot-stops at the next user boundary. A queue cancel does not stop the launcher.
- **Queue status:** `C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py status`.
- **If G1 fails** (`STOP: G1 failed`): read `gpu/check-ctl-io-sm204.json`, do not resume, and report to the main session (it decides whether to retrain the teacher-on control).
- **If G1c fails:** arm I's result stands. Read `gpu/check-ctl-th-sm204.json` and report; do not resume arm C.
- **If the scorer smoke fails:** read `gpu/check-gpu-sm204.json` and `C:/Users/jonat/workspace/wt/sm204/work/sm204-gpu-check/*.log`. A numeric-tolerance failure of S2 (a little over 2e-5 at REF or 2e-4 at T24) is diagnosed as SM201 did (`wt/sm201/artifacts/small-model/sm201/sm201_s3_floor.py`) before any tolerance change, which goes into design.md with the evidence.

## Read-out (fresh Sonnet agent, medium effort; after `SM204 DONE` or `SM204 STOP`)

1. Sync the branch: `cd C:/Users/jonat/workspace/wt/sm204 && git fetch && git merge --ff-only origin/sm204`.
2. Read the end of the log: `tail -40 artifacts/small-model/sm204/gpu/launch-sm204-gpu.log`.
   - If `SM204 STOP`: report the `STOP:` cause. Resume (above) only if it is transient (memory, a dead process, a reboot, a quiet window), not a failed G1, G1c, smoke or proof. Fix nothing in source.
   - If the STOP came after `SM204 I scored`, arm I can still be read out (step 3), with arm C pending.
3. Read the `report exit` line: 0 = decided, 2 = pending.
   - To rerun by hand: `cd artifacts/small-model/sm204 && OMP_NUM_THREADS=2 C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe -X utf8 sm204_report.py report` (and `sm204_report.py stream` for the update-stream check).
   - If pending: read `rule.<I|C>.sets.<set>.rule_users` / `nonfinite_users` in `sm204-result.json`. For missing users, rerun the launcher once (Resume) and report.
4. Write `RESULT.md` from `sm204-result.json` / `sm204-result.md`:
   - **Credit and background:** credit 7huig (GitHub issue #2) as the idea source. Give SM203's finding as the background: the labels-only cool-down (SM203) gave instant -0.25% but curve +0.06% / +0.10%.
   - **The arms in plain sentences:**
     - Arm I: six-layer Tiny Instant-Only with session inputs, cooled down without the teacher (SM204), against six-layer Tiny Instant-Only with session inputs (SM183).
     - Arm C: six-layer Tiny two-head with session inputs, teacher on the curve head only (SM204), against six-layer Tiny two-head with session inputs (SM183).
   - **The rule** in plain sentences (above), and "matched recipe, control not retrained in the same run" with the G1 and G1c results (`gpu/check-ctl-io-sm204.json`, `gpu/check-ctl-th-sm204.json`).
   - **Arm I:** an **instant table**: set / format, users, control LogLoss, arm LogLoss, change, 95% CI, better / worse, seeds. Then the verdict.
   - **Arm C:** a **both-heads table** (instant and curve rows per set / format, same columns). Then the verdict.
   - **Report only:**
     - arm I vs the next-family Tiny Instant-Only (SM183 + SM189 extra pass, `sm189tio`), instant: would it replace `sm189tio`?
     - arm C vs the labels-only cool-down (SM203), both heads: how much curve came back, and how much instant was lost;
     - arm C vs six-layer Tiny two-head with session inputs + one extra pass (SM183, SM197; `sm197tth`);
     - format cost T24 vs REF for each model;
     - 128+ answers (if the rows carry prior buckets; SM203's did not);
     - users better / worse;
     - the update-stream check (the same stream as SM183 on every update, other losses);
     - the teacher entry in `result.json` (none for I, `heads: curve` for C);
     - each seed alone (if two).
   - **Costs:** none in the app. Training reviews/s and minutes of each pass vs SM183's (Instant-Only 64,833 / 64,853 reviews/s, 149.6 min each; two-head 64,866 / 64,479, 149.5 / 150.4 min) and the ratio, peak memory, and GPU minutes in total and per arm.
   - **Next step:**
     - If I is GO: the next family's Tiny Instant-Only could use a labels-only cool-down; whether the extra pass is still added is the main session's call.
     - If C is GO: the next family's Tiny two-head could keep the teacher on the curve only (needs `sm204-run`'s switch merged).
     - If NO GO: say which head failed.
   - **Style:** every model as "plain name (ID)", e.g. six-layer Tiny Instant-Only with session inputs (SM183). Say "%", never "points". Full plain sentences.
5. Update the Status at the top of this file, then commit.
   - **Add with `git add -f`** (in `artifacts/small-model/sm204/`):
     - `RESULT.md`, `HANDOFF.md`, `sm204-result.json`, `sm204-result.md`;
     - `gpu/check-ctl-io-sm204.json`, `gpu/check-ctl-th-sm204.json`, `gpu/check-gpu-sm204.json`;
     - `gpu/smoke-trainer-*-ok`, `gpu/g1-*-done`, `gpu/smoke-ok`;
     - `gpu/sm204-rows-*.jsonl`, `gpu/gpu-minutes.jsonl`;
     - `gpu/launch-sm204-gpu.log`, `gpu/launch-sm204-gpu.nohup`, `gpu/smoke.out`;
     - `gpu/train-*.out` (each < 20 MB, else its last 2,000 lines), `gpu/score.out` (if < 20 MB, else its last 2,000 lines);
     - `gpu/near.out`, `gpu/report*.out`.
   - **Never commit** `work/`, `data/`, `.npz`, `.pth`, the run-tree folders, `.claude/` or `docs/GPU_OPTIMIZATIONS_LOG.md`, and never use `git add -A`. Do not edit `pages/` or `docs/decisions/` (the main session does that).
   - **Identity:** `git -c user.name="Jonathan Schoreels" -c user.email="jonathan.schoreels@gmail.com" commit`, with the message ending in a blank line + `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
   - **Push:** `git fetch && git merge origin/sm204` right before `git push origin sm204`. No force-push, no hook bypass. No GitHub comments (do not reply to issue #2).
6. Report to the main session: both verdicts, the change with CI per set and head, the seeds, G1 / G1c, training speed ratios, GPU minutes, and the commit.
