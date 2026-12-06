# Does Big read the review type (SM206): handoff

Branch `sm206`, worktree `C:/Users/jonat/workspace/wt/sm206`. Design (report only, no go rule): `design.md`.

Scorer tree: `C:/Users/jonat/workspace/wt/sm206-run` (branch `sm206-run`, `b4522fe9` = `05c20ad5` (`wt/sm187-run`) + the opt-in `SM206_ZERO_INPUTS` in `scripts/small_model_heldout.py`). Do not edit its `scripts/`, `rwkv/` or `expertium/` while the launcher runs.

## Status

- **WAITING** since Sun 12-06 about 12:15. The launcher is detached and waits for `SM205 DONE|STOP` in `C:/Users/jonat/workspace/wt/sm205/artifacts/small-model/sm205/gpu/launch-sm205-gpu.log`, then for `sm206_wait.py idle` = IDLE.
- **CPU proofs:** `check-cpu-sm206.json` ALL OK (Z0-Z3).
- **The SM207 launcher** (branch `sm207`) waits for this launcher's `SM206 DONE|STOP`.

## Log and outputs

- **Log:** `C:/Users/jonat/workspace/wt/sm206/artifacts/small-model/sm206/gpu/launch-sm206-gpu.log`. Every line is prefixed `[sm206 MM-DD HH:MM:SS]`. Patterns:
  - done `SM206 DONE`;
  - stopped or failed `SM206 STOP` (the cause is on an earlier line starting `STOP:`);
  - `SM206 gate passed` when the waiting ends.
- **Files in `gpu/`:**
  - raw stdout `launch-sm206-gpu.nohup`;
  - smoke `smoke.out`, `check-gpu-sm206.json`;
  - scorer `score.out`;
  - GPU minutes `gpu-minutes.jsonl`;
  - report `report.out`.
- **Rows:** `gpu/sm206-rows-732.jsonl` (labels `sm187z22|sm188z22/w8+s8hx8@e2s-query`, field `zero_inputs: [22]`). The unchanged models are the committed rows on `origin/sm187` and `origin/sm188`.

## ETA and budget

- **GPU minutes:** about 40-45 (smoke 10, two scorings of about 15 each); cap 120 (`BUDGET_TOTAL`). SM207 has 1,980, so the two screens together are capped at 2,100.
- **ETA:** SM205 should end about 20:30-21:00 Sun 12-06, so `SM206 DONE` about 21:30-22:00 Sun.

## Wait (background, wakes only on a NEW end line)

First check it has not already ended: `tail -2 C:/Users/jonat/workspace/wt/sm206/artifacts/small-model/sm206/gpu/launch-sm206-gpu.log`. Then (Bash, `run_in_background: true`):

```bash
L=C:/Users/jonat/workspace/wt/sm206/artifacts/small-model/sm206/gpu/launch-sm206-gpu.log; n0=$(wc -l < $L); until tail -n +$((n0 + 1)) $L | grep -qE 'SM206 (DONE|STOP)[[:space:]]*$'; do sleep 300; done; tail -8 $L
```

## Resume (after a STOP, a reboot or a dead launcher; finished steps are skipped)

- **What is kept:** `gpu/smoke-ok` and the scored users.
- **Before relaunching:** check that no sm206 process is alive (PowerShell: `Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*sm206*' } | Select ProcessId, Name`), and remove `gpu/STOP` if present.
- **Relaunch** (PowerShell):

```powershell
$si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0}; Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='"C:\Program Files\Git\usr\bin\bash.exe" -c "export PATH=/usr/bin:/mingw64/bin:$PATH; bash C:/Users/jonat/workspace/wt/sm206/artifacts/small-model/sm206/launch-sm206-gpu.sh >> C:/Users/jonat/workspace/wt/sm206/artifacts/small-model/sm206/gpu/launch-sm206-gpu.nohup 2>&1"'; ProcessStartupInformation=$si}
```

(Without the `>> ... 2>&1` redirect the hidden bash hangs before its first line.)

- **Stop between tickets:** `touch C:/Users/jonat/workspace/wt/sm206/artifacts/small-model/sm206/gpu/STOP`. A running scoring finishes its ticket. A queue cancel does not stop the launcher.
- **Queue status:** `C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py status`.
- **If the GPU smoke fails:** read `gpu/check-gpu-sm206.json` and `C:/Users/jonat/workspace/wt/sm206/work/sm206-gpu-check/*.log`. Fix nothing in source and report.

## Read-out (fresh Sonnet agent, medium effort; after `SM206 DONE` or `SM206 STOP`)

1. Sync the branch: `cd C:/Users/jonat/workspace/wt/sm206 && git fetch && git merge --ff-only origin/sm206`.
2. Read the end of the log: `tail -30 artifacts/small-model/sm206/gpu/launch-sm206-gpu.log`.
   - If `SM206 STOP`: report the `STOP:` cause. Resume (above) only if it is transient (memory, a dead process, a reboot, a quiet window), not a failed smoke or proof. Fix nothing in source.
3. Read the `report exit` line: 0 = complete, 2 = pending.
   - To rerun by hand: `cd artifacts/small-model/sm206 && OMP_NUM_THREADS=2 C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe -X utf8 sm206_report.py report`.
   - If pending: read `comparisons.<model>.rule_users` / `nonfinite_users` in `sm206-result.json`. 716 users is complete: the 7 longest 732-set users never fit Big in GPU memory.
4. Write `RESULT.md` from `sm206-result.json` / `sm206-result.md`:
   - **The question** in plain sentences. Input 22 is the review type (learning, review, relearning, filtered) on the after-answer rows. Small and Tiny zero it; Big reads it. Here it is zeroed at evaluation only.
   - **Report only, no go rule.** Say why: this overstates the cost of a retrain without the input, because the model never learned to do without it.
   - **A table:** model / head / users / unchanged LogLoss / zeroed LogLoss / change / 95% CI / users better / worse / 128+ answers. Rows: Big with session inputs (SM187) instant and curve; Big Instant-Only with session inputs (SM188) instant (and its curve, marked report only: an Instant-Only cool-down does not train the curve head).
   - **The GPU smoke** (`gpu/check-gpu-sm206.json`: the switch unset reproduces the committed rows) and the CPU proofs (`check-cpu-sm206.json`: unset = the old scorer bit for bit; the switch changes column 22 only).
   - **GPU minutes** (`gpu/gpu-minutes.jsonl`).
   - **Reading:** a large cost (for example several % on either head) says Big relies on the review type and a retrain without it is worth a screen; a small cost says it barely uses it.
   - **Style:** every model as "plain name (ID)". Say "%", never "points". Full plain sentences.
5. Update the Status at the top of this file, then commit.
   - **Add with `git add -f`** (in `artifacts/small-model/sm206/`): `RESULT.md`, `HANDOFF.md`, `sm206-result.json`, `sm206-result.md`, `gpu/check-gpu-sm206.json`, `gpu/smoke-ok`, `gpu/sm206-rows-732.jsonl`, `gpu/gpu-minutes.jsonl`, `gpu/launch-sm206-gpu.log`, `gpu/launch-sm206-gpu.nohup`, `gpu/smoke.out`, `gpu/score.out` (if < 20 MB, else its last 2,000 lines), `gpu/report.out`.
   - **Never commit** `work/`, `data/`, `.npz`, `.pth`, `.claude/` or `docs/GPU_OPTIMIZATIONS_LOG.md`, and never use `git add -A`. Do not edit `pages/` or `docs/decisions/` (the main session does that).
   - **Identity:** `git -c user.name="Jonathan Schoreels" -c user.email="jonathan.schoreels@gmail.com" commit`, with the message ending in a blank line + `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
   - **Push:** `git fetch && git merge origin/sm206` right before `git push origin sm206`. No force-push, no hook bypass, no GitHub comments.
6. Report to the main session: the change with CI per model and head, the users, the GPU minutes, and the commit.
