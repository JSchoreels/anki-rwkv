# Speed checks 0093: handoff

Branch `speed-0093`, worktree `C:/Users/jonat/workspace/wt/speed-0093`, folder `artifacts/diagnostics/speed-0093/`. Design and arms: `design.md`. Ledger rows F05, F22, F94, F95 and the dated note at the end of `docs/GPU_OPTIMIZATIONS.md` (this branch).

- **Run tree:** `C:/Users/jonat/workspace/wt/speed-run` (branch `speed-run` = `cd220759`, unchanged; do not edit `scripts/`, `expertium/`, `rwkv/` while the launcher runs). Run folders (untracked, never commit): `wt/speed-run/artifacts/small-model/speed0093-{tiny,small}-{C,T,A,N}-b{1..6}/`.
- **Scorer tree:** `C:/Users/jonat/workspace/wt/sm195-run` (`7b7a86c7`, read only).
- **F05:** settled on the CPU, no GPU run (design.md "F05").

## Status

- **DONE 12-09 02:54, read out (see RESULT.md).** Earlier: WAITING since Tue 12-08 19:41:47 (WMI-launched bash PID 13548, launcher shell pid 6065 in its log, commit on `speed-0093`). A first start at 19:40 passed the gate wrongly (exit status of a pipe) and was killed at 19:41 before its only ticket left the queue; nothing ran on the GPU (log line 19:41:39). It waits until the SM208 launcher log's last line ends with `SM208 DONE` or `SM208 STOP` and `r01_queue.py status` shows no running and no waiting ticket, then runs everything below.
- **Expected:** SM208 ends about 03:00 Wed 12-09 (its HANDOFF; about 12:00 if its second seed or control arm is due). This work then needs about 200 GPU minutes (cap 360): done about 06:30 Wed 12-09 (or about 15:30).

## Log and outputs (`gpu/`)

- **Log:** `gpu/launch-speed0093-gpu.log`, every line prefixed `[speed0093 MM-DD HH:MM:SS]`. Done `SPEED0093 DONE`; stopped or failed `SPEED0093 STOP` (cause on an earlier line starting `STOP:`). Also `SPEED0093 gate passed`, `smoke <model> <arm>: {...}`, `<model>-<arm>-b<k> complete: ... reviews/s ...`, `held-out <model>: ...`, `SPEED0093 tiny read: ...`.
- **Files:** raw stdout `launch-speed0093-gpu.nohup`; `smoke-<model>-<arm>.out` + `smoke-<model>-<arm>-ok`; `fail-<model>-<arm>` (an arm that failed its smoke or a run; it is skipped afterwards); `train-<model>-<arm>-b<k>.out`; `score-<model>.out`; held-out rows `speed0093-heldout-<model>.jsonl`; `gpu-minutes.jsonl`; `report-tiny.out`, `report.out`.
- **Result:** `speed0093-result.json` and `speed0093-result.md` (written by `speed_report.py` after Tiny and at the end).

## Wait (background, wakes only on a NEW end line)

First check it has not already ended: `tail -2 C:/Users/jonat/workspace/wt/speed-0093/artifacts/diagnostics/speed-0093/gpu/launch-speed0093-gpu.log`. Then (Bash, `run_in_background: true`):

```bash
L=C:/Users/jonat/workspace/wt/speed-0093/artifacts/diagnostics/speed-0093/gpu/launch-speed0093-gpu.log; n0=$(wc -l < $L); until tail -n +$((n0 + 1)) $L | grep -qE 'SPEED0093 (DONE|STOP)[[:space:]]*$'; do sleep 300; done; tail -12 $L
```

## Resume (after a STOP, a reboot or a dead launcher; finished steps are skipped)

- **Kept:** complete runs (their `result.json` says complete), smoke markers, failure markers, scored users. A run cut by a reboot restarts from its start (the trainer moves the cut attempt to `attempts/`; there is no snapshot inside 100 users); its block then mixes two sessions: say so in the read-out.
- **Before relaunching:** no speed0093 process alive (PowerShell: `Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*speed0093*' -or $_.CommandLine -like '*speed_run.py*' } | Select ProcessId, Name, CommandLine`); remove `gpu/STOP` if present. If a control run failed (`STOP: timing block ... failed`), read `gpu/train-<model>-C-b<k>.out` and report; do not relaunch blindly.
- **Relaunch** (PowerShell):

```powershell
$si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0}; Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='"C:\Program Files\Git\usr\bin\bash.exe" -c "export PATH=/usr/bin:/mingw64/bin:$PATH; bash C:/Users/jonat/workspace/wt/speed-0093/artifacts/diagnostics/speed-0093/launch-speed0093-gpu.sh >> C:/Users/jonat/workspace/wt/speed-0093/artifacts/diagnostics/speed-0093/gpu/launch-speed0093-gpu.nohup 2>&1"'; ProcessStartupInformation=$si}
```

(Without the `>> ... 2>&1` redirect the hidden bash hangs before its first line.)

- **Stop between runs:** `touch C:/Users/jonat/workspace/wt/speed-0093/artifacts/diagnostics/speed-0093/gpu/STOP`. A queue cancel does not stop the launcher.
- **Queue status:** `C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py status`.

## Read-out (fresh Sonnet agent, medium effort; after `SPEED0093 DONE` or `SPEED0093 STOP`)

1. Sync: `cd C:/Users/jonat/workspace/wt/speed-0093 && git fetch && git merge --ff-only origin/speed-0093`.
2. `tail -40 artifacts/diagnostics/speed-0093/gpu/launch-speed0093-gpu.log`. If `SPEED0093 STOP`, report the `STOP:` cause; resume (above) only for a transient cause (reboot, dead process, quiet window, memory). Fix nothing in source.
3. Rerun the report if needed: `cd artifacts/diagnostics/speed-0093 && C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe -X utf8 speed_report.py` (exit 0 = all runs present, 2 = some missing; it never invents missing numbers).
4. Write `RESULT.md` from `speed0093-result.json` / `.md`, plain full sentences, "%" never "points", every model as "plain name (ID)":
   - **Control exactness:** replicas identical? anchor vs the recorded SM183 / SM185 pass-2 updates identical? If not, that is the headline.
   - **Per arm and model:** reviews/s (and the 8k 10-epoch ETA), gain vs control with CI and one-sided lower bound, peak allocated/reserved MiB, GPU power (mean, busy median), same weights or first differing update, train loss % vs control, quick held-out curve/instant % vs control with CI.
   - **Verdict per idea** (report only, no adoption): is a tolerance (non-bit-exact) track worth it? It is only if an arm is clearly faster (lower bound above the noise) AND its train/held-out loss change is within noise. A BF16-autocast smoke failure is a result too (say why from `gpu/smoke-*-A.out`).
   - **F05:** design.md "F05" (CPU audit, not applicable as implemented, what it would need).
5. Update the ledger rows F22, F94, F95 (measured columns, status, links) in `docs/GPU_OPTIMIZATIONS.md` on this branch; never commit `docs/GPU_OPTIMIZATIONS_LOG.md`. Update the Status at the top of this file.
6. Commit (never `git add -A`; `git add -f` inside `artifacts/diagnostics/speed-0093/`): `RESULT.md`, `HANDOFF.md`, `speed0093-result.json`, `speed0093-result.md`, `gpu/*.log`, `gpu/*.nohup`, `gpu/*.out` (each < 20 MB, else its last 2,000 lines), `gpu/*-ok`, `gpu/fail-*`, `gpu/*.jsonl`. Never commit the run folders, `.pth`, `.npz`, `work/`, `data/`, `.claude/`. Identity `git -c user.name="Jonathan Schoreels" -c user.email="jonathan.schoreels@gmail.com" commit`, message ending with a blank line + `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Then `git fetch && git merge origin/speed-0093 && git push origin speed-0093`. No force-push, no hook bypass, no GitHub comments, no factory page or decision log edits.
7. Report to the main session: control exactness, the per-arm table (both models), the verdicts, GPU minutes, the commit.
