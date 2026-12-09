# Speed checks 0094: handoff

Branch `speed-0094` (from `speed-0093`), worktree `C:/Users/jonat/workspace/wt/speed-0094`, folder `artifacts/diagnostics/speed-0094/`. Design, references and pass condition: `design.md`. Ledger: row F22 and the dated note at the end of `docs/GPU_OPTIMIZATIONS.md` (this branch only).

- **Run tree:** `C:/Users/jonat/workspace/wt/speed-run` (`cd220759`, unchanged; do not edit `scripts/`, `expertium/`, `rwkv/` while the launcher runs). Run folders (untracked, never commit): `wt/speed-run/artifacts/small-model/speed0094-{big-N,tiny-N,small-C,small-N,tiny-C}/`.
- **References (read only):** `wt/sm179-run/artifacts/small-model/{sm183-th-ses-p2,sm185-th-ses-p2,sm208-big-ctlcheck,sm187-big-ses}`.

## Status

- **FINISHED 12-09 07:03 (`SPEED0094 DONE`), read-out done:** all three PASS (Big +6.73%, Tiny +10.92%, Small +9.03% reviews/s), 101 of 180 GPU minutes, no aborted runs. See `RESULT.md`. Nothing left to do.
(Older status below, kept for history.)

- **RUNNING** since Wed 12-09 05:21:16: WMI-launched bash PID 23260 (launcher shell pid 944 in its log), commit `30a11b01`. Queue was empty at launch.
- 05:21-05:22: comparator selftest ok; trainer smokes ok for big N, tiny N, small C, small N (16-17 s each).
- 05:22:37: Big F22 training started (timing ticket); its first 26 updates equal SM208's G1 / SM187's bit for bit.
- **Expected:** Big N ~32 min, Tiny N ~23 min, Small C ~15 min, Small N ~14 min, then the optional Tiny exact arm ~24 min (it runs if GPU minutes used + 28 <= 150). About 110-115 GPU minutes in all (hard cap 180): **`SPEED0094 DONE` about 07:20 Wed 12-09** (about 06:55 without the optional arm).

## Log and outputs (`gpu/`)

- **Log:** `gpu/launch-speed0094-gpu.log`, lines prefixed `[speed0094 MM-DD HH:MM:SS]`. Done `SPEED0094 DONE`; stopped or failed `SPEED0094 STOP` (cause on an earlier line starting `STOP:`). After each run: `<model>-<arm> complete: ...` and `SPEED0094 <model>: PASS|FAIL (...), F22 X vs Y reviews/s (+Z%, reference)`; at the end `final: SPEED0094 <model>: ...`.
- **Files:** raw stdout `launch-speed0094-gpu.nohup`; `smoke-<model>-<arm>.out` + `-ok`; `fail-<model>-<arm>` (a failed smoke or run; skipped afterwards); `train-<model>-<arm>.out`; `report.out`; `gpu-minutes.jsonl`.
- **Result:** `speed0094-result.json` and `speed0094-result.md` (written by `exact_check.py report` after every run). `selftest-speed0094.json` = the comparator self-test.

## Wait (background, wakes only on a NEW end line)

First check it has not already ended: `tail -2 C:/Users/jonat/workspace/wt/speed-0094/artifacts/diagnostics/speed-0094/gpu/launch-speed0094-gpu.log`. Then (Bash, `run_in_background: true`):

```bash
L=C:/Users/jonat/workspace/wt/speed-0094/artifacts/diagnostics/speed-0094/gpu/launch-speed0094-gpu.log; n0=$(wc -l < $L); until tail -n +$((n0 + 1)) $L | grep -qE 'SPEED0094 (DONE|STOP)[[:space:]]*$'; do sleep 300; done; tail -14 $L
```

## Resume (after a STOP, a reboot or a dead launcher; finished steps are skipped)

- **Kept:** finished runs (Tiny/Small: `result.json` complete; Big: `snapshots/users-00400` present and the process ended), smoke markers, failure markers. A run cut mid-way is moved to `<folder>.aborted-K` by the launcher and restarted from its start (no resume inside a run, so each update log stays whole). Say so in the read-out if that happened.
- **Before relaunching:** no speed0094 process alive (PowerShell: `Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*speed0094*' -or $_.CommandLine -like '*exact_run.py*' } | Select ProcessId, Name, CommandLine`); remove `gpu/STOP` if present; if a run failed (`gpu/fail-*`), read its `gpu/train-<model>-<arm>.out` and report instead of relaunching blindly (delete the `fail-` file only for a transient cause).
- **Relaunch** (PowerShell):

```powershell
$si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0}; Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='"C:\Program Files\Git\usr\bin\bash.exe" -c "export PATH=/usr/bin:/mingw64/bin:$PATH; bash C:/Users/jonat/workspace/wt/speed-0094/artifacts/diagnostics/speed-0094/launch-speed0094-gpu.sh >> C:/Users/jonat/workspace/wt/speed-0094/artifacts/diagnostics/speed-0094/gpu/launch-speed0094-gpu.nohup 2>&1"'; ProcessStartupInformation=$si}
```

(Without the `>> ... 2>&1` redirect the hidden bash hangs before its first line.)

- **Stop between runs:** `touch C:/Users/jonat/workspace/wt/speed-0094/artifacts/diagnostics/speed-0094/gpu/STOP`. A queue cancel does not stop the launcher. A Big run stops by itself after its 400-user snapshot (watcher thread in `exact_run.py`).
- **Queue status:** `C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py status`.

## Read-out (fresh Sonnet agent, medium effort; after `SPEED0094 DONE` or `SPEED0094 STOP`)

1. Sync: `cd C:/Users/jonat/workspace/wt/speed-0094 && git fetch && git merge --ff-only origin/speed-0094`.
2. `tail -40 artifacts/diagnostics/speed-0094/gpu/launch-speed0094-gpu.log`. If `SPEED0094 STOP`, report the `STOP:` cause; resume (above) only for a transient cause (reboot, dead process, quiet window, memory). Fix nothing in source.
3. Rerun the read-out if needed: `cd artifacts/diagnostics/speed-0094 && C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe -X utf8 exact_check.py report` (exit 0 = every F22 run present, 2 = some missing; it never invents numbers).
4. Write `RESULT.md` from `speed0094-result.json` / `.md`, plain full sentences, "%" never "points", every model as "plain name (ID)":
   - **Per model:** PASS or FAIL; what was compared (updates, snapshots, tensors: counts from the json); for a FAIL the first differing update (index, step, user, fields, both values) and whether the weights differ.
   - **Small exact arm vs the recorded run:** identical? (it checks the reference itself).
   - **Speed:** F22 reviews/s vs its reference and the change, with what the reference is (Small: exact arm of the same session; Tiny: the optional same-session exact arm if it ran, else the recorded run's update log of 11-28; Big: SM208's G1 update log of 12-08, an earlier session, indicative only); one-pass / one-epoch and 10-epoch hours.
   - **Verdict (report only, no adoption):** if all three PASS, F22 is bit-identical on these stretches (Big 400 users, Tiny 1,200, Small 400) and is ready to be proposed as the default on the cool-down path, with what is still unproven (design.md "Not covered"). If any FAIL, F22 is not exact on that path; say where.
5. Update the ledger row F22 (both tables) and the dated 2026-12-09 note in `docs/GPU_OPTIMIZATIONS.md` on this branch; never commit `docs/GPU_OPTIMIZATIONS_LOG.md`. Update the Status at the top of this file.
6. Commit (never `git add -A`; `git add -f` inside `artifacts/diagnostics/speed-0094/`): `RESULT.md`, `HANDOFF.md`, `speed0094-result.json`, `speed0094-result.md`, `gpu/*.log`, `gpu/*.nohup`, `gpu/*.out` (each < 20 MB, else its last 2,000 lines), `gpu/*-ok`, `gpu/fail-*`, `gpu/*.jsonl`. Never commit the run folders, `.pth`, `.npz`, `work/`, `data/`, `.claude/`. Identity `git -c user.name="Jonathan Schoreels" -c user.email="jonathan.schoreels@gmail.com" commit`, message ending with a blank line + `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Then `git fetch && git merge origin/speed-0094 && git push origin speed-0094` (never main). No force-push, no hook bypass, no GitHub comments, no factory page or decision log edits, no default changed.
7. Report to the main session: PASS/FAIL per model (first differing update if any), reviews/s per F22 run vs its reference, GPU minutes, the commit.
