# Grade order in training (SM201): handoff

Branch `sm201`, worktree `C:/Users/jonat/workspace/wt/sm201`. Run tree `C:/Users/jonat/workspace/wt/sm201-run` (branch `sm201-run`, `a5d12524`; do not edit `scripts/`, `expertium/` or `rwkv/` there while the launcher runs). Design and pre-registered rule: `design.md`.

## Status

- CPU proofs K0-K5: see `check-cpu-sm201.json` (`pass`).
- Launcher `launch-sm201-gpu.sh` LAUNCHED Fri 12-04 09:21 (detached, WMI hidden, WMI pid 11976; launch commit f32452ad). It first waits for `SM200 DONE` / `SM200 STOP` in NEW lines of `C:/Users/jonat/workspace/wt/sm200/artifacts/small-model/sm200/gpu/launch-sm200-gpu.log` (polling every 5 min; SM200 expected to end about 19:00-21:00 Fri 12-04), then: GPU smoke, Tiny reference order, Tiny arms g1 and g2, selection, the selected Tiny arm's other sets, Small reference order, the selected arm on Small, read-out.
- 12-04 19:43: SM200 ended at 19:41, the first GPU smoke STOPPED on S3 only (measure-mode rows 4.0e-6 at REF and 4.3e-5 at F6 from the plain rows, tolerance 2e-6; record `gpu/check-gpu-sm201-1943-failed.json`). Diagnosed as GPU numeric noise from changed kernel shapes, NOT a probe leak (design.md "Smoke tolerance amended 12-04", `sm201_s3_floor.py` -> `gpu/s3-floor.json`): a leak-free shape change of the plain scorer (padding factor 0.3 / 3.0) moves the rows by up to 5e-6 (REF) and 3.1e-5 (F6); with float states (w8) probes change the rows by 0.0 and every prediction by at most 4.2e-7 (= the floor); moved predictions are spread evenly over probed and other reviews. S3 tolerance now 2e-5 at REF and 2e-4 at F6, and a second smoke bug (sorted user list compared with the unsorted `USERS`, so S3 could never pass) fixed. Smoke rerun 12-04 19:56: `ok: true` (`gpu/check-gpu-sm201.json`); `gpu/smoke-ok` written by hand so the launcher skips the smoke. Run tree unchanged (`a5d12524`). Measure mode's rows are not used in the read-out (costs come from plain scoring; measure mode only gives the order rates).
- RELAUNCHED 12-04 about 19:58 (WMI hidden, same Resume command, `gpu/sm200-ended` present so no wait); ETA about 9-10 GPU hours: `SM201 DONE` about 05:00-06:00 Sat 12-05 (hard stop 840 min: about 09:50).
- Log: `C:/Users/jonat/workspace/wt/sm201/artifacts/small-model/sm201/gpu/launch-sm201-gpu.log`. Patterns: done `SM201 DONE`, stopped or failed `SM201 STOP` (the cause is on an earlier line starting `STOP:`). Every line is prefixed `[sm201 MM-DD HH:MM:SS]`.
- ETA: about 9-10 GPU hours from the 12-04 19:58 relaunch (650 min expected upper bound, hard stop 840; GPU minutes so far about 1.6 from the failed smoke): `SM201 DONE` about 05:00-06:00 Sat 12-05.
- Big two-head (SM187) is NOT queued (design.md "Big": about 7 GPU h + a penalty port to the basis curve).

## Wait (background, wakes only on a NEW end line)

First check it has not already ended: `tail -2 C:/Users/jonat/workspace/wt/sm201/artifacts/small-model/sm201/gpu/launch-sm201-gpu.log`. Then (Bash, `run_in_background: true`):

```bash
L=C:/Users/jonat/workspace/wt/sm201/artifacts/small-model/sm201/gpu/launch-sm201-gpu.log; n0=$(wc -l < $L); until tail -n +$((n0 + 1)) $L | grep -qE 'SM201 (DONE|STOP)[[:space:]]*$'; do sleep 300; done; tail -4 $L
```

## Resume (after a STOP, a reboot or a dead launcher; finished steps are skipped, a stopped training restarts)

Remove `gpu/STOP` if present. If SM200 has already ended, the marker `gpu/sm200-ended` skips the wait. Then (PowerShell):

```powershell
$si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0}; Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='"C:\Program Files\Git\usr\bin\bash.exe" -c "export PATH=/usr/bin:/mingw64/bin:$PATH; bash C:/Users/jonat/workspace/wt/sm201/artifacts/small-model/sm201/launch-sm201-gpu.sh >> C:/Users/jonat/workspace/wt/sm201/artifacts/small-model/sm201/gpu/launch-sm201-gpu.nohup 2>&1"'; ProcessStartupInformation=$si}
```

Alive check: the log's last line moves at least every ticket; `python C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py status` shows an `sm201` ticket while a GPU step runs. During the SM200 wait the log is silent (one line "waiting for SM200 ..."), which is normal. To stop between tickets: `touch C:/Users/jonat/workspace/wt/sm201/artifacts/small-model/sm201/gpu/STOP`.

## Read-out (fresh Sonnet agent, medium effort)

1. `cd C:/Users/jonat/workspace/wt/sm201 && git fetch && git merge --ff-only` (then the same in `wt/sm201-run`, no changes expected).
2. `tail -30 artifacts/small-model/sm201/gpu/launch-sm201-gpu.log`. If `SM201 STOP`: report the `STOP:` cause; resume only if it is a transient failure (memory, a dead process), not a failed smoke or proof.
3. If the report says pending (`report exit 2`) because the background interval math was still running, rerun it: `cd artifacts/small-model/sm201 && OMP_NUM_THREADS=4 C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe -X utf8 sm201_report.py report`.
4. Read `sm201-result.md` / `sm201-result.json`, `gpu/selection.json`, `gpu/check-gpu-sm201.json`. Write `RESULT.md` with, for each model (plain name + ID in every sentence, full sentences): the verdict with the pre-registered rule; the cost table (instant and curve change vs the current candidate with CI, 732 REF, 732 shipped format, decisive REF); the order table (pooling changes a button, display order broken, Good changed, arm vs reference, review-weighted, with the paired CI); the many-horizons line (curve inverted at any of the 61 grid times, worst grid time); the tuning arm on Tiny; training reviews/s, minutes, peak memory and the mean penalty at the end of training; GPU minutes; the release implication (design.md: two-head answer-time heads (SM200) for Small and Tiny would need retraining, about 3.2 GPU h; Instant-Only unaffected) and the Big cost (about 7 GPU h + a port).
5. Commit with `git add -f` of: `RESULT.md`, `sm201-result.{md,json}`, `check-cpu-sm201.json`, `gpu/*.log`, `gpu/*.out`, `gpu/*.json`, `gpu/*.jsonl`, `gpu/selected-arm` (never `work/`, `.pth`, `.npz`, `data/`, `.claude/`, `docs/GPU_OPTIMIZATIONS_LOG.md`, never `git add -A`; do not edit `pages/` or `docs/decisions/`). Identity: `git -c user.name="Jonathan Schoreels" -c user.email="jonathan.schoreels@gmail.com" commit`, message ending with a blank line + `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. `git fetch && git merge origin/sm201` (if it exists) before `git push -u origin sm201`. No force-push, no hook bypass.

Checkpoints (untracked): `C:/Users/jonat/workspace/wt/sm201/work/sm201-train/sm201-{tiny-g1,tiny-g2,small-gX}/master.pth`; per-user order files `work/measure-{732,decisive}/<label>/`.
