# SM216 hand-off: recall-weighted instant loss

Branch `sm216`, worktree `C:/Users/jonat/workspace/wt/sm216`, folder `artifacts/small-model/sm216/`. Design and the
pre-registered rule: [design.md](design.md). CPU proofs ALL OK (`check-cpu-sm216.json`).

## What runs

An extra pass (SM197's Instant-Only recipe) on the two next-family Instant-Only models, with the instant loss
`K * CE4 + (1 - K) * BCE` (K = 1 stock, 0.5, 0.2): six-layer Tiny Instant-Only (`sm204tio`) arms tc / tk5 / tk2, then,
only if the pre-registered interim gate passes, Small Instant-Only (`sm205sio`) arms sc / sk5 / sk2. Run tree
`wt/sm195-run` (7b7a86c7, do not edit), bases in `wt/sm179-run` (cd220759, do not edit).

- **Launched:** Thu 12-10 10:07 by PowerShell WMI `Win32_Process.Create` (ShowWindow=0), launcher PID **21656**
  (`bash.exe` running `launch-sm216-gpu.sh`). Commit at launch 60c05415.
- **Log:** `C:/Users/jonat/workspace/wt/sm216/artifacts/small-model/sm216/gpu/launch-sm216-gpu.log`
  (stdout/stderr of the launcher: `gpu/launch-sm216-gpu.nohup`; trainer logs `gpu/train-sm216-*.out`; scorer
  `gpu/score.out`; rows `gpu/sm216-rows-732.jsonl`, `gpu/sm216-rows-decisive.jsonl`; GPU minutes
  `gpu/gpu-minutes.jsonl`).
- **End lines:** `SM216 DONE` (finished, read-out written) or `SM216 STOP` (cause on an earlier `STOP:` line).
  Milestones: `smoke: {...}`, `G1 control reproduction: bitwise|near|fail`, `SM216 Tiny scored: SMALL=run|skip`.
- **GPU-minute cap:** 720 (hard, checked before every ticket). Expected about 280 if the Small part is skipped, about
  610 with it.
- **ETA:** `SM216 Tiny scored` about 15:00 Thu 12-10; `SM216 DONE` about 15:00 (Small skipped) or 20:30-21:30.
- **Queue:** owner `sm216`, claim gpu, cap 0.8 (scorer retries 0.92). Quiet windows respected (`sm135_block.py`).
- **Checked at launch:**
  - GPU smoke OK in 1.6 min (`gpu/check-gpu-sm216.json`). The K 0.2 extra pass on the longest gate user peaked at
    6,223 MiB (Tiny) and 5,725 MiB (Small), with finite losses. The scorer reproduces the committed rows of
    `sm204tio` (REF, T24) and `sm205sio` (REF, F6) exactly (max abs 0.0).
  - G1 **bitwise** in 8.7 min: SM197's Small Instant-Only extra pass rerun through the wrapper at K 1 gives 10 of
    10 logged lines identical (`gpu/check-ctl-sm216.json`).
  - Tiny control tc started 10:17.

## Wait (no agent should stay alive for this)

```
until grep -q "SM216 DONE\|SM216 STOP" C:/Users/jonat/workspace/wt/sm216/artifacts/small-model/sm216/gpu/launch-sm216-gpu.log; do sleep 300; done
```

## If it stopped or the PC restarted

- Check `tail -20 gpu/launch-sm216-gpu.log`, the queue (`python C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py
  status`) and whether PID 21656 is alive.
- A `STOP file present` stop: delete `gpu/STOP` when allowed. Any other stop: read the `STOP:` line and the named file
  first; fix nothing in the run trees.
- **Resume** = launch the same command again (finished extra passes and scored users are kept; an unfinished extra pass
  restarts from scratch; smoke and G1 are not repeated once `gpu/smoke-ok` / `gpu/g1-done` exist):

```
$si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0}; Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='"C:\Program Files\Git\usr\bin\bash.exe" -c "export PATH=/usr/bin:/mingw64/bin:$PATH; bash C:/Users/jonat/workspace/wt/sm216/artifacts/small-model/sm216/launch-sm216-gpu.sh >> C:/Users/jonat/workspace/wt/sm216/artifacts/small-model/sm216/gpu/launch-sm216-gpu.nohup 2>&1"'; ProcessStartupInformation=$si}
```

- A G1 `fail`: do not resume; report `gpu/check-ctl-sm216.json` (first differing line) to the main session.

## Read-out (fresh Sonnet agent, medium effort, after `SM216 DONE`)

1. `git -C C:/Users/jonat/workspace/wt/sm216 fetch -q origin && git -C C:/Users/jonat/workspace/wt/sm216 merge --ff-only origin/sm216` (or merge if needed).
2. The launcher already ran `sm216_report.py report` (`gpu/report.out`, exit 0 = decided, 2 = pending). If pending
   or missing: `cd C:/Users/jonat/workspace/wt/sm216/artifacts/small-model/sm216 && OMP_NUM_THREADS=2
   C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe -X utf8 sm216_report.py report`.
3. Write `RESULT.md` from `sm216-result.json` / `sm216-result.md` (as `wt/sm209/artifacts/small-model/sm209/RESULT.md`):
   verdict per model in plain names with IDs, e.g. "six-layer Tiny Instant-Only with the recall-weighted extra pass,
   K 0.2 (SM216 arm tk2)"; the G1 verdict (`gpu/check-ctl-sm216.json`); the tables vs the shipped model and vs the
   matched control (instant %, 95% CI, users better / worse); the grade-distribution guard (4-class CE and the
   grade-given-pass part); whether the Small part ran (interim gate, `gpu/interim-tiny.json`); format cost; training
   reviews/s and speed vs control (speed budget >= 0.8x); GPU minutes (`gpu/gpu-minutes.jsonl`); whether a GO counts
   for the stopping rule (>= 0.05% vs the shipped model, 732 REF). Say "%" (of instant LogLoss), never "points".
4. Commit with `git add -f` on these paths only (never `git add -A`, never `work/`, `.pth`, `.npz`, `data/`, `.claude/`,
   `docs/GPU_OPTIMIZATIONS_LOG.md`): `RESULT.md`, `HANDOFF.md` (if updated), `sm216-result.json`, `sm216-result.md`,
   and in `gpu/`: `launch-sm216-gpu.log`, `launch-sm216-gpu.nohup`, `gpu-minutes.jsonl`, `check-gpu-sm216.json`,
   `check-ctl-sm216.json`, `g1.out`, `g1-done`, `smoke-ok`, `smoke.out`, `interim-tiny.json`, `interim-tiny.out`,
   `small-skipped` (if present), `report.out`, `score.out`, `sm216-rows-732.jsonl`, `sm216-rows-decisive.jsonl`,
   `train-sm216-*.out`, `train-sm216-*-result.json`. Identity: `git -c user.name="Jonathan Schoreels" -c
   user.email="jonathan.schoreels@gmail.com" commit`, message ending with a blank line and
   `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Fetch + merge origin/sm216 right before `git push`.
5. Do not edit `pages/` or `docs/decisions/` (the main session logs the decision and updates the factory page).
   Report back: verdicts, the numbers above, the pick per size, reviews/s, GPU minutes, branch + commit.

**If a model is GO:** it is a candidate only. Export (answer-time head refit, the Tiny instant ensemble weight refit as
in D-1208-02, fork) is a separate step for the main session.
