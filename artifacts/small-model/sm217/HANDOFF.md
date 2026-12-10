# SM217 hand-off: recall-weighted loss on both Tiny instant models

Branch `sm217`, worktree `C:/Users/jonat/workspace/wt/sm217`, folder `artifacts/small-model/sm217/`. Design and the
pre-registered rule: [design.md](design.md). CPU proofs ALL OK (`check-cpu-sm217.json`, 86 s).

## What runs

SM216's recall-weighted instant loss (`BCE + K x CE(grade | pass)`) on both members of the shipped Tiny instant
ensemble, judged on the ensemble (w 0.66, T24, 732 set) against the shipped pair `sm204tio + sm209tth`:
- Instant-Only `sm204tio`: arm **tk0** (K 0) here; SM216's tk2 (K 0.2) and control tc are reused (tk2 only gets its T24
  dump scored here).
- two-head `sm209tth` (SM209 arm X2's extra pass, curve weight 2): matched control **thc** (K 1), arms **thk2** (K 0.2)
  and **thk0** (K 0).
- Then `sm217_report.py pick`, seed b (2026) of the picked pair's new members, the optional Small Instant-Only K 0
  (**sk0**) only if it fits the 720-minute cap, and the read-out.

Run tree `wt/sm195-run` (7b7a86c7, do not edit), bases in `wt/sm179-run` (cd220759) and `wt/sm209/work` (`sm209tth`),
SM216's checkpoints in `wt/sm216/work` (do not delete).

- **Launched:** Thu 12-10 20:22 by PowerShell WMI `Win32_Process.Create` (ShowWindow=0), launcher PID **3588**
  (`bash.exe` running `launch-sm217-gpu.sh`; inner bash 22612). Commit at launch ff969c1d.
- **Log:** `C:/Users/jonat/workspace/wt/sm217/artifacts/small-model/sm217/gpu/launch-sm217-gpu.log`
  (launcher stdout/stderr `gpu/launch-sm217-gpu.nohup`; trainers `gpu/train-sm217-*.out`; scorer `gpu/score.out`;
  rows `gpu/sm217-rows-732.jsonl`, `gpu/sm217-rows-decisive.jsonl`; GPU minutes `gpu/gpu-minutes.jsonl`; dumps
  `wt/sm217/work/sm217-dump/e732/`, never committed).
- **End lines:** `SM217 DONE` (finished, read-out written) or `SM217 STOP` (cause on an earlier `STOP:` line).
  Milestones: `SM217 seed a scored: PICK=<io>,<th>|none`, `Small part: run|skip (...)`.
- **GPU-minute cap:** 720 (hard, checked before every ticket). Expected about 430 (no GO pair) to 630 (two new members
  seed-checked, Small skipped); with sk0 at most 720.
- **ETA:** `SM217 seed a scored` about 03:00-03:45 Fri 12-11; `SM217 DONE` about 03:50 (no GO pair), about 05:30-07:45
  (one new member + sk0) or about 07:10 Fri (two new members).
- **Queue:** owner `sm217`, claim gpu, cap 0.8 (scorer retries 0.92). Quiet windows respected (`sm135_block.py`).
- **Checked at launch:**
  - GPU smoke OK in 1.1 min (`gpu/check-gpu-sm217.json`): the K 0 two-head pass (curve weight 2, 2 patched calls = 2
    `get_loss` calls) peaked at 6,576 MiB and the K 0 Instant-Only pass at 6,223 MiB on the longest gate user, finite
    losses; the scorer with `--dump` reproduces the committed T24 rows of `sm204tio` and `sm209tth` and SM214's dumps
    exactly (max abs 0.0). (The log's `smoke:` line shows the ticket's exit line instead of the JSON summary: cosmetic,
    the launcher reads the wrong tail line; the JSON file is the record.)
  - G1: reused. Instant-Only arms run SM216's wrapper byte-identical (SM216 G1 bitwise); the two-head wrapper at K 1 is
    SM209's bit for bit (CPU proof P1a); thc is the matched control retrained here.
  - tk2's T24 dump scoring started 20:24.

## Wait (no agent should stay alive for this)

```
until grep -q "SM217 DONE\|SM217 STOP" C:/Users/jonat/workspace/wt/sm217/artifacts/small-model/sm217/gpu/launch-sm217-gpu.log; do sleep 300; done
```

## If it stopped or the PC restarted

- Check `tail -20 gpu/launch-sm217-gpu.log`, the queue (`python C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py
  status`) and whether PID 3588 is alive.
- A `STOP file present` stop: delete `gpu/STOP` when allowed. Any other stop: read the `STOP:` line and the named file
  first; fix nothing in the run trees.
- **Resume** = launch the same command again (finished extra passes and scored users are kept; an unfinished extra pass
  restarts from scratch; the smoke is not repeated once `gpu/smoke-ok` exists):

```
$si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0}; Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='"C:\Program Files\Git\usr\bin\bash.exe" -c "export PATH=/usr/bin:/mingw64/bin:$PATH; bash C:/Users/jonat/workspace/wt/sm217/artifacts/small-model/sm217/launch-sm217-gpu.sh >> C:/Users/jonat/workspace/wt/sm217/artifacts/small-model/sm217/gpu/launch-sm217-gpu.nohup 2>&1"'; ProcessStartupInformation=$si}
```

- Never edit `launch-sm217-gpu.sh` while it runs (bash reads it as it goes); the launcher also refuses to start with
  uncommitted edits to its files.

## Read-out (fresh Sonnet agent, medium effort, after `SM217 DONE`)

1. `git -C C:/Users/jonat/workspace/wt/sm217 fetch -q origin && git -C C:/Users/jonat/workspace/wt/sm217 merge --ff-only origin/sm217` (or merge if needed).
2. The launcher already ran `sm217_report.py report` (`gpu/report.out`, exit 0 = decided, 2 = pending). If pending or
   missing: `cd C:/Users/jonat/workspace/wt/sm217/artifacts/small-model/sm217 && OMP_NUM_THREADS=2
   C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe -X utf8 sm217_report.py report` (about 1-2 min; reads
   the dumps in `wt/sm217/work/sm217-dump` and `wt/sm214/work/ens/dump`).
3. Write `RESULT.md` from `sm217-result.json` / `sm217-result.md` (as `wt/sm216/artifacts/small-model/sm216/RESULT.md`
   on origin/sm216): the verdict (GO (seed-checked) / NO GO (seed b fails) / NO GO) in plain names with IDs, e.g.
   "Tiny instant ensemble of the Instant-Only with the binary recall loss (SM217 arm tk0) and the two-head with the
   recall-weighted instant term, K 0 (SM217 arm thk0)"; the pair table (each pair vs the shipped ensemble, 95% CI, vs
   its Instant-Only alone, oracle w); per member: instant vs the shipped model and vs its control, the two-head curve
   vs `sm209tth` and vs thc, both grade guards (4-class CE, grade given pass); seed b; whether it counts for the
   stopping rule (mean of both seeds <= -0.05% vs the shipped ensemble); the optional Small arm (or that it was
   skipped: `gpu/small-skipped`); training reviews/s and speed vs the matched control (tk0 vs SM216's tc 82,507
   reviews/s; two-head arms vs thc; budget >= 0.8x); GPU minutes (`gpu/gpu-minutes.jsonl`). Say "%" (of LogLoss), never
   "points".
4. Commit with `git add -f` on these paths only (never `git add -A`, never `work/`, `.pth`, `.npz`, `data/`, `.claude/`,
   `docs/GPU_OPTIMIZATIONS_LOG.md`): `RESULT.md`, `HANDOFF.md` (if updated), `sm217-result.json`, `sm217-result.md`,
   and in `gpu/`: `launch-sm217-gpu.log`, `launch-sm217-gpu.nohup`, `gpu-minutes.jsonl`, `check-gpu-sm217.json`,
   `smoke.out`, `smoke-ok`, `pick.json`, `pick.out`, `small-skipped` (if present), `report.out`, `score.out`,
   `sm217-rows-732.jsonl`, `sm217-rows-decisive.jsonl`, `train-sm217-*.out`, `train-sm217-*-result.json`. Identity:
   `git -c user.name="Jonathan Schoreels" -c user.email="jonathan.schoreels@gmail.com" commit`, message ending with a
   blank line and `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`. Fetch + merge origin/sm217 right before
   `git push`.
5. Do not edit `pages/` or `docs/decisions/` (the main session logs the decision and updates the factory page).
   Report back: verdict, the numbers above, the pick, reviews/s, GPU minutes, branch + commit.

**If GO:** a candidate only. Export (answer-time head refit of a new two-head, the Tiny ensemble weight refit on SM160's
100 training users as in D-1208-02 / D-1210-03, fork) is a separate step for the main session.
