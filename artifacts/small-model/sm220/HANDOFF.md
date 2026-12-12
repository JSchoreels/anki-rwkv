# SM220 hand-off: Small recall-weighted seed check

Branch `sm220`, worktree `C:/Users/jonat/workspace/wt/sm220`, folder `artifacts/small-model/sm220/`. Design and the
pre-registered rule: [design.md](design.md). CPU proofs ALL OK (`check-cpu-sm220.json`, 35 s).

## What runs

Seed 2026 (**sk0b**) of SM217's Small arm sk0: the next-family Small Instant-Only model (SM205, `sm205sio`) plus one
extra pass with the binary recall loss only (K 0), SM217 sk0's exact command with `--seed 2026`. Scored on the 732 set
at REF, the decisive set at REF and the 732 set at F6 (the shipped Small format), then `sm220_report.py report`.
The Small ships no instant ensemble (fork main `instant_ensemble_weight`: Tiny pairs only), so the single model is the
judge and no Small two-head arm is run.

Run tree `wt/sm195-run` (7b7a86c7, do not edit), base in `wt/sm179-run` (cd220759); SM217's sk0 master in
`wt/sm217/work` (read only, used by the smoke).

- **Launched:** Sat 12-12 08:47 by PowerShell WMI `Win32_Process.Create` (ShowWindow=0), launcher PID **23704**
  (`bash.exe` running `launch-sm220-gpu.sh`). Commit at launch 999dddd8 (design e4c2d569 + merge of origin/main).
- **Log:** `C:/Users/jonat/workspace/wt/sm220/artifacts/small-model/sm220/gpu/launch-sm220-gpu.log`
  (launcher stdout/stderr `gpu/launch-sm220-gpu.nohup`; trainer `gpu/train-sm220-sk0b.out`; scorer `gpu/score.out`;
  rows `gpu/sm220-rows-732.jsonl`, `gpu/sm220-rows-decisive.jsonl`; GPU minutes `gpu/gpu-minutes.jsonl`; report
  `gpu/report.out`, `sm220-result.json`, `sm220-result.md`).
- **End lines:** `SM220 DONE` (finished, report written) or `SM220 STOP` (cause on an earlier `STOP:` line).
  Milestones: `smoke: {...}`, `sm220-sk0b complete: ...`, `report exit N` (0 decided, 2 pending; the exit code is real).
- **GPU-minute cap:** 240 (hard, checked before every ticket). Expected about 115.
- **ETA:** extra pass done about 09:55, `SM220 DONE` about 10:45 Sat 12-12 if the GPU stays free (another agent may take a short fork-export ticket:
  add its minutes).
- **Queue:** owner `sm220`, claim gpu, cap 0.8 (scorer retries 0.92). Quiet windows respected (`sm135_block.py`).
- **Checked at launch:** GPU smoke OK in 1.2 min (`gpu/check-gpu-sm220.json`): the K 0 seed 2026 Small pass on the
  longest gate user (6810, 40,960 reviews) peaked at 5,725 MiB with finite losses, kappa 0 and seed 2026 recorded; the
  scorer on SM217's sk0 master reproduces its committed REF and F6 rows exactly (max abs 0.0, 3 users). sk0b's extra
  pass started 08:48 (queue ticket 002585-sm220).

## Wait (no agent should stay alive for this)

```
until grep -q "SM220 DONE\|SM220 STOP" C:/Users/jonat/workspace/wt/sm220/artifacts/small-model/sm220/gpu/launch-sm220-gpu.log; do sleep 300; done
```

## If it stopped or the PC restarted

- Check `tail -20 gpu/launch-sm220-gpu.log`, the queue (`python C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py
  status`) and whether PID 23704 is alive (`tasklist /FI "PID eq 23704"`).
- A `STOP file present` stop: delete `gpu/STOP` when allowed. Any other stop: read the `STOP:` line and the named file
  first; fix nothing in the run trees.
- **Resume** = launch the same command again (a finished pass and scored users are kept; an unfinished pass restarts
  from scratch; the smoke is not repeated once `gpu/smoke-ok` exists):

```
$si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0}; Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='"C:\Program Files\Git\usr\bin\bash.exe" -c "export PATH=/usr/bin:/mingw64/bin:$PATH; bash C:/Users/jonat/workspace/wt/sm220/artifacts/small-model/sm220/launch-sm220-gpu.sh >> C:/Users/jonat/workspace/wt/sm220/artifacts/small-model/sm220/gpu/launch-sm220-gpu.nohup 2>&1"'; ProcessStartupInformation=$si}
```

## Read-out (a fresh Sonnet agent, medium effort, about 30 minutes, CPU only)

1. `git fetch` and fast-forward `sm220` in `C:/Users/jonat/workspace/wt/sm220`. Confirm the last log line is
   `SM220 DONE` and `gpu/report.out` says the verdict; `report exit 0` = decided.
2. `cd artifacts/small-model/sm220 && OMP_NUM_THREADS=2 C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe -X
   utf8 sm220_report.py report` (seconds). Then recompute, with your own short script, sk0b vs `sm205sio` on the three
   sets (instant LogLoss sum weighted by benchmark size, paired user bootstrap 2,000 draws `numpy.random.default_rng(0)`,
   95% percentile) and both guards (4-class CE and grade given pass = CE minus binary LogLoss, label-weighted, 732 REF):
   they must equal `sm220-result.json` to four decimals. Rows: `gpu/sm220-rows-*.jsonl` (tag `sk0b`); `sm205sio` from
   `git show origin/sm205:artifacts/small-model/sm205/gpu/sm205-rows-{732,decisive}.jsonl` (tag `io-lo`); labels
   `<tag>/w8+s8hx8@e2s-query` (REF) and `<tag>/w8+lr2.16.4q6x8@e2s-query` (F6); last row with a `benchmark` wins.
3. Coverage: sk0b should have 723 (732 REF), 761 (decisive REF), 723 (732 F6) users, the reference run's counts.
4. Write `RESULT.md` (layout as SM217's `RESULT.md` Small section, expanded): verdict line; seed a (SM217 sk0) and seed b
   (sk0b) tables vs `sm205sio` (and seed a vs sc); guards; mean of the two seeds and the two-seed average model (report
   only, not the rule); sk0b vs sk0; training (reviews/s, minutes, peak MiB, speed vs sc 38,707 and vs sk0 38,550);
   GPU minutes from `gpu/gpu-minutes.jsonl`; sha256 of `work/sm220-train/sm220-sk0b/master.pth`; stopping-rule count;
   the export-prep decision (design.md "Export prep": seed 2026 unless its pre-registered exceptions apply). Every
   model as "plain name (ID)", "%" never "points".
5. Commit with `git add -f` of the named files only (`RESULT.md`, `HANDOFF.md`, `sm220-result.json`, `sm220-result.md`,
   `gpu/*.log`, `gpu/*.nohup`, `gpu/*.out`, `gpu/*.json`, `gpu/*.jsonl`, `gpu/smoke-ok`); never `work/`, `.pth`,
   `.npz`, `docs/GPU_OPTIMIZATIONS_LOG.md`, `.claude/`. Identity `git -c user.name="Jonathan Schoreels" -c
   user.email="jonathan.schoreels@gmail.com" commit`, message ending with a blank line and `Co-Authored-By: Claude
   Opus 5.5 <noreply@anthropic.com>`. Fetch + merge origin/main, then push. Do not edit `pages/` or `docs/decisions/`
   (the main session logs the decision and the factory page).
6. Report: verdict, the three sk0b numbers with CIs, guards, mean of seeds, reviews/s and speed vs sc, GPU minutes,
   commit.
