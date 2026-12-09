# Handoff: Big app curve scoring (SM213)

Date: Wed 2026-12-09 ~23:10. Branch `big-app-curve` of anki-rwkv (worktree `C:/Users/jonat/workspace/wt/big-app-curve`),
pushed. Task source: user 12-09 ~22:40 "yep ok to all": apply Big's trained curve residual in the Anki fork runtime with
a monotone rule from 1 day, and show Big's app curve next to the scored curve in our tables.

## What this job does

Scores the curve of the two Big two-head models, the shipped show-time big model (SM91s2) and Big with session inputs
(SM187), on the 732 set and the 765 decisive users, **three ways in one scorer pass per model and set**
(`sm213_score.py` around SM187's scorer tree, REF `w8+s8hx8`, show-time inputs, leak-free, deleted cards: neighbour):

- **published** = the residual curve the scorer reports (`benchmark.ahead`, `curve_log_loss`); must equal SM187's rows;
- **app today** = the mixture alone, what the fork scheduled on before 12-09 (`benchmark.ahead_raw`, `curve_raw_log_loss`);
- **app fixed** = the residual curve with the monotone rule from 1 day (`benchmark.ahead_app`, `curve_app_log_loss`),
  the rule of `release/package/big/reference/app_curve.py`, now in the fork's `predict_curve`.

The rule (exact): up to 1 day the residual curve as scored; above 1 day, on the grid "1 day, then the 67 residual knots
above 1 day", `app(t) = min(floor[i], L(t) + min(left[i], r(t)))` for t in grid cell i, `floor` = running minimum over
the grid points (`floor[i+1] = min(floor[i], L(g[i+1]) + min(left[i], r(g[i+1])))`), `left[i]` = the residual at the
cell's left end. Non-increasing from 1 day, exactly. SM211's own "running minimum from 1 day" (`ll.py`) was reproduced
(-0.111%) but rises slightly between knots on 23% of curves; this rule: -0.116% [-0.226, -0.007] vs the mixture alone
on SM211's 30-user dump, 0 rises (`check-rule.out`).

## Status

- **Launched 12-09 23:07:19, WAITING for SM210**: WMI-launched bash PID **34928**. It polls every 5 minutes until
  `C:/Users/jonat/workspace/wt/sm210/artifacts/small-model/sm210/gpu/launch-sm210-gpu.log` ends with `SM210 DONE` or
  `SM210 STOP`, then checks preconditions and runs.
- Log: `gpu/launch-sm213-gpu.log` (also `gpu/launch-sm213-gpu.nohup`). End lines: **`SM213 DONE`** or **`SM213 STOP`**
  (cause on an earlier `STOP:` line). Scorer output: `gpu/score.out`, `gpu/smoke.out`. GPU minutes: `gpu/gpu-minutes.jsonl`.
- Rows: `gpu/sm213-rows-732.jsonl`, `gpu/sm213-rows-decisive.jsonl` (labels `sm91s2-big-release/w8+s8hx8@e2s-query`,
  `sm187-big-ses/w8+s8hx8@e2s-query`). Read-out: `sm213-result.md`, `sm213-result.json` (written by the launcher).
- Steps: GPU smoke (3 smallest 732-set users, published fields vs SM187's rows; 8 min) -> 732 SM91s2 (18) -> 732 SM187
  (18) -> decisive SM91s2 (22) -> decisive SM187 (22) (retry passes at cap 0.92 for users that run out of memory) ->
  `sm213_report.py report`.
- **ETA:** SM210 DONE expected about 05:45-06:30 Thu 12-10 (its HANDOFF), then about 70-80 GPU minutes:
  **`SM213 DONE` about 07:00-08:00 Thu 12-10**. Hard cap `BUDGET_TOTAL` = **150 GPU minutes**.
- CPU proofs done: `check-rule.json` (rule, monotone, reproduction of SM211), `check-cpu-sm213.json` (wrapper on the 8
  smallest 732-set users, CPU: recomputed full curve = scorer's within 1.4e-8, torch rule = numpy `app_curve.py` within
  2.7e-4 logits (float32 vs float64 analysis form), published fields within 9.4e-5 of SM187's GPU rows).

## Stop / resume

- Stop: `touch C:/Users/jonat/workspace/wt/big-app-curve/artifacts/small-model/sm213/gpu/STOP` (while waiting it stops
  at the next poll; a running scoring finishes its ticket). Resume: delete STOP and relaunch (scored users are kept).
- Relaunch (PowerShell), also after a session restart or power-off (check first that no `sm213` process is alive:
  `Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*sm213*' } | Select ProcessId, CommandLine`):

```powershell
$si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0}; Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='"C:\Program Files\Git\usr\bin\bash.exe" -c "export PATH=/usr/bin:/mingw64/bin:$PATH; bash C:/Users/jonat/workspace/wt/big-app-curve/artifacts/small-model/sm213/launch-sm213-gpu.sh >> C:/Users/jonat/workspace/wt/big-app-curve/artifacts/small-model/sm213/gpu/launch-sm213-gpu.nohup 2>&1"'; ProcessStartupInformation=$si}
```

- Do not edit `C:/Users/jonat/workspace/wt/sm213-run` (scorer tree, detached at `05c20ad5`) or `sm213_score.py`,
  `sm213_report.py`, `launch-sm213-gpu.sh`, `users-smoke.json`, `app_curve.py` while it runs (the launcher refuses
  uncommitted edits).

## Read-out (for a fresh Sonnet agent, medium effort)

1. `tail -3 gpu/launch-sm213-gpu.log`. If `SM213 STOP`: report the `STOP:` line (budget, smoke, missing checkpoint),
   do not relaunch without the main session's OK. If the smoke failed: `gpu/smoke.out` (the published fields must
   reproduce SM187's rows; `reproduction ... max` above 2e-4 means the tree or the model changed).
2. If `SM213 DONE`: if `sm213-result.md` is missing or a model/set shows 0 users, run
   `cd C:/Users/jonat/workspace/wt/big-app-curve/artifacts/small-model/sm213 && OMP_NUM_THREADS=2 C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe -X utf8 sm213_report.py report`.
3. Report the two tables of `sm213-result.md` (benchmark reviews = the published metric; all curve labels), per model
   and set: **published vs app today vs app fixed**, with the changes and 95% CIs:
   app today vs published (expected about +0.24% on the 732 set, +0.15% on the decisive users, SM211),
   **app fixed vs published** (the cost the app keeps after the fix), **app fixed vs app today** (the gain the fork
   change brings; expected about -0.15% to -0.24%). Always "plain name (ID)": "the shipped show-time big model
   (SM91s2)", "Big with session inputs (SM187)"; say "%", never "points".
4. Check section: published fields vs SM187's rows (`bitwise` expected; `near` <= 1e-5 is fine, say so), users per
   set (732: 723 target, decisive: 765; the longest users can run out of memory in every pass: list how many are
   missing), labels changed by the rule.
5. Commit the rows, `sm213-result.md/json`, `gpu/launch-sm213-gpu.log`, `gpu/gpu-minutes.jsonl`, `gpu/smoke.out` on
   branch `big-app-curve` (`git add -f`, artifacts/ is ignored; identity Jonathan Schoreels
   <jonathan.schoreels@gmail.com>, message ending with a blank line + `Co-Authored-By: Claude Opus 5.5
   <noreply@anthropic.com>`), fetch + merge `origin/big-app-curve`, push. Never commit `.pth`, `.npz`, `work/`, `data/`.
   Do not edit `pages/` or `docs/decisions/` (the main session updates the factory page and the decision log).
6. Hand the tables back to the main session (it puts Big's app curve next to the scored curve in the factory tables).

## Fork side (done in the same task)

Fork branch `big-app-curve` (worktree `C:/Users/jonat/workspace/wt/fork-big-app-curve`), fork commit `55b007114`, fast-forwarded
into fork `main` (pushed):
`predict_curve` applies the residual + this rule for Big curves; Small/Tiny bit-identical. See the fork report
`docs/rwkv-next-family-2026-12-03.MD`, section "The Big curve's ahead residual".
