# Donated reviews vs the 10k dataset (SM196): handoff

Status: DONE 2026-12-03 06:07; read-out written in RESULT.md (verdict: donations train as well, +0.028% [+0.018, +0.039] on the 732 set). Old launch notes follow.

Old status: RUNNING. Launched 04:07 Thu 12-03 (launcher pid 26720 at launch); GPU smoke passed 04:08 in 1 minute (both arms train at 81,920 reviews, peak 6,672 MiB arm A and 6,824 MiB arm D, about 16-18k reviews/s on one slot; SM189's b-ctl rescored from the new run tree equals SM189's rows exactly (max difference 0.0); both smoke checkpoints score finite). a-10k training started 04:08.
ETA **`SM196 DONE` about 06:50 Thu 12-03** (range 06:30-07:30): a-10k trained about 04:31 (phase A ran at 120k reviews/s) and scored about 05:25,
d-don trained about 05:50 and scored about 06:45, then the CPU read-out. GPU estimate about 2.7 h; hard stop 6 h
(`BUDGET_TOTAL` 360: no ticket starts if the minutes used plus its expected minutes exceed it).

## Done

- **Design:** `design.md` (question, why b-ctl cannot be reused, arms, donor build, id remap, size matching, leak
  check, columns, rule, doubts, privacy).
- **Worktrees and branches.**
  - Worktree `C:/Users/jonat/workspace/wt/sm196`, branch `sm196` (from `origin/sm194`), experiment folder
    `artifacts/small-model/sm196/`: `design.md`, `sm196_donors.py` (groups / cross / overlap / sample / selftest),
    `sm196_common.py`, `sm196_check.py` with `check-cpu-sm196.json`, `sm196_gpu_check.py`, `sm196_report.py`,
    `launch-sm196-gpu.sh`, `users-decisive.json` (SM189's copy, same sha256), aggregates `overlap.json`, `sample.json`.
  - Run tree `C:/Users/jonat/workspace/wt/sm196-run`, branch `sm196-run`: SM194's `1ad7cd22` plus `3c68c52a`
    (opt-in `SM196_PLAN`: slot -> donor user and review count) and `59e9cc57` (opt-in `SM196_USER_LOG`: per-user
    training loss). Unset, the trainer is SM194's exactly (C1).
- **Arms** (same recipe, seed, 1,375 steps, 109,511,913 reviews each): `a-10k` = the first 2,500 gate users of SM189's
  order (`--phase-a-users 250 --phase-b-users 2500`); `d-don` = the same slots, each replaced by a size-matched donor
  truncated to the slot's review count. b-ctl (5,000 users) cannot be matched: about 3,180 donors are eligible.
- **Donor users:** inventory grouping (3,761 donors with reviews, 437.5M union reviews), DQ06 dedup within and across
  donors, `donations_to_dataset` pass 2, ids remapped to dense order-preserving ranks like the 10k training export
  (the float64 deleted-card note placeholder would otherwise group differently). 2,500 donors used (campaign 2,401,
  LMSherlock 48, Fushi 30, Expertium 21; 181 with a research export).
- **Leak check:** strict rule, any (answer ms, rating, duration) match with the 1,488 evaluation users excludes the
  donor: 576 excluded (736 evaluation users touched). Mostly chance (a +1 day shift flags 552 donors); about 63-84
  donors are real overlaps. The earlier independent audit's 5 evaluation users are all caught. Built rows of the 2,500
  planned donors: 0 matches.
- **Column differences (aggregate, `sample.json`, C2):** donors are newer (median day span 429 vs 1,034 days), fewer
  learning steps and Easy answers, shorter durations; 1.2% of donor reviews are of deleted cards (the 10k dataset:
  26.8%); the UTC offset comes from `creationOffset` for 2,195 of 2,500 donors and falls back to UTC for 179 (the
  revlog-only copies rarely keep `localOffset`; the 11-26 build of the originals had it for most donors).
- **CPU proofs ALL OK** (`check-cpu-sm196.json`): C0 trees; C1 arm A batches = SM189's bit for bit, phase lists
  identical; C2 arm D same fields / width 98 / finite / every input column inside A's widened range; C3 leak
  (synthetic, planned donors, built rows); C4 totals equal (99,603,332 + 9,908,581 phase A); C5 CPU trainer with the
  plan; C6 slot-for-slot phase lists.

## Tickets (one launcher, owner sm196, purpose prefix `Donations data screen (SM196): `)

| order | step | expected GPU minutes |
|---|---|---|
| 1 | GPU smoke `sm196_gpu_check.py` | 12 |
| 2 | train `sm196-a-10k` | 25-30 |
| 3 | score a-10k: REF 732, REF decisive, T24 732 (no dumps) | 15 + 22 + 17 |
| 4 | train `sm196-d-don` (SM196_PLAN), score the same three | 25-30 + 54 |
| 5 | read-out `sm196_report.py report` | CPU, 2-5 |

## Paths and patterns

- **Log:** `C:/Users/jonat/workspace/wt/sm196/artifacts/small-model/sm196/gpu/launch-sm196-gpu.log`.
- **Other files in `gpu/`:** raw stdout `launch-sm196-gpu.nohup`; `verify.out`; smoke `smoke.out` +
  `check-gpu-sm196.json` (+ `wt/sm196/work/sm196-gpu-check/*.log`); trainers `train-<name>.out`; scorer `score.out`;
  GPU minutes `gpu-minutes.jsonl`; report `report.out`; rows `sm196-rows-732.jsonl` (tags `a-10k`, `d-don`, REF and
  T24) and `sm196-rows-decisive.jsonl`.
- **Checkpoints:** `C:/Users/jonat/workspace/wt/sm196/work/sm196-train/sm196-{a-10k,d-don}/` (`master.pth`,
  `result.json`). Screen artifacts: never upload or publish (d-don is trained on donations).
- **Local, never commit:** `C:/Users/jonat/AppData/Local/anki-rwkv-donations/sm196/` (plan.json, donors.json,
  overlap.json, build-results.json, per-user loss logs `users-sm196-*.jsonl`); donor data
  `C:/Users/jonat/workspace/wt/sm196/data/` (gitignored). `work/` is NOT git-ignored in this worktree: never
  `git add -A`; `artifacts/` IS git-ignored: add files with `git add -f`.
- **Log patterns:** done `SM196 DONE`; stopped or failed `SM196 STOP` (the cause is on an earlier line starting
  `STOP:`); read-out: the `report exit` line.
- **Alive check (PowerShell):** `Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*sm196*' } | Select ProcessId, Name`.
- **Queue:** `C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py status`.
- **Wait without polling,** matching only NEW lines (Bash, run_in_background):
  `LOG=C:/Users/jonat/workspace/wt/sm196/artifacts/small-model/sm196/gpu/launch-sm196-gpu.log; N=$(wc -l < $LOG); until tail -n +$((N+1)) $LOG | grep -qE 'SM196 (DONE|STOP)'; do sleep 300; done; tail -10 $LOG`
- **Stop:** `touch C:/Users/jonat/workspace/wt/sm196/artifacts/small-model/sm196/gpu/STOP`. No new ticket starts; a
  running training finishes its ticket. A queue cancel does not stop the launcher. The launcher checks the quiet
  window (`sm135_block.py`) before every ticket.
- **Resume after a stop or a machine restart.** Kept: finished trainings (`result.json` status complete),
  `gpu/smoke-ok`, users already scored. An interrupted training restarts from scratch. Before resuming, remove
  `gpu/STOP` and check that no sm196 process is alive. Then run (PowerShell):
  `$si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0}; Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='"C:\Program Files\Git\usr\bin\bash.exe" -c "export PATH=/usr/bin:/mingw64/bin:$PATH; bash C:/Users/jonat/workspace/wt/sm196/artifacts/small-model/sm196/launch-sm196-gpu.sh >> C:/Users/jonat/workspace/wt/sm196/artifacts/small-model/sm196/gpu/launch-sm196-gpu.nohup 2>&1"'; ProcessStartupInformation=$si}`
  Without the `>> ... 2>&1` redirect, the hidden bash hangs before its first line.
- **If a fix is needed:** never edit the run tree `wt/sm196-run` (the launcher requires `59e9cc57` without edits;
  `wt/sm189-run` is never edited). Launcher or report fixes go to branch `sm196`; commit before resuming (the launcher
  refuses uncommitted edits of its tracked files). Never rebuild the donor data or the plan while the launcher runs
  (the plan sha256 is checked against `sample.json` and the CPU proofs).

## Read-out steps (fresh agent, Sonnet, medium effort; after `SM196 DONE` or `SM196 STOP`)

1. `git -C C:/Users/jonat/workspace/wt/sm196 fetch` and merge `origin/sm196` if it moved. On a STOP: read the `STOP:`
   line and the tail of the matching `gpu/*.out`, fix nothing in the source, and report to the main session.
2. The `report exit` line gives exit 0 (decided) or 2 (pending) and the verdict lines. Tables in `sm196-result.json`
   and `sm196-result.md`. To rerun by hand:
   `cd C:/Users/jonat/workspace/wt/sm196/artifacts/small-model/sm196 && OMP_NUM_THREADS=2 C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe -X utf8 sm196_report.py report`.
   If pending: read `identity.problems` and each comparison's `rule_users` / `nonfinite_users`; for missing users rerun
   the launcher once (resume command) and report.
3. Write `RESULT.md` from `sm196-result.json` and `design.md`:
   - the question; how donor users were built and sampled (size-matched, one donor per slot, truncated to the slot's
     count); the leak exclusion (576 donors, strict rule, chance level, audit validation); the column differences;
   - the rule in plain sentences; the overall line and the three read-outs (users, both LogLosses, difference, 95% CI,
     128+ answers) as one table;
   - report only: existing / deleted cards, each arm vs SM189's b-ctl (what halving the data costs), T24 vs REF,
     training reviews/s, minutes, peak memory, GPU minutes;
   - the training-loss breakdowns (`report_only_training_loss_breakdowns`: by source, donor size, research-export
     donors, slot size); if the overall line is "worse", say which groups lose most (hints for filters);
   - the doubts from design.md (novelty: gate users are among the base's training users; selection; truncation).

   Writing rules for `RESULT.md`:
   - Name every model as "plain name (ID)": "six-layer Tiny Instant-Only with session inputs (SM183), continued on
     2,500 users of the 10k dataset by the write-back screen's control recipe (SM189), seed 2025 (SM196 arm A)";
     "the same on donated reviews, size-matched donors (SM196 arm D)".
   - Write "%", never "points". Full plain sentences. Never name the outside research's author.
   - Donor side: aggregates only. Never write donor names, file names, per-donor counts or donor user ids.
4. Update the status at the top of this file. Commit with `git add -f`: `RESULT.md`, `HANDOFF.md`, `sm196-result.json`,
   `sm196-result.md`; `gpu/check-gpu-sm196.json`, `gpu/smoke-ok`, `gpu/sm196-rows-*.jsonl`, `gpu/gpu-minutes.jsonl`,
   `gpu/launch-sm196-gpu.log`, `gpu/launch-sm196-gpu.nohup`, `gpu/verify.out`, `gpu/smoke.out`, `gpu/train-*.out`,
   `gpu/score.out` (if under 20 MB, else its last 2,000 lines), `gpu/report.out`; each
   `work/sm196-train/*/result.json` copied to `gpu/train-<name>-result.json`.
   - Before committing, check that `gpu/train-sm196-d-don.out` holds only aggregate progress lines (it does by design:
     the trainer logs phase, users done, reviews/s, loss).
   - Never commit `work/`, `data/`, `.npz`, `.pth`, `quiet.json`, `.claude/`, `docs/GPU_OPTIMIZATIONS_LOG.md` or
     anything from `%LOCALAPPDATA%/anki-rwkv-donations/`. Commit as
     `git -c user.name="Jonathan Schoreels" -c user.email="jonathan.schoreels@gmail.com" commit`, message ending in a
     blank line and `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Right before the push, `git fetch` and
     merge `origin/sm196`, then push `sm196`. No force-push, no hook bypass.
5. Do NOT edit `pages/`, `docs/decisions/` or `docs/DATA_QUALITY.md`; the main session does that. Report: the overall
   line and the three differences with CIs; the subsets and the vs-b-ctl context; the breakdowns' largest gaps;
   training speed and GPU hours; the commit.
