# obezag's free inputs: wider clock and card history summaries (SM193): handoff

Status: DONE 2026-12-02 16:12, read-out written in `RESULT.md`. Both arms NO GO (wider clock inputs at 0.02%, card history summaries at 0.05%). GPU minutes: 178.

- The arm trainings on user 6810 at 81,920 reviews ran at 6,823 and 7,510 reviews/s, peaking at 6,229 MiB, and the new weights moved.
- SM189's b-ctl, scored from the new run tree with the flags off, equals SM189's rows exactly (largest difference 0.0).
- The wider-input scorer works for both arms.

`b-clock` training started at 13:14:48.

## Done

- **Worktrees and branches.**
  - Worktree `C:/Users/jonat/workspace/wt/sm193`, branch `sm193` (from `origin/sm191` `74ce434a`), holds the experiment folder `artifacts/small-model/sm193/`. It contains:
    - `design.md` (question, arms, which bar applies with the fork evidence, the pre-registered rule, proofs, doubts);
    - `sm193_common.py`, `sm193_stats.py` with `stats-sm193.json` (scale constants);
    - `sm193_check.py` with `check-cpu-sm193.json` (ALL OK);
    - `sm193_gpu_check.py`, `sm193_report.py`, `launch-sm193-gpu.sh`, `users-decisive.json` (SM189's copy, same sha256).
  - Run tree `C:/Users/jonat/workspace/wt/sm193-run`, branch `sm193-run`: SM189's `37b5561b` plus commit `4ff6dd6e` (`rwkv/extra_inputs.py`, `scripts/sm31_inputs.py`, `scripts/sm189_train.py`). It adds the opt-in `SM193_INPUTS=clock|hist`; unset, nothing changes.
- **Arm X `b-clock`** (obezag's v2-xa extension), 6 columns:
  - the time since the last answer of the same note, deck and preset at show time, end-to-start;
  - gaps under 5 minutes are clamped to 5 minutes;
  - one "no earlier review" flag each.
  - It is judged at the free bar, 0.02%. The deck and preset clocks need a few bytes per deck or preset. The note clock can be read at show time with one indexed revlog query.
- **Arm H `b-hist`** (obezag's v2-xabdfhijklmn), 4 columns:
  - the card's last successful interval and its longest successful interval;
  - its distinct study days;
  - a "no successful interval yet" flag.
  - It is judged at the costed bar, 0.05%, because it needs about 10 new bytes per card in the fork.
- **CPU proofs (all OK):**
  - C0: the trees are as stated.
  - C1: with the flags off, the batches equal SM189's bit for bit, and the phase lists are identical.
  - C1b: with the flags on, only the inserted columns differ.
  - C2: the inputs are leak-free (prefix recomputation with the current review's rating and duration randomized, 3 users x 150 reviews, 0 mismatches), and the query rows equal the update rows.
  - C3: all values are finite and in range.
  - C4: step 0 equals the base model (logits identical); parameters grow by +768 (clock) and +512 (hist) over 185,825.
  - C5: the CPU trainer smoke runs for both arms.
  - C6: SM189's b-ctl rows are verified.
- **Reused read-only (never edit):**
  - SM189's rows `wt/sm189/artifacts/small-model/sm189/gpu/sm189-rows-{732,decisive}.jsonl` (label `b-ctl/...`);
  - SM189's dumps `wt/sm189/work/sm189-dump/`;
  - SM189's checkpoint `wt/sm189/work/sm189-train/sm189-b-ctl/`;
  - SM189's run tree `wt/sm189-run`.

## Tickets (one launcher, owner sm193, purpose prefix `Free inputs screen (SM193): `)

| order | step | expected GPU minutes |
|---|---|---|
| 1 | GPU smoke `sm193_gpu_check.py` | done, 1.5 |
| 2 | train `sm193-b-clock` (SM193_INPUTS=clock) | 45-55 |
| 3 | score b-clock: REF 732 (dump), REF decisive (dump), T24 732 | 40-55 |
| 4 | train `sm193-b-hist` (SM193_INPUTS=hist), score the same three | 85-110 |
| 5 | read-out `sm193_report.py report` (with dumps) | CPU, 10-15 |

ETA: **`SM193 DONE` about 16:35 Wed 12-02** (range 16:15-17:30). GPU estimate about 3.3 h. The hard stop is 5 h (`BUDGET_TOTAL` 300: no ticket starts if the minutes used plus its expected minutes exceed it).

## Paths and patterns

- **Log:** `C:/Users/jonat/workspace/wt/sm193/artifacts/small-model/sm193/gpu/launch-sm193-gpu.log`.
- **Other files in `gpu/`:**
  - raw stdout `launch-sm193-gpu.nohup`;
  - reuse check `verify.out`;
  - smoke `smoke.out` + `check-gpu-sm193.json` + `C:/Users/jonat/workspace/wt/sm193/work/sm193-gpu-check/*.log`;
  - trainers `train-<name>.out`, scorer `score.out`, GPU minutes `gpu-minutes.jsonl`, report `report.out`.
- **Checkpoints:** `C:/Users/jonat/workspace/wt/sm193/work/sm193-train/sm193-b-{clock,hist}/` (`master.pth`, `result.json`). Dumps are in `wt/sm193/work/sm193-dump/{732,decisive}/`.
  - `work/` is NOT git-ignored in this worktree: never `git add -A`, never commit `work/`, `.pth` or `.npz`.
  - `artifacts/` IS git-ignored: add files with `git add -f`.
- **Rows:** `gpu/sm193-rows-732.jsonl` and `gpu/sm193-rows-decisive.jsonl` (tags `b-clock`, `b-hist`).
- **Log patterns:**
  - done: `SM193 DONE`;
  - stopped or failed: `SM193 STOP` (the cause is on an earlier line starting `STOP:`);
  - read-out: the `report exit` line.
- **Alive check (PowerShell):** `Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*sm193*' } | Select ProcessId, Name`.
- **Queue:** `C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py status`.
- **Wait without polling,** matching only NEW lines (Bash, run_in_background):
  `LOG=C:/Users/jonat/workspace/wt/sm193/artifacts/small-model/sm193/gpu/launch-sm193-gpu.log; N=$(wc -l < $LOG); until tail -n +$((N+1)) $LOG | grep -qE 'SM193 (DONE|STOP)'; do sleep 300; done; tail -8 $LOG`
- **Stop:** `touch C:/Users/jonat/workspace/wt/sm193/artifacts/small-model/sm193/gpu/STOP`.
  - No new ticket starts, and a running training finishes its ticket.
  - A queue cancel does not stop the launcher.
  - The launcher checks the quiet/break window (`sm135_block.py`) before every ticket.
- **Resume after a stop or a machine restart.** What is kept: finished trainings (`result.json` status complete), `gpu/smoke-ok` and users already scored. An interrupted training restarts from scratch. Before resuming, remove `gpu/STOP` and check that no sm193 process is alive. Then run:
  `$si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0}; Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='"C:\Program Files\Git\usr\bin\bash.exe" -c "export PATH=/usr/bin:/mingw64/bin:$PATH; bash C:/Users/jonat/workspace/wt/sm193/artifacts/small-model/sm193/launch-sm193-gpu.sh >> C:/Users/jonat/workspace/wt/sm193/artifacts/small-model/sm193/gpu/launch-sm193-gpu.nohup 2>&1"'; ProcessStartupInformation=$si}`
  Without the `>> ... 2>&1` redirect, the hidden bash hangs before its first line.
- **If a fix is needed:**
  - Never fix in the run tree `wt/sm193-run`: the identity check requires `4ff6dd6e` exactly, and SM189's `wt/sm189-run` is never edited.
  - Launcher or report fixes go to branch `sm193`. Commit before resuming: the launcher refuses uncommitted edits of its tracked files.

## Read-out steps (fresh agent, Sonnet, medium effort; after `SM193 DONE` or `SM193 STOP`)

1. Run `git -C C:/Users/jonat/workspace/wt/sm193 fetch` and merge `origin/sm193` if it moved. On a STOP: read the `STOP:` line and the tail of the matching `gpu/*.out`, fix nothing in the source, and report to the main session.
2. The `report exit` line gives exit 0 (decided) or 2 (pending) and the two verdict lines. The tables are in `sm193-result.json` and `sm193-result.md`.
   - To rerun the report by hand: `cd C:/Users/jonat/workspace/wt/sm193/artifacts/small-model/sm193 && OMP_NUM_THREADS=2 C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe -X utf8 sm193_report.py report`. It takes a few minutes; `--no-dumps` skips the gap bins.
   - If the read-out is pending: read `comparisons` -> `rule_users` / `nonfinite_users`, and `identity.problems`. For missing users, rerun the launcher once (resume command) and report.
3. Write `RESULT.md` from `sm193-result.json`:
   - the question, from design.md;
   - each arm's exact inputs and its bar, with the fork evidence (design.md "Which bar applies");
   - the rule, in plain sentences;
   - per arm: the verdict (`verdicts`: GO / NO GO at its bar, and whether it would pass 0.02% and 0.05%);
   - the 6 comparisons as one table (arm x set / format, users, both LogLosses, difference, 95% CI);
   - report-only: the 128+ answers column, the gap bins (`report_only_gap_bins`), each model's T24-versus-REF format cost, training reviews/s, minutes and peak memory (`training`), GPU minutes;
   - the side finding from design.md: the fork's bridge passes `show_millis: None`, so the session inputs appear to be zeros in the app.

   Writing rules for `RESULT.md`:
   - Name every model as "plain name (ID)":
     - "six-layer Tiny Instant-Only with session inputs (SM183), retrained by the write-back screen's control recipe (SM189), seed 2025";
     - "the same with the wider clock inputs (SM193)";
     - "the same with card history summaries (SM193)".
   - Keep obezag's IDs exactly as written: v2-xa, v2-xabdfhijklmn.
   - Write "%", never "points".
   - Use full plain sentences.
   - Never name the outside research's author.
4. Update the status at the top of this file. Commit with `git add -f`:
   - `RESULT.md`, `HANDOFF.md`, `sm193-result.json`, `sm193-result.md`;
   - `gpu/check-gpu-sm193.json`, `gpu/smoke-ok`, `gpu/sm193-rows-*.jsonl`, `gpu/gpu-minutes.jsonl`;
   - `gpu/launch-sm193-gpu.log`, `gpu/launch-sm193-gpu.nohup`, `gpu/verify.out`, `gpu/smoke.out`, `gpu/train-*.out`;
   - `gpu/score.out` if it is under 20 MB, else its last 2,000 lines;
   - `gpu/report.out`;
   - each `work/sm193-train/*/result.json`, copied to `gpu/train-<name>-result.json`.

   Commit rules:
   - Never commit `work/`, `data/`, `.npz`, `.pth`, `quiet.json`, `.claude/` or `docs/GPU_OPTIMIZATIONS_LOG.md`.
   - Commit as `git -c user.name="Jonathan Schoreels" -c user.email="jonathan.schoreels@gmail.com" commit`, with a message ending in a blank line and `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
   - Right before the push, run `git fetch` and merge `origin/sm193`. Then push `sm193`.
   - No force-push, no hook bypass.
5. Do NOT edit `pages/`, `docs/decisions/` or `docs/OBEZAG_V2O_TRACKING.md`; the main session does that. Report:
   - each arm's verdict and its bar;
   - the 6 differences with their CIs, and the 128+ answers;
   - training speed and GPU hours;
   - the commit.
