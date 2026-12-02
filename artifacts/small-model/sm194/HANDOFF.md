# obezag's creation-time inputs (SM194) and the DQ07 scoring check: handoff

Status: RUNNING since 16:47 Wed 2026-12-02 (launcher PID 432 via WMI). The GPU smoke passed at 16:49 (2 minutes): both arm trainings on user 6810 at 81,920 reviews ran at 6,506 (create) and 6,666 (sib) reviews/s, peaking at 6,227 MiB, and their new weights moved; SM189's b-ctl rescored from the new run tree with the flags off equals SM189's rows exactly (largest difference 0.0); both wider-input scorers and both DQ07 scorers give finite LogLoss (user 5: SM189 0.403198, codes 0.403293, notes 0.403493). DQ07 scoring `b-ctl-ids64` started 16:49.

## Done

- **Data join (before the design).** `sm194_join.py` -> `join-check.json`: all 10,000 users join exactly. Revlogs by the shared parquet row index (5,804 users have the -id rows in another order), rating/state/duration identical on every row, card ids one to one, cards tables row-aligned, note and deck pairs one to one, the same deleted cards (26.8% of reviews). The -id export recomputes `day_offset`, `elapsed_days` and `elapsed_seconds` from show times, so only its ids are used.
- **Worktrees and branches.**
  - Worktree `C:/Users/jonat/workspace/wt/sm194`, branch `sm194` (from `origin/sm193` `7345981b`), holds the experiment folder `artifacts/small-model/sm194/`:
    - `design.md` (data join, arms, why two arms, leak handling (no deck input), fork evidence for the free bar, the DQ07 analysis, the pre-registered rule, proofs, doubts);
    - `sm194_join.py` with `join-check.json`; `sm194_common.py`; `sm194_stats.py` with `stats-sm194.json` (scale constants);
    - `sm194_check.py` with `check-cpu-sm194.json`; `sm194_gpu_check.py`; `sm194_report.py`; `launch-sm194-gpu.sh`; `users-decisive.json` (SM189's copy, same sha256).
  - Run tree `C:/Users/jonat/workspace/wt/sm194-run`, branch `sm194-run`: SM193's `4ff6dd6e` plus commit `1ad7cd22` (`rwkv/extra_inputs.py`, `rwkv/data_processing.py`, `scripts/sm189_train.py`). Opt-in `SM194_INPUTS=create|sib` and `SM194_IDS64=codes|notes`; unset, nothing changes.
- **Arm C `b-create`** (obezag's v2-xab and the batch part of v2-xabdf), 4 columns: delay from card creation to the card's first show, an invalid-id flag, the gap to the nearest other note created before the show, a batch flag (gap <= 10 ms). Free, 0.02% bar.
- **Arm S `b-sib`** (obezag's v2-xabd), 3 columns: the note's cards created so far, the card's creation rank among them, a one-creation-event flag (all within 1 s). Free, 0.02% bar.
- **No deck input:** the dataset's deck is the final one, created after the review for 16% of existing-card and 86% of deleted-card reviews (would leak later moves and deletions).
- **Rule:** SM193's three read-outs plus the existing cards of the 732 set at REF, each at most -0.02% with the CI below 0.
- **DQ07:** SM189's b-ctl rescored on the 732 set at REF with `SM194_IDS64=codes` (int64 id codes, streams unchanged) and `=notes` (one note stream per deleted card), against SM189's rows; report only.
- **CPU proofs (all OK, `check-cpu-sm194.json`):**
  - C0: the trees are as stated.
  - C1: with the flags off, the batches equal SM189's bit for bit, and the phase lists are identical for both arms.
  - C1b: with the flags on, only the inserted columns differ (4 for create, 3 for sib).
  - C1c: DQ07 `codes` keeps the stream structure and gives one note id per note stream (user 4: 1,733 streams, 1,715 ids before); `notes` gives one note stream per deleted card (user 4: 2,076 streams; user 5: 2,519 -> 4,262).
  - C2: leak-free (prefix recomputation with the current review's rating and duration randomized, and snapshot tables cut to creation times <= show(k); 3 users x 150 reviews, 0 mismatches), and the query rows equal the update rows.
  - C3: all values finite and in range; C4: step 0 equals the base model (logits identical), parameters +512 (create) and +384 (sib) over 185,825; C5: the CPU trainer smoke runs for both arms; C6: SM189's b-ctl rows verified, selftest reproduces SM189's numbers.
- **Reused read-only (never edit):** SM189's rows `wt/sm189/artifacts/small-model/sm189/gpu/sm189-rows-{732,decisive}.jsonl` (label `b-ctl/...`), dumps `wt/sm189/work/sm189-dump/`, checkpoint `wt/sm189/work/sm189-train/sm189-b-ctl/`, run tree `wt/sm189-run`.

## Tickets (one launcher, owner sm194, purpose prefix `Creation-time inputs screen (SM194): `)

| order | step | expected GPU minutes |
|---|---|---|
| 1 | GPU smoke `sm194_gpu_check.py` | done, 2.0 |
| 2 | DQ07: score b-ctl with `SM194_IDS64=codes`, then `=notes` (732 set, REF; failures logged, not fatal) | 2 x 11-14 |
| 3 | train `sm194-b-create` (SM194_INPUTS=create) | 48-55 |
| 4 | score b-create: REF 732 (dump), REF decisive (dump), T24 732 | 40-55 |
| 5 | train `sm194-b-sib` (SM194_INPUTS=sib), score the same three | 90-110 |
| 6 | read-out `sm194_report.py report` (with dumps) | CPU, 10-15 |

ETA: **`SM194 DONE` about 20:30 Wed 12-02** (range 20:00-21:30): DQ07 done about 17:12, b-create trained about 18:05 and scored about 18:45, b-sib trained about 19:35 and scored about 20:20, then the CPU read-out. GPU estimate about 3.5 h. The hard stop is 5 h (`BUDGET_TOTAL` 300: no ticket starts if the minutes used plus its expected minutes exceed it).

## Paths and patterns

- **Log:** `C:/Users/jonat/workspace/wt/sm194/artifacts/small-model/sm194/gpu/launch-sm194-gpu.log`.
- **Other files in `gpu/`:** raw stdout `launch-sm194-gpu.nohup`; reuse check `verify.out`; smoke `smoke.out` + `check-gpu-sm194.json` + `C:/Users/jonat/workspace/wt/sm194/work/sm194-gpu-check/*.log`; trainers `train-<name>.out`; scorer `score.out`; GPU minutes `gpu-minutes.jsonl`; report `report.out`.
- **Checkpoints:** `C:/Users/jonat/workspace/wt/sm194/work/sm194-train/sm194-b-{create,sib}/` (`master.pth`, `result.json`). Dumps in `wt/sm194/work/sm194-dump/{732,decisive}/`.
  - `work/` is NOT git-ignored in this worktree: never `git add -A`, never commit `work/`, `.pth` or `.npz`.
  - `artifacts/` IS git-ignored: add files with `git add -f`.
- **Rows:** `gpu/sm194-rows-732.jsonl` (tags `b-ctl-ids64`, `b-ctl-notes64`, `b-create`, `b-sib`) and `gpu/sm194-rows-decisive.jsonl` (`b-create`, `b-sib`).
- **Log patterns:** done `SM194 DONE`; stopped or failed `SM194 STOP` (the cause is on an earlier line starting `STOP:`); read-out: the `report exit` line; DQ07: `DQ07 scored`.
- **Alive check (PowerShell):** `Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*sm194*' } | Select ProcessId, Name`.
- **Queue:** `C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py status`.
- **Wait without polling,** matching only NEW lines (Bash, run_in_background):
  `LOG=C:/Users/jonat/workspace/wt/sm194/artifacts/small-model/sm194/gpu/launch-sm194-gpu.log; N=$(wc -l < $LOG); until tail -n +$((N+1)) $LOG | grep -qE 'SM194 (DONE|STOP)'; do sleep 300; done; tail -10 $LOG`
- **Stop:** `touch C:/Users/jonat/workspace/wt/sm194/artifacts/small-model/sm194/gpu/STOP`. No new ticket starts; a running training finishes its ticket. A queue cancel does not stop the launcher. The launcher checks the quiet window (`sm135_block.py`) before every ticket.
- **Resume after a stop or a machine restart.** Kept: finished trainings (`result.json` status complete), `gpu/smoke-ok`, users already scored. An interrupted training restarts from scratch. Before resuming, remove `gpu/STOP` and check that no sm194 process is alive. Then run (PowerShell):
  `$si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0}; Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='"C:\Program Files\Git\usr\bin\bash.exe" -c "export PATH=/usr/bin:/mingw64/bin:$PATH; bash C:/Users/jonat/workspace/wt/sm194/artifacts/small-model/sm194/launch-sm194-gpu.sh >> C:/Users/jonat/workspace/wt/sm194/artifacts/small-model/sm194/gpu/launch-sm194-gpu.nohup 2>&1"'; ProcessStartupInformation=$si}`
  Without the `>> ... 2>&1` redirect, the hidden bash hangs before its first line.
- **If a fix is needed:** never fix in the run tree `wt/sm194-run` (the identity check requires `1ad7cd22` exactly; `wt/sm189-run` and `wt/sm193-run` are never edited). Launcher or report fixes go to branch `sm194`; commit before resuming (the launcher refuses uncommitted edits of its tracked files).

## Read-out steps (fresh agent, Sonnet, medium effort; after `SM194 DONE` or `SM194 STOP`)

1. `git -C C:/Users/jonat/workspace/wt/sm194 fetch` and merge `origin/sm194` if it moved. On a STOP: read the `STOP:` line and the tail of the matching `gpu/*.out`, fix nothing in the source, and report to the main session.
2. The `report exit` line gives exit 0 (decided) or 2 (pending) and the verdict lines (two arms, two DQ07 scorings). The tables are in `sm194-result.json` and `sm194-result.md`.
   - To rerun the report by hand: `cd C:/Users/jonat/workspace/wt/sm194/artifacts/small-model/sm194 && OMP_NUM_THREADS=2 C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe -X utf8 sm194_report.py report` (a few minutes; `--no-dumps` skips the gap bins).
   - If pending: read `comparisons` -> `rule_users` / `nonfinite_users`, and `identity.problems`. For missing users, rerun the launcher once (resume command) and report.
3. Write `RESULT.md` from `sm194-result.json`:
   - the question and the data join, from design.md;
   - each arm's exact inputs and its bar with the fork evidence (design.md "Which bar applies"), and why there is no deck input;
   - the rule in plain sentences (four read-outs, the existing-cards one is new);
   - per arm: the verdict (`verdicts`: GO / NO GO at 0.02%, and whether it would pass 0.05%);
   - the 8 comparisons as one table (arm x read-out, users, both LogLosses, difference, 95% CI), plus the report-only deleted-card rows;
   - DQ07 (`dq07`): both scorings on all / existing / deleted reviews, the verdict line, and what it means (design.md Part A: streams versus id codes; the fork cannot have the collision);
   - report-only: 128+ answers, gap bins (`report_only_gap_bins`), each model's T24-versus-REF format cost, training reviews/s, minutes and peak memory (`training`), GPU minutes.

   Writing rules for `RESULT.md`:
   - Name every model as "plain name (ID)": "six-layer Tiny Instant-Only with session inputs (SM183), retrained by the write-back screen's control recipe (SM189), seed 2025"; "the same with creation-time inputs (SM194)"; "the same with sibling inputs (SM194)".
   - Keep obezag's IDs exactly as written: v2-xab, v2-xabd, v2-xabdf.
   - Write "%", never "points". Use full plain sentences. Never name the outside research's author.
4. Update the status at the top of this file. Commit with `git add -f`:
   - `RESULT.md`, `HANDOFF.md`, `sm194-result.json`, `sm194-result.md`;
   - `gpu/check-gpu-sm194.json`, `gpu/smoke-ok`, `gpu/sm194-rows-*.jsonl`, `gpu/gpu-minutes.jsonl`;
   - `gpu/launch-sm194-gpu.log`, `gpu/launch-sm194-gpu.nohup`, `gpu/verify.out`, `gpu/smoke.out`, `gpu/train-*.out`;
   - `gpu/score.out` if it is under 20 MB, else its last 2,000 lines; `gpu/report.out`;
   - each `work/sm194-train/*/result.json`, copied to `gpu/train-<name>-result.json`.

   Commit rules: never commit `work/`, `data/`, `.npz`, `.pth`, `quiet.json`, `.claude/` or `docs/GPU_OPTIMIZATIONS_LOG.md`. Commit as `git -c user.name="Jonathan Schoreels" -c user.email="jonathan.schoreels@gmail.com" commit`, message ending in a blank line and `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Right before the push, `git fetch` and merge `origin/sm194`, then push `sm194`. No force-push, no hook bypass.
5. Do NOT edit `pages/`, `docs/decisions/`, `docs/OBEZAG_V2O_TRACKING.md` or `docs/DATA_QUALITY.md`; the main session does that. Report: each arm's verdict and bar; the 8 differences with CIs and the 128+ answers; the DQ07 changes (all / existing / deleted); training speed and GPU hours; the commit.
