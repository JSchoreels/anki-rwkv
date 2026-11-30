# WL01 handoff (SM-2 workload vs FSRS at equal memorized)

Worktree `C:/Users/jonat/workspace/wt/wl01`, branch `wl01`. Code commit of the running processes: `7afb738c` (clean tree for `wl01.py`). Read [design.md](design.md) and the pilot [RESULT.md](RESULT.md) first.

**Status (2026-11-30 13:20): full run DONE (8 shards, 3,433 users, 0 errors) and aggregated; RESULT.md, tables.md, summary.json, per_user.jsonl.gz written. Nothing left running.**

## Running job (CPU only, no GPU)

- Launched 2026-11-30 11:36 by `launch_full.ps1`: 8 hidden WMI processes (`wl01.py --shard i --nshards 8`, OMP_NUM_THREADS=1), PIDs 47952, 1640, 59952, 18592, 59876, 58972, 59572, 51760.
- Users: `work/eligible.txt` (3,433 users, same as `eligible.txt`); the 200 pilot users were copied in already.
- Output: one JSON per user in `artifacts/workload/wl01/work/full/user_<id>.json` (resumable: finished users are skipped). Logs: `work/full_<i>.log`.
- Expected end: about 13:40 (16.7 CPU-seconds per user).
- **DONE pattern:** `grep -h "SHARD DONE" work/full_*.log | wc -l` prints 8, and `ls work/full/user_*.json | wc -l` prints 3433.
- If a shard died (fewer than 8 DONE lines and its log stopped growing, e.g. after a power event): rerun `powershell -File launch_full.ps1` from this folder; finished users are skipped. Do not start it while shards are still running.

## Follow-up (fresh Sonnet agent, medium effort)

From `C:/Users/jonat/workspace/wt/wl01/artifacts/workload/wl01`:

1. `C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe aggregate.py --runs work/full --out-md tables.md --out-json summary.json --pack per_user.jsonl.gz`
2. Check the first line of `tables.md`: users 3433, errors 0 (or list the errors).
3. Rewrite `RESULT.md` with the full-run numbers from `tables.md` (same structure; remove the PILOT banner; keep the caveats; full sentences; "%" never "points"; FSRS-7 not "FSRS-Instant"; never name the outside research's author). Put the full tables after the plain-words section (or link `tables.md`).
4. `git fetch` + merge `origin/main` into `wl01`, then `git add -f artifacts/workload/wl01/{RESULT.md,tables.md,summary.json,per_user.jsonl.gz}`, commit as `git -c user.name="Jonathan Schoreels" -c user.email="jonathan.schoreels@gmail.com" commit` with the `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>` trailer, and push `wl01`. Never commit `work/`.
5. Tell the main session the headline numbers; it decides whether to log WL01 in `docs/decisions/DECISIONS.md` on main and whether to merge `wl01`.
