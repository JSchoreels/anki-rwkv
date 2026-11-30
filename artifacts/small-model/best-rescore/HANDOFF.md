# Best models on one LogLoss scale (best-rescore): handoff

Status: launcher started 2026-11-30 (hidden via WMI); it waits (no ticket yet) until the Big cool-down with session inputs (SM187) has finished its training and then until `SM187 DONE` / `SM187 STOP` (or the GPU queue is seen empty twice 90 s apart). Then four scoring tickets of about 11-17 minutes each (plus a short second pass for the heaviest user). ETA: SM187 training ends about 20:30 Mon 11-30, `SM187 DONE` about 01:00 Tue 12-01, `BEST DONE` about 02:00 Tue 12-01 (later if other tickets queue first). About 1 GPU hour (the user approved about 2 on 11-30).

## Why the old card and the newer experiments differ (about +0.65% curve, +0.73% instant)

The old headline card values come from show-time scoring of 11-03 to 11-12 (`w8+s8@e2s-query` rows, e.g. `artifacts/small-model/showtime/showtime-report.md` in the main checkout), restricted to 722 users: the 723 users of `wt/sm72s/.../eval-users-732-fit.json` that also have a normal-input row of the big model (1 leak-free epoch) (SM72), which lacks user 4852. The newer setup (SM183, SM185, SM187: `w8+s8hx8@e2s-query`, `--nonfinite-rows --prior-buckets ...`, scorer trees `wt/sm179-run` cd220759 and `wt/sm187-run` 3709e917) uses all 723 users. User 4852 alone has 353,165 test reviews (30.48M vs 30.13M) at a LogLoss of about 0.47 curve / 0.45 instant, so adding that user raises every model's review-weighted LogLoss by about 0.65% (curve) and 0.73% (instant). Nothing else matters: on the same 723 users and the same model, the old `w8+s8` rows and the new `w8+s8hx8` rows have identical benchmark sizes and agree to within 4e-6 review-weighted (at most about 1e-4 for a single user), checked for Small two-head (SM118) and the six-layer Tiny models (SM130); the scorer code is the same for this format; deleted cards (neighbour) and show-time inputs (`e2s-query`) are the same. The old rows on the old 722 users reproduce the card values. `best_table.py` prints these checks for every model with old rows.

## Rows on the one scale (newer setup, 723 users)

| model | rows from |
|---|---|
| the show-time big model (SM91s2), Big two-head release | SM187 (`sm91s2-big-release`, pending: SM187 scores it after its training) |
| the Big cool-down with session inputs (SM187) | SM187 (`sm187-big-ses`, pending) |
| Small two-head (SM118) | SM185 (`sm118-th-release`) |
| the six-layer Tiny two-head model (SM130), the six-layer Tiny Instant-Only model (SM130) | SM183 (`sm130-th-release`, `sm130-io-release`) |
| session arms: SM185 two-head and Instant-Only, SM183 two-head and Instant-Only; the Small Instant-Only control retrain of SM185 | SM185, SM183 |
| Small Instant-Only (SM113) | **this launcher** (`sm113-io-release`; SM185's Instant-Only control is a retrain, not the release, because its G0 failed) |
| the show-time instant-only big model (SM99) | **this launcher** (`sm99-big-inst-e2`) |
| the shipped big model (fork RWKV) | **this launcher** (`fork-shipped-big`; the original weights extracted from the fork's git history, commit 88746a98e, to `wt/best-rescore/work/fork-shipped-big/` (sha256 8fb7fea0...); the fork file now holds SM91s2) |
| the big model (1 leak-free epoch) (SM72) | **this launcher** (`big-leakfree-1ep`) |

Older card models without new rows (the show-time retrain (SM92), the default small model (SM63), the Small Instant-Only model (SM98), the Tiny Instant-Only model (SM101)) are put on the same users from their old `w8+s8` rows (bridge section of the table; no GPU).

## Tickets, paths, patterns

- Launcher: `launch-best-rescore-gpu.sh` (owner `best-rescore`, purpose prefix `Best models on one scale (best-rescore): `, claim gpu, cap 0.8, retries 0.92). Ticket ids are assigned only when it enqueues (after SM187); read them from the log's `ticket:` lines or `C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py status`.
- Scorer tree: `C:/Users/jonat/workspace/wt/best-rescore-run`, detached worktree at 3709e917 (= SM187's scorer tree). Never edit it while this runs; remove it (`git worktree remove`) only after `BEST DONE`.
- Log: `C:/Users/jonat/workspace/wt/best-rescore/artifacts/small-model/best-rescore/gpu/launch-best-rescore-gpu.log` (raw stdout `gpu/launch-best-rescore-gpu.nohup`, scorer `gpu/score.out`, GPU minutes `gpu/gpu-minutes.jsonl`, table run `gpu/table.out`). Rows: `gpu/best-rows-732.jsonl`.
- Patterns: done `BEST DONE`; stopped or failed `BEST STOP` (cause on the earlier `STOP:` line). SM187's log: `C:/Users/jonat/workspace/wt/sm187/artifacts/small-model/sm187/gpu/launch-sm187-gpu.log`, done `SM187 DONE`.
- Wait without polling (Bash, run_in_background): `until grep -qE 'BEST (DONE|STOP)' C:/Users/jonat/workspace/wt/best-rescore/artifacts/small-model/best-rescore/gpu/launch-best-rescore-gpu.log && grep -qE 'SM187 (DONE|STOP)' C:/Users/jonat/workspace/wt/sm187/artifacts/small-model/sm187/gpu/launch-sm187-gpu.log; do sleep 300; done; tail -4 C:/Users/jonat/workspace/wt/best-rescore/artifacts/small-model/best-rescore/gpu/launch-best-rescore-gpu.log`
- Alive (PowerShell): `Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*best-rescore*' } | Select ProcessId, Name`.
- Stop: `touch C:/Users/jonat/workspace/wt/best-rescore/artifacts/small-model/best-rescore/gpu/STOP` (no new ticket starts; a queue cancel alone does not stop the launcher).
- Resume after a stop or a machine restart (scored users are kept; remove `gpu/STOP` first; check that no best-rescore process is alive):
  `$si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0}; Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='"C:\Program Files\Git\usr\bin\bash.exe" -c "export PATH=/usr/bin:/mingw64/bin:$PATH; bash C:/Users/jonat/workspace/wt/best-rescore/artifacts/small-model/best-rescore/launch-best-rescore-gpu.sh >> C:/Users/jonat/workspace/wt/best-rescore/artifacts/small-model/best-rescore/gpu/launch-best-rescore-gpu.nohup 2>&1"'; ProcessStartupInformation=$si}`
- If the fork weights are missing (`work/` is not committed): `git -C C:/Users/jonat/workspace/anki show 88746a98e:qt/aqt/rwkv_inference/RWKV_trained_on_5000_10000.pth > C:/Users/jonat/workspace/wt/best-rescore/work/fork-shipped-big/RWKV_trained_on_5000_10000.pth` (sha256 must start 8fb7fea0).

## Final step (fresh agent, Sonnet, medium effort; after both `BEST DONE` and `SM187 DONE`)

1. `git -C C:/Users/jonat/workspace/wt/best-rescore fetch` and merge `origin/best-rescore` if it moved. On `BEST STOP`, read the `STOP:` line and the tail of `gpu/score.out`; fix nothing; report to the main session.
2. Build the table: `cd C:/Users/jonat/workspace/wt/best-rescore/artifacts/small-model/best-rescore && C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe -X utf8 best_table.py` (seconds). Exit 0 = every row present; exit 2 = a row is pending or misses users (the `pending` list in `best-table.json`; for this launcher's models rerun it once with the resume command, for SM187's rows wait for SM187).
3. Check in `best-table.md` "Checks": for each model with old rows, the old rows on 722 users equal the card value and the max per-user difference old vs new is about 1e-4 or less. Report anything else.
4. Commit with `git add -f` only: `best-table.json`, `best-table.md`, `HANDOFF.md` (status line updated), `gpu/best-rows-732.jsonl`, `gpu/launch-best-rescore-gpu.log`, `gpu/launch-best-rescore-gpu.nohup`, `gpu/score.out`, `gpu/gpu-minutes.jsonl`, `gpu/table.out`. Never `work/`, `data/`, `.pth`, `.npz`, `quiet.json`, `.claude/`, `docs/GPU_OPTIMIZATIONS_LOG.md`; never `git add -A`. Identity `git -c user.name="Jonathan Schoreels" -c user.email="jonathan.schoreels@gmail.com" commit`, message ending with a blank line and `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`; `git fetch` + merge `origin/best-rescore` right before the push; push `best-rescore`. No force-push, no hook bypass.
5. Do NOT edit `pages/` or the main checkout's `factory-curated.json` (the main session updates the headline card). Report the main table (model, curve, instant, users) and the bridge rows, every model as "plain name (ID)", "%" never "points", full plain sentences, never naming the outside research's author; remove the scorer worktree with `git -C C:/Users/jonat/workspace/anki-rwkv worktree remove C:/Users/jonat/workspace/wt/best-rescore-run`.
