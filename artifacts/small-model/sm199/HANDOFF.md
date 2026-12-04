# Five-layer Tiny with a shared-bottleneck write-back (SM199): handoff

Status: **DONE Fri 2026-12-04 07:03 (`SM199 DONE`, 728 GPU minutes); read out in `RESULT.md` (report exit 2 PENDING only because 6 longest users ran out of memory in the writer scorer: 717 of 723 users; by its code the verdict would be PARTIAL: REF passes for both seeds, T24 does not).** History: RUNNING since Thu 2026-12-03 18:56 (relaunch after a smoke failure). First launch 11:05 waited for the extra pass on Big (SM198 DONE 18:42), then the GPU smoke stopped at 18:48: G2 (memory) passed, G3 (scorer) failed. Cause: the scorer never registers the NVRTC WKV operators (card / note writes run through the state codecs), and the deck:0 write (float deck state) goes through `interleaved_wkv` -> `RWKV7_WKV` on CUDA: `torch.ops.rwkv has no attribute rwkv7_wkv_forward_float`. Fix: run tree **`bef15a04`** (`ensure_cuda_wkv()` in the scorer hook, shared writer on CUDA only; CPU proofs ALL OK again). `sm199_gpu_check.py` now runs G3 first and records the log tail of a failed scoring. Second smoke 18:56-18:59 PASSED: G3 zero gate = stock at REF (max 1.0e-6) and T24 (five layers 1.0e-6, six layers 2.0e-6), init writes change rows (2.3e-3 / 2.2e-3); G2 cap 81,920 (peak a 8,278 MiB, c 8,983, b 6,214); speed a 30,453 reviews/s, b 59,153. Idea, arms and recipe suggested by Logic (Anki RWKV Discord); ported by hand from `Logiquo/anki-rwkv@08fc4c59` (+ `5bfa2b74`).

**ETA `SM199 DONE`: about 05:30-07:00 Fri 12-04** (launcher estimate 06:47 with its 1.15 x margin). The report-only six-layer + writer arm (c25) will most likely be skipped by the 840-minute budget: its training is about 130-150 min plus 115 min of scoring, and the primary arms use about 620-700 GPU minutes (writer arm a trains at 30.5k reviews/s, about 2 h per training).

## What was done

- **Run tree** `C:/Users/jonat/workspace/wt/sm199-run`, branch `sm199-run` = **`bef15a04`** (was `a45887ad`; fix of 12-03 18:5x) = the Small write-back run tree (SM195) `7b7a86c7` + two files (CPU proof C0):
  - `expertium/model/sm189_writeback.py`: `SharedBottleneckWriters` (B = 24, card / deck / note, 18,424 parameters, init and formulas of `design.md` section 1), `PicardShared` (each stream written at its own layer-0 step; h_s = the residual stream right after that step; h_sup after user:0; K = 3; gradient through the last 2 passes; a proof-only write mask and the one-row-at-a-time online reference), `install_scorer` picks the shared writer from the state dict (`fc_sup.weight`). SM189's classes and the default scorer path are unchanged.
  - `scripts/sm199_train.py`: from scratch (`torch.manual_seed(seed)`, master, then writer, then the BF16 copy), Logic's 5k scratch recipe: Muon 2.5e-3 (momentum 0.95, weight decay 0.01, `adjust_lr_fn` original) for 2-D weights (names without "scale" / "W_g"), AdamW 7e-4 (0.9 / 0.99, eps 1e-8, decay 0.01 for other >= 2-D tensors, else 0), warm-up 20 steps, constant to 70%, `one_minus_sin` to 0, one user per update (5,000 steps), clip 1.0, hard labels (instant 4-class CE), our inputs (`e2s-query`, deleted cards `neighbour`, session inputs), the 5,000 gate users shuffled by `random.Random(seed)`, one pass, first `max-reviews` reviews per user.
- **T24 deck-state finding (the open check):** our scorer's state codecs cover the card and note streams only (`scripts/state_vq.py` `STATE_STREAMS = (0, 2)`; both REF `w8+s8hx8` (IntScoreCodec) and T24 `w8+lr2.16.4q8x8` (LowRankScoreCodec) are installed through `state_vq.set_scoring` on those streams only). The deck state runs in float at REF and at T24, for the control and the writer arms alike. So the deck:0 write runs through the float interleaved WKV (`written_layer` -> `interleaved_wkv`, `state_vq_slot` = -1), with **no codec work needed**; card:0 and note:0 writes use SM189's write-aware codec loop (`coded_wkv`). Deck is scored at REF and T24. (In the phone the deck state may be stored in another format; that question is the same for the control and is not part of this screen.)
- **CPU proofs ALL OK** (`check-cpu-sm199.json`, 170 s, CPU only):
  - C1: SM195's path is bit for bit equal between `wt/sm195-run` and `wt/sm199-run`. This covers SM189's two-writer training logits and all 194 gradient tensors, and the scorer hook (fp32 and w8).
  - C2: parameter counts. Writer 18,424 (3,352 shared + 3 x 5,024); five-layer 166,100 + 18,424 = **184,524**; six-layer 185,825; six-layer + writer 204,249. h_sup = user:0 (step 4 of both models); the written steps are 0, 1, 2. The init values are checked.
  - C3: the writer equals the design's formulas, written out independently (max 2.4e-7), and the write equals one RWKV-7 step S + (v - S k)(a k)^T (4.8e-7).
  - C4: writers off, and the zero gate, equal the stock forward bit for bit, for the logits and every trunk gradient (five layers: 137 gradient tensors, six layers: 162; max difference 0.0).
  - C5: no leak. Future perturbation: 0.0. An answer row's inputs reach its own query: 0.0 (6 rows checked). The deck and note answer rows equal the card answer rows. The writes change the logits.
  - C6: Picard K = 8 equals the true online recurrence within 1.7e-6 to 7.6e-6 (logits, 2 users, init gates and raised gates). **K = 3 (the trained and scored depth, as SM189 / SM190) differs from online by 1.7e-3 to 2.3e-3 at the init gates and by 2.8e-2 to 7.5e-2 with every gate raised**, on the trained SM183 trunk that never saw writes. This is a caveat for any later shipping (a phone runs online). The screen trains and scores at K = 3 consistently.
  - C7: scorer CPU REF. The zero gate equals the stock rows (0.0) on the five-layer cut and the six-layer model; the init writes change the rows; the rows carry 166,100 and 185,825 parameters; the hook line says `sm199_writer: shared`, streams card / deck / note.
  - C8: trainer smoke for arms a / b / c from scratch (1 user, 1,200 reviews).
- **Report** `sm199_report.py` (rule of `design.md` section 4, Option B; `selftest` OK).
- **Launcher** `launch-sm199-gpu.sh` (dry run: 19 tickets).
- `users-decisive.json` (SM190's copy, sha256 `3edad607...`).

## Tickets (one launcher, owner sm199, purpose prefix `Five-layer Tiny with shared write-back (SM199): `)

| order | step | expected GPU min |
|---|---|---|
| 0 | wait for `SM198 DONE` / `SM198 STOP` (the last launch / end line of `wt/sm198/.../gpu/launch-sm198-gpu.log`), polling every 5 min | 0 |
| 1 | GPU smoke `sm199_gpu_check.py`: G2 = arms a and c (writer) on gate user 6810 at 81,920 reviews, peak <= 10,400 MiB, else 40,960 for ALL arms (`gpu/max-reviews`), b measured; G2b = 20-user speed probes a / b; G3 = scorer zero gate = stock at REF (<= 3e-6) and T24 (<= 3e-4, mean <= 1e-4) on the five-layer cut, T24 on six layers, init writes live | 25 |
| 2 | train b25 (six-layer control, seed 2025), score 732 REF (dumps), decisive REF (dumps), 732 T24 | 50 + 47 |
| 3 | train a25 (five-layer + writer, seed 2025), score the same three | ~110 + 115 |
| 4 | interim read-out, seed 2025 only (log line `seed 2025 read-out`, `gpu/report-2025.out`) | CPU |
| 5 | train b26, score 732 REF, decisive REF | 50 + 32 |
| 6 | train a26, score 732 REF, decisive REF | ~110 + 55 |
| 7 | c25 (six-layer + writer, report only), only if used + its ~230 min fit in 840: train, score 732 REF, decisive REF, 732 T24 | ~115 + 115 |
| 8 | read-out `sm199_report.py report` (with dumps: gap bins, within-user AUC) | CPU |

Ordering note: `design.md` listed c in the seed-2025 block. The launcher runs it last because it is report-only, so the hard stop can only cut c, never a primary arm. Training minutes for a / b / c are re-estimated from the smoke's reviews/s.

## Paths and patterns

- Log: `C:/Users/jonat/workspace/wt/sm199/artifacts/small-model/sm199/gpu/launch-sm199-gpu.log`. Other files in the same `gpu/` folder: raw stdout `launch-sm199-gpu.nohup`; smoke `smoke.out`, `check-gpu-sm199.json`, `max-reviews` and `C:/Users/jonat/workspace/wt/sm199/work/sm199-gpu-check/*.log`; trainers `train-sm199-<tag>.out`; scorer `score.out`; GPU minutes `gpu-minutes.jsonl`; reports `report-2025.out` and `report.out`.
- Checkpoints: `C:/Users/jonat/workspace/wt/sm199/work/sm199-train/sm199-{a25,b25,c25,a26,b26}/` (`master.pth`, `writers.pth`, `result.json`). Dumps: `wt/sm199/work/sm199-dump/{732,decisive}/`. Rows: `gpu/sm199-rows-732.jsonl`, `gpu/sm199-rows-decisive.jsonl` (labels `<tag>/<format>@e2s-query`). `work/` is NOT git-ignored here: never `git add -A`, never commit `work/`, `.pth`, `.npz`.
- Log patterns: done `SM199 DONE`; stopped or failed `SM199 STOP` (cause on an earlier line starting `STOP:`); `report exit` gives the read-out.
- Alive (PowerShell): `Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*sm199*' } | Select ProcessId, Name` (relaunched as PID 4988). Queue: `C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py status`.
- **Wait without polling, matching only NEW lines** (Bash, run_in_background):
  `LOG=C:/Users/jonat/workspace/wt/sm199/artifacts/small-model/sm199/gpu/launch-sm199-gpu.log; N=$(wc -l < $LOG); until tail -n +$((N+1)) $LOG | grep -qE 'SM199 (DONE|STOP)'; do sleep 300; done; tail -12 $LOG`
- Stop: `touch C:/Users/jonat/workspace/wt/sm199/artifacts/small-model/sm199/gpu/STOP`. No new ticket starts, and the wait for SM198 ends with a STOP. A running training finishes its ticket (no snapshots). A queue cancel does not stop the launcher. The launcher checks the quiet window (`sm135_block.py`, `quiet.json`) and `gpu/STOP` before every ticket.
- **Resume** after a stop or a machine restart. The launcher keeps finished trainings (`result.json` status complete), `gpu/smoke-ok` and users already scored; an interrupted training restarts from scratch. First remove `gpu/STOP` and check that no sm199 process is alive. Then run (PowerShell):
  `$si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0}; Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='"C:\Program Files\Git\usr\bin\bash.exe" -c "export PATH=/usr/bin:/mingw64/bin:$PATH; bash C:/Users/jonat/workspace/wt/sm199/artifacts/small-model/sm199/launch-sm199-gpu.sh >> C:/Users/jonat/workspace/wt/sm199/artifacts/small-model/sm199/gpu/launch-sm199-gpu.nohup 2>&1"'; ProcessStartupInformation=$si}`
  (Without the `>> ... 2>&1` redirect the hidden bash hangs before its first line.) After SM198 has ended, a resume goes straight past the wait.
- If a source fix is needed:
  1. Make a new commit in `wt/sm199-run` only, and only while no SM199 ticket runs.
  2. Set `RUN_COMMIT` in the launcher (or pass `RUN_COMMIT_OVERRIDE`).
  3. Update `CHANGED` / `RUN_BASE` in `sm199_check.py` if needed and rerun `sm199_check.py cpu`.
  4. Commit, then resume. Trainings from another commit fail the report's provenance check, so retrain them.

## Read-out steps (fresh agent, Sonnet, medium effort; after `SM199 DONE` or `SM199 STOP`)

1. Run `git -C C:/Users/jonat/workspace/wt/sm199 fetch` and merge `origin/sm199` if it moved. On a STOP, read the `STOP:` line and the tail of the matching `gpu/*.out`. Fix nothing in source; report to the main session.
2. The `report exit` line gives exit 0 (decided) or 2 (pending), plus the verdict line and the seed-spread line. The tables are in `sm199-result.json` and `sm199-result.md`. To run it by hand: `cd C:/Users/jonat/workspace/wt/sm199/artifacts/small-model/sm199 && OMP_NUM_THREADS=2 C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe -X utf8 sm199_report.py report` (a few minutes; `--no-dumps` skips the gap bins and AUC). If the verdict is PENDING: read `comparisons` -> `rule_users` / `nonfinite_users` and `provenance.problems`. For missing users, rerun the launcher once with the resume command, then report.
3. Write `RESULT.md` from `sm199-result.json`:
   - The question (`design.md` sections 1-3) and the cost (section 5, Option B).
   - The rule (section 4) in plain sentences: a free-change bar of at most -0.05% with the CI below 0; SCREEN PASS / PARTIAL / NO GO. Also say how it relates to the Tiny budgets.
   - The verdict.
   - Per seed and per read-out (732 REF, decisive REF, 732 T24): the five-layer + writer vs the six-layer control, with the CI, both LogLosses and the users better.
   - The seed-pair spread: the effect per seed and the difference; also b26 vs b25 and a26 vs a25.
   - Report only: c25 vs b25 (the writer on six layers) and a25 vs c25 (the price of removing deck:1 with the writer in); cards with 128+ answers, gap bins, within-user AUC; the writer gates' mean per stream (`training` -> `writer_gate_means_last_window`).
   - Training reviews/s, minutes and peak memory; GPU minutes per ticket.
   - Logic's own matched numbers next to ours (-0.239% / -0.154% for seeds 2025 / 2026; six-layer + writer -0.283%). Name each model as "plain name (ID)". Write "%", never "points". Use full plain sentences. Credit the work as "suggested by Logic (Anki RWKV Discord)".
   - The C6 caveat: K = 3 vs online.
4. Update the status at the top of this file. Commit with `git add -f` these files: `RESULT.md`, `HANDOFF.md`, `sm199-result.json`, `sm199-result.md`, and from `gpu/`: `check-gpu-sm199.json`, `max-reviews`, `smoke-ok`, `sm199-rows-*.jsonl`, `gpu-minutes.jsonl`, `launch-sm199-gpu.log`, `launch-sm199-gpu.nohup`, `smoke.out`, `train-*.out`, `score.out` (if under 20 MB, else its last 2,000 lines), `report-2025.out` and `report.out`. Also copy each `work/sm199-train/*/result.json` to `gpu/train-<name>-result.json` and commit it.
   - Never commit `work/`, `data/`, `.npz`, `.pth`, `quiet.json`, `.claude/` or `docs/GPU_OPTIMIZATIONS_LOG.md`.
   - Commit as `git -c user.name="Jonathan Schoreels" -c user.email="jonathan.schoreels@gmail.com" commit`, with a message ending with a blank line and `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
   - Run `git fetch` and merge `origin/sm199` right before the push, then push `sm199`. No force-push, no hook bypass.
5. Do NOT edit `pages/` or `docs/decisions/` (the main session does that). Report: the verdict, the five primary read-outs with their CI, the seed spread, c25, training speed, GPU hours and the commit. Option A (the faithful reproduction, `design.md` section 5) is only worth asking the user for after a SCREEN PASS.

## Commits

- `sm199`: the design (`f7b3e434`, `c7a7ea92`); the proofs, smoke, report and launcher (`17b81c94`); this handoff (see `git -C C:/Users/jonat/workspace/wt/sm199 log -1`).
- `sm199-run`: `a45887ad`, fix `bef15a04` (pushed).
