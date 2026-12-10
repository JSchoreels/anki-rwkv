# Handoff: Tiny export prep (SM214)

**Status Thu 2026-12-10 09:24: `SM214 DONE`, verdict READY (read-out in `RESULT.md`): H1 pass, H2 -0.142% [-0.224, -0.073] vs the
`sm197tth` head, R1 go, E1 valid, E2 go, fork ensemble weight 0.66 (-0.0909% [-0.1004, -0.0813] vs `sm204tio` alone).
106 GPU minutes.** **Export done Thu 12-10 ~10:20:** fork commit `aa68c49c6` (branch `sm209tth-export`, from fork
main `d65682a00`) pushed to fork `main` and `next-family` (fast-forward); Rust `rwkv::` 489 passed / 0 failed in both
feature sets; package parity f32 <= 1.4e-6, int8 <= 1.6e-6; head trunk = fork weights bit for bit; ensemble constant
`NEXT_TINY_SM209_INSTANT_ENSEMBLE_WEIGHT` = 0.66; rc-next-family updated (72 SHA256SUMS). Scripts:
`export/run_cpu_export.sh`, `export/tools/finish_package.py`, `export/time_heads_package.py` (copy of the one run in
`sm214-run`), report `export-sm209tth.json`. Left: Mac Python suites, decision log + factory page (main session),
kuma3 port later. Launch status (06:04): launched, waiting for SM213.
ticket). Decisions D-1209-03 / D-1210-01: SM209 arm X2 replaces `sm197tth` as the next-family Tiny two-head; Small keeps
`sth` (SM210 no go). This job prepares the Tiny export exactly as D-1208-02 / SM200LO did for the Instant-Only models.

## What is decided

- **Seed: `x2` (seed a, base SM207 arm T seed 2025).** Instant + curve on the 732 set at REF vs the control `c1`:
  -0.0937% + -0.0083% = **-0.1020%**, vs `x2-s2` -0.0856% + +0.0026% = -0.0830% (`origin/sm209`
  `sm209-result.json` `rule.x2.seed_alone`). Both passed alone. Master
  `C:/Users/jonat/workspace/wt/sm209/work/sm209-train/sm209-x2/master.pth`, sha256 `ec767ed6...2bc33` (git-ignored work
  folder: do not delete `wt/sm209/work/` before the export is done).
- **Fork key `sm209tth`** (pattern `sm<experiment><size><role>`; `sm197tth` stays bundled, as every replaced key).
- **Trees.** Branch `sm214` (from main `7cef3024`, worktree `wt/sm214`): design, launcher, scripts, logs, verdict,
  handoff. Run tree `sm214-run` (from `origin/export-instant-lo` `26f9ab7c`, worktree `wt/sm214-run`, commit `92cb9586`):
  the head scripts live only on that lineage; one commit adds the `sm209tth` entry. CPU proof PASS (12 checks).

## Running (detached)

- Launcher `artifacts/small-model/sm214/launch-sm214-gpu.sh`, started Thu 12-10 06:04 via WMI (ShowWindow=0, wrapper
  Windows PID 16128, launcher bash pid 15141). Log `artifacts/small-model/sm214/gpu/launch-sm214-gpu.log` (lines
  `[sm214 ...]`), stdout `gpu/launch-sm214-gpu.nohup`; last line `SM214 DONE` or `SM214 STOP` (cause on an earlier
  `STOP:` line). Queue owner `sm214`. Budget 160 GPU min (plan ~105).
- At launch it started the CPU weight fit (`ens/run_wfit_cpu.sh`: 100 training users, `sm209tth` + `sm204tio`, T24,
  3 processes x 3 threads, ~0.9-1.2 GB each, about 40 min; data `wt/sm214/work/ens/`, never committed). Then it waits for
  the last line of `wt/big-app-curve/artifacts/small-model/sm213/gpu/launch-sm213-gpu.log` to be `SM213 DONE` / `SM213
  STOP` (poll 5 min; SM213 expected about 07:00-08:00).
- Then: GPU smoke R (SM209's `x2` REF rows reproduced on 3 users within 1.5e-6) -> head smoke -> head training (~38 min)
  -> bitwise grade check -> time scoring (~13) -> `decide` -> SM120 scoring (~14) -> dump smoke -> dump (~12) ->
  background CPU recalibration (~1 h, 1 thread) -> ensemble 732 ticket (~25) + `ens_report.py report` -> reports (the
  recalibration report takes ~30 min) -> final check -> `sm214_verdict.py` -> `SM214 DONE`.
- **ETA: `SM214 DONE` about Thu 12-10 10:00-11:30** (SM213 end + ~3 h).
- Wait (background; matches only the final line):

```bash
L=C:/Users/jonat/workspace/wt/sm214/artifacts/small-model/sm214/gpu/launch-sm214-gpu.log; until tail -1 $L | grep -qE 'SM214 (DONE|STOP)'; do sleep 300; done; tail -8 $L
```

- Alive (PowerShell): `Get-CimInstance Win32_Process -Filter "Name='bash.exe'" | Where-Object { $_.CommandLine -like '*launch-sm214*' } | Select ProcessId, CommandLine`
- Stop between tickets: `touch C:/Users/jonat/workspace/wt/sm214/artifacts/small-model/sm214/gpu/STOP` (a running
  ticket: `r01_queue.py cancel <ticket>` and kill the launcher; head training resumes from `resume.pt`).
- Relaunch / resume (remove `gpu/STOP` first; finished steps are skipped; `gpu/sm213-ended` skips the wait; a finished
  weight fit (`work/ens/WFIT-DONE` + `wfit-T24.json`) is not rerun). Do not edit `scripts/ expertium/ rwkv/` of
  `wt/sm214-run`, nor the launcher, `sm214_gpu_check.py`, `sm214_verdict.py` or `ens/` while it runs (the launcher
  refuses uncommitted changes there). Never `git checkout` the launcher (it must stay LF in the working copy;
  `core.autocrlf` is true). After any gap (session restart, power event) check the process and relaunch:

```powershell
$si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0}; Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='"C:\Program Files\Git\usr\bin\bash.exe" -c "export PATH=/usr/bin:/mingw64/bin:$PATH; bash C:/Users/jonat/workspace/wt/sm214/artifacts/small-model/sm214/launch-sm214-gpu.sh >> C:/Users/jonat/workspace/wt/sm214/artifacts/small-model/sm214/gpu/launch-sm214-gpu.nohup 2>&1"'; ProcessStartupInformation=$si}
```

## Read-out after `SM214 DONE` (fresh agent, Sonnet medium effort, CPU only)

1. `git fetch` both branches first. Log summary:
   `grep -E 'smoke|head training|bitwise|scored users|decide|report|recalibrated|dumped|ensemble|verdict|GPU minutes|DONE|STOP' C:/Users/jonat/workspace/wt/sm214/artifacts/small-model/sm214/gpu/launch-sm214-gpu.log | cut -c1-500`
2. Read `artifacts/small-model/sm214/sm214-verdict.md` / `.json` (the pre-registered verdict: READY / NEAR / NOT READY;
   H1 gate, H2 vs the replaced `sm197tth` head, R1 recalibration, E1 ensemble valid, E2 ensemble go; the fork weight
   `fork_ensemble_weight`). If the verdict is missing, rerun `python -X utf8 artifacts/small-model/sm214/sm214_verdict.py`
   (from `wt/sm214`, the repo venv). Also: run tree `wt/sm214-run/artifacts/small-model/sm214/sm214-result.md` (gate
   table), `wt/sm214-run/artifacts/small-model/sm214-recal/sm214-recal-result.md` (G1-G4), `gpu/ens-result.json`
   (`valid`, `e732.go`, `w_fit`, `w_oracle`, `D_fit`, `D_old_w_070`, `report_only_vs_current`). Compare with
   `origin/sm200:artifacts/small-model/sm200/sm200-result.md` (the `sm197tth` head) and
   `origin/export-instant-lo:artifacts/small-model/sm200lo/RESULT.md` (format to copy).
3. Write `artifacts/small-model/sm214/RESULT.md` on branch `sm214`: chosen seed and why; the head table (time LogLoss
   head / ablation / card's last / user median, head vs user median with CI, grade unchanged, new vs `sm197tth` head with
   paired CI); the recalibration table (go, cells reliable raw / recalibrated, Good or Easy within 4 s, ECE 4 s, next to
   `sm197tth`'s); the ensemble (w_fit, oracle, D vs `sm204tio` alone with CI on 723 users, D at 0.70, new ensemble vs
   the current next-family Tiny ensemble `sm197tth` + `sm204tio` at 0.70 with CI); GPU minutes; verdict. Every model as
   "plain name (ID)"; say "%" not "points".
4. Commit (identity Jonathan Schoreels, `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`, never `git add -A`),
   only with `git add -f` of these files:
   - branch `sm214` (`wt/sm214`): `artifacts/small-model/sm214/RESULT.md`, `HANDOFF.md`, `sm214-verdict.{md,json}`,
     `gpu/*.log`, `gpu/*.out`, `gpu/*.json`, `gpu/gpu-minutes.jsonl`, `gpu/sm214-sm209tth-rows.jsonl`,
     `gpu/grade-rows-sm209tth.jsonl` (no `grade-dump-*`, no `.npz`, nothing under `work/`).
   - branch `sm214-run` (`wt/sm214-run`): `artifacts/small-model/sm214/sm209tth-gate.json`,
     `sm214/sm214-result.{md,json}`, `sm214-sm209tth-head/train.json`, `sm214-recal/sm214-recal-result.{md,json}`,
     `sm214-recal/rows/*.jsonl`, `sm120/gpu/sm120-sm209tth-rows.jsonl` (never `.pth`, `resume.pt`, dumps, `work/`).
   Fetch + merge before each push; push right after committing; no force-push. Do not edit `pages/` or
   `docs/decisions/` (the main session logs the decision and updates the factory page).
5. Report to the main session: verdict, the numbers above, GPU minutes. If NOT READY or NEAR: stop there (the export
   waits for the main session's call). If READY: the export below is the next agent's job (Opus).

## Export (later, a separate agent, only after the read-out says READY) - the D-1208-02 procedure

Precedent files to copy (read them first): `origin/export-instant-lo:artifacts/small-model/export-instant-lo/HANDOFF.md`
(steps 2-6), `.../export-instant-lo/run_cpu_export.sh` and `tools/` (`finish_package.py`, `make_lowrank_vectors.py`,
`to_fixture.py`), `.../sm200lo/time_heads_package.py`, `C:/Users/jonat/workspace/rc-next-family/EXPORT.md` (how the
12-03 family packaged the two-head `sm197tth`, Tiny format `t24`). Nothing of this was done by SM214.

1. **Package the model (CPU, `CUDA_VISIBLE_DEVICES=` empty, `SM179_INPUTS=session RWKV_DELETED_CARDS=neighbour
   PYTORCH_JIT=0 RWKV_NO_JIT=1`).** Copy `run_cpu_export.sh` into `artifacts/small-model/sm214/export/` with key
   `sm209tth`, arch `w64-c1-d2p1u1`, profile `next-w64`, format `t24`, checkpoint + sha256 above, `RC` =
   `C:/Users/jonat/workspace/rc-sm214` (scratch, outside both repos), run from `wt/sm214-run`. Steps: package (export +
   fp32/int8 parity vs PyTorch on 3 held-out users, rule 1e-5), canonical files (`release/package/sources.py` of anki-rwkv
   main, read only; `sources.py check --profile next-w64`), **synthetic test vectors only (users 900001 / 900002;
   `to_fixture.py` refuses others; never a dataset row)**, fixtures `sm209tth-vectors.json.gz` and
   `sm209tth-lowrank-vectors.json.gz` (t24), `check_testvectors.py`, `finish_package.py` (manifest evaluation from
   `origin/sm209` `sm209-result.json` rule X2 seed a, plus the report-only comparison with `sm197tth`).
   `WEIGHTS-NOTICE.md` in the package (weights are not MIT).
2. **Package the head (CPU).** Copy `sm200lo/time_heads_package.py` with the key `"sm209tth": ("expertium",
   "w64-c1-d2p1u1", 346)` and the head folder `wt/sm214-run/artifacts/small-model/sm214-sm209tth-head`; run with
   `RWKV_TESTVECTOR_DATA=$RC/work/synth SM179_TIME_DATA=$RC/work/synth-time ... --fork <fork worktree>`; then
   `$RC/models/sm209tth/testvectors/check_time_vectors.py`. It checks the trunk (head folder `master.pth` = pinned master =
   the package's `weights.f32.bin`, bit for bit) and writes `qt/aqt/rwkv_inference/sm209tth/time_head.{f32,int8}.bin`,
   `time_head.json` (format 2), `rslib/src/rwkv/testdata/sm209tth-time-vectors.json.gz` (synthetic users) into the fork
   worktree and `artifacts/small-model/sm214/export-sm209tth.json` (commit it on `sm214`).
3. **Fork change set** on a new fork branch (for example `next-tiny-sm209`, cut from fork `main` after `git fetch`; use a
   fork worktree that no other job uses; `wt/fork-next-family` was last on `instant-labels-only`):
   - the package folder `qt/aqt/rwkv_inference/sm209tth/`, the fixtures in `rslib/src/rwkv/testdata/`, `.gitattributes`,
     `.dprint.json`, the build copy lists (weights and time heads, `build/configure/src/aqt.rs`);
   - `ModelKind::Sm209Tth` (two-head, session inputs, leak-free, plans as `Sm197Tth`) in `rslib/src/rwkv/runtime.rs`; the
     next-family Tiny two-head mapping points to `sm209tth` (`sm197tth` stays bundled); the ensemble weight: if E2 go,
     a constant for the pair `(ModelKind::Sm209Tth, ModelKind::Sm204Tio)` = `fork_ensemble_weight` from
     `sm214-verdict.json` (doc comment: the 100-user fit and the 732 numbers), keep 0.70 for (`Sm197Tth`, `Sm204Tio`) and
     0.72 for (`Sm197Tth`, `Sm189Tio`), update `rwkv_next_tiny_instant_ensemble_weight` and
     `rwkv_tiny_instant_ensemble_runs_only_in_tiny_default_mode` (next_tiny = `sm209tth`); if no go, None for the new pair
     and say so in the commit;
   - `rslib/src/rwkv/next_family_tests.rs` (the new model + its `answer_time_fixture` arm), `model_size_bench.rs`,
     `rwkv_runtime_answer_time_head_is_optional_and_leaves_grades_unchanged` (add `Sm209Tth`), `qt/aqt/rwkv_model.py`
     (constants / comments), `qt/tests/test_rwkv_model.py`, `qt/tests/test_rwkv_inference_process.py`;
   - `HANDOFF-next-family.md` and `docs/rwkv-next-family-2026-12-03.MD`: a short section (key, why, numbers from
     SM209 and SM214).
   - Tests: `export PATH="$HOME/.cargo/bin:$PATH"; cargo test -p anki --lib rwkv::` with default features and with
     `--no-default-features`; `rustfmt +nightly-2025-03-20 --edition 2021 --check <changed .rs>`; `git grep -n "INTERIM\|HEADS_PENDING"`
     empty for the new key. Python suites run on the Mac (`just test-py-target qt/tests/test_rwkv_model.py
     qt/tests/test_rwkv_inference_process.py`).
4. **Push (fork, D-1208-02 / user 11-24: finished fork work goes to fork main)** only when all hold: model + head + time
   fixture + fixtures + build lists + ensemble decision in code, Rust tests pass in both feature sets. Commit (Jonathan
   Schoreels identity, Co-Authored-By line), `git fetch origin && git merge origin/main` (rerun the Rust tests if main
   moved), push the branch, then `git push origin <branch>:main` and `<branch>:next-family` (fast-forward only, no force).
   **No release build, tag, GitHub release, Hugging Face upload or install** (the user's OK is needed).
5. **rc-next-family** (`C:/Users/jonat/workspace/rc-next-family`, local): copy `rc-sm214/models/sm209tth` (whole folder,
   head and `time_user_*.npz` included) and the fixtures; `sources.py check --profile next-w64`; update `SHA256SUMS`,
   `EXPORT.md` (keys, checkpoint, sha256, parity, commands), `COMPARISON.md` and `RELEASE-NOTES-draft.md` (Tiny two-head
   row: SM209 arm X2 vs `sm197tth`, instant -0.09% / curve -0.003% on the 732 set; the new ensemble weight),
   `HANDOFF-next-family.md`. Keep the old packages.
6. **Commit and push `sm214`** (`export-sm209tth.json`, the export script, this HANDOFF's status line). The decision log
   entry and the factory page are the main session's. The kuma3 port comes later with the rest (one PR after tests; no
   push there without the user).
