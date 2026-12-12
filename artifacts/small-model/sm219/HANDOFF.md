# Handoff: Tiny recall-weighted export prep (SM219)

**Status Sat 2026-12-12 08:36: SM219 DONE, verdict READY (read-out in RESULT.md). (Earlier: launched 04:12.)** **Export done Sat 12-12 ~09:30:** fork commit `fa5418b45` (branch `sm217-export`, from fork main `602c8d2a1`) pushed to fork `main` and `next-family` (fast-forward); Rust `rwkv::` 489 passed / 0 failed in both feature sets; package parity sm217tth f32 <= 1.3e-6 / int8 <= 1.6e-6, sm217tio f32 <= 3.5e-6 / int8 <= 1.5e-6; both head trunks = fork weights bit for bit; ensemble constant `NEXT_TINY_SM217_INSTANT_ENSEMBLE_WEIGHT` = 0.68; rc-next-family updated (88 SHA256SUMS). Scripts: `export/run_cpu_export.sh`, `export/tools/finish_package.py`, `export/time_heads_package.py` (copy of the one run in `sm219-run` 32dd779e), reports `export-sm217tth.json`, `export-sm217tio.json`. Left: Mac Python suites + `just build`, decision log + factory page (main session), kuma3 port later. GPU smoke R passed 04:13 (SM217's committed REF
rows of thk2b and tk0b reproduced exactly, max |d| 0.0 on 3 users). Weight fit done 04:16 on SM160's 100 training users
(100 of 100 scored): **w_fit 0.68** (probability average 0.69). `sm217tth` head smoke 04:17: grade bitwise True, 0
skipped users, peak 8.0 GiB; head training started 04:17 (5 GPU minutes used so far). Design and the pre-registered criteria:
[design.md](design.md). Procedure: SM214's (`origin/sm214`, D-1208-02 / D-1210-03).

**12-12 07:57 `SM219 STOP`, fixed and resumed (deviation after launch, design.md).** The decisive member re-check
waited for a hard 765 users and got 761 after 3 passes. Checked: the 4 missing users are exactly the 4 SM217 lacks for
all 7 decisive labels; all 12 error rows are CUDA out-of-memory; the 761 others reproduce SM217's rows exactly (max |d|
0.0; 732 sets also 0.0 on 723 users). Launcher fix: the decisive target = every user SM217 scored for the label, on
matched users (`count_sm217`, SM217 `d58f58a0`); the verdict and every other criterion unchanged. 217 GPU minutes used
at the stop (cap 380). **Resumed 08:01 via WMI** (wrapper Windows PID **4272**, launcher bash pid 11759, branch
`b7de3e18`): finished steps skipped, `gpu/m-ok-decisive` written 08:01:34 with no new GPU ticket (761 of 761 SM217
users), ensemble report running 08:01. Left: ensemble report, recalibration report (~30 min), final check, verdict; no
GPU ticket expected. **ETA `SM219 DONE` about 08:40-09:00.**

## What is decided

- **Pair: SM217 seed 2026** (main-session decision 12-12): two-head `sm217tth` = SM217 seed b of arm thk2 (`sm209tth` +
  two-head extra pass, K 0.2, curve weight 2), replaces `sm209tth`; Instant-Only `sm217tio` = SM217 seed b of arm tk0
  (`sm204tio` + Instant-Only extra pass, K 0), replaces `sm204tio`. Masters (git-ignored, read only, do not delete
  `wt/sm217/work/` before the export is done): `wt/sm217/work/sm217-train/sm217-thk2b/master.pth` sha256 `33f946e2...c4d6`,
  `.../sm217-tk0b/master.pth` sha256 `fb453127...8beb`. SM217 numbers: pair vs the shipped ensemble -0.0356% [-0.0424,
  -0.0290] (723 users, w 0.66, T24); Small arm sk0 not included.
- **Both keys get a new answer-time head** (each fork key carries its own head: SM200LO refit `sm204tio`'s), plus
  recalibration, a member re-check of the exported trunks (curve gate C1 for the two-head) and the ensemble weight fit.
- **Trees.** Branch `sm219` (from main `8d5df8ad`, worktree `wt/sm219`): design, launcher, scripts, logs, verdict, this
  handoff. Run tree `sm219-run` (from `origin/sm214-run` `e84daa46`, worktree `wt/sm219-run`, commit `250aadd2`: the two
  model entries only). CPU proofs PASS (head check 18 checks; verdict and ensemble selftests reproduce SM214 / SM217).

## Running (detached)

- Launcher `artifacts/small-model/sm219/launch-sm219-gpu.sh`, started Sat 12-12 04:12 via WMI (ShowWindow=0): wrapper
  Windows PID **28504** (`bash.exe -c ...`), launcher bash pid 9858 (MSYS). Commit at launch `f9e22240`.
- **Log:** `C:/Users/jonat/workspace/wt/sm219/artifacts/small-model/sm219/gpu/launch-sm219-gpu.log` (lines
  `[sm219 ...]`); stdout `gpu/launch-sm219-gpu.nohup`. **Last line `SM219 DONE` or `SM219 STOP`** (cause on an earlier
  `STOP:` line); the verdict line `verdict exit ... [sm219-verdict] READY|NEAR|NOT READY ...` comes just before DONE.
- **GPU-minute cap 380** (hard, checked before every ticket: used + expected). Plan about 245. Queue owner `sm219`,
  claim gpu, cap 0.8 (0.92 only for retry passes). Quiet windows respected (`sm135_block.py`).
- Order: smoke R (done) -> weight-fit data on SM160's 100 training users (GPU) + `ens_report.py fit` -> for `sm217tth`
  then `sm217tio`: head smoke, head training (~38 min), bitwise grade check, time scoring (~15), `decide`, SM120 scoring
  (~15), dump smoke, dump (~12), background CPU recalibration (1 thread, ~1 h) -> member re-check of the head-folder
  trunks (732 T24 + dump both keys ~25; 732 REF and decisive REF two-head ~25) -> `ens_report.py report` -> wait for the
  recalibrations -> reports (the recalibration report takes ~30 min) -> final check -> `sm219_verdict.py` -> `SM219 DONE`.
- **ETA: `SM219 DONE` about Sat 12-12 08:30-09:30.**
- Wait (background; matches only the final line):

```bash
L=C:/Users/jonat/workspace/wt/sm219/artifacts/small-model/sm219/gpu/launch-sm219-gpu.log; until tail -1 $L | grep -qE 'SM219 (DONE|STOP)'; do sleep 300; done; tail -8 $L
```

- Alive (PowerShell): `Get-CimInstance Win32_Process -Filter "Name='bash.exe'" | Where-Object { $_.CommandLine -like '*launch-sm219*' } | Select ProcessId, CommandLine`
- Stop between tickets: `touch C:/Users/jonat/workspace/wt/sm219/artifacts/small-model/sm219/gpu/STOP` (a running
  ticket: `python C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py cancel <ticket>` and kill the launcher; head
  training resumes from `resume.pt`).
- **Relaunch / resume** (remove `gpu/STOP` first; finished steps are skipped: smoke markers, `work/ens/WFIT-DONE`,
  complete head folders, scored users, `gpu/m-ok-*`, `gpu/ens-done`, `gpu/recal-ok-*`). Do not edit `scripts/ expertium/
  rwkv/` of `wt/sm219-run`, nor the launcher, `sm219_gpu_check.py`, `sm219_verdict.py`, `ens/` or `users-decisive.json`
  while it runs (the launcher refuses uncommitted changes there). Never `git checkout` the launcher (it must stay LF in
  the working copy; `core.autocrlf` is true). After any gap (session restart, power event) check the process and the
  queue, then relaunch:

```powershell
$si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0}; Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='"C:\Program Files\Git\usr\bin\bash.exe" -c "export PATH=/usr/bin:/mingw64/bin:$PATH; bash C:/Users/jonat/workspace/wt/sm219/artifacts/small-model/sm219/launch-sm219-gpu.sh >> C:/Users/jonat/workspace/wt/sm219/artifacts/small-model/sm219/gpu/launch-sm219-gpu.nohup 2>&1"'; ProcessStartupInformation=$si}
```

## Read-out after `SM219 DONE` (fresh agent, Sonnet medium effort, CPU only)

1. `git fetch` first. Log summary:
   `grep -E 'smoke|weight fit|head training|bitwise|scored users|decide|report|recalibrated|dumped|member re-check|ensemble|verdict|GPU minutes|DONE|STOP' C:/Users/jonat/workspace/wt/sm219/artifacts/small-model/sm219/gpu/launch-sm219-gpu.log | cut -c1-500`
2. Read `artifacts/small-model/sm219/sm219-verdict.md` / `.json` (READY / NEAR / NOT READY; per key H1 gate, H2 head vs
   the replaced head given the true grade, H3 grade-weighted answer time, R1 recalibration; M1 reproduction, C1 two-head
   curve vs `sm209tth` on 732 REF / 732 T24 / decisive REF, Q1 grade guards; E1 valid, E2 vs `sm217tio` alone, E3 vs
   the shipped ensemble; `fork_ensemble_weight`). If missing: `cd C:/Users/jonat/workspace/wt/sm219/artifacts/small-model/sm219
   && SM179_INPUTS=session OMP_NUM_THREADS=2 C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe -X utf8
   sm219_verdict.py`. Also: run tree `wt/sm219-run/artifacts/small-model/sm219/sm219-result.md` (gate tables),
   `wt/sm219-run/artifacts/small-model/sm219-recal/sm219-recal-result.md` (G1-G4), `gpu/ens-result.json`. Format to copy:
   `origin/sm214:artifacts/small-model/sm214/RESULT.md`.
3. Write `artifacts/small-model/sm219/RESULT.md` on branch `sm219`: the pair and why seed 2026 (design.md); per key the
   head table (time LogLoss head / ablation / card's last / user median, grade unchanged, new vs the replaced head given
   the true grade AND grade-weighted, with paired CI); the recalibration table next to the replaced key's; the member
   re-check (M1, the two-head curve on the three sets vs `sm209tth`, both grade guards); the ensemble (w_fit, oracle,
   D vs `sm217tio` alone, D at 0.66 / 0.70, the new pair vs the shipped ensemble with CI, two-head alone vs `sm209tth`);
   **the answer to "does the Instant-Only at K 0 still give usable grade probabilities"** (Q1 numbers + H3 for
   `sm217tio`); GPU minutes (`gpu/gpu-minutes.jsonl`); verdict. Every model as "plain name (ID)" in every sentence; say
   "%" not "points".
4. Commit (identity Jonathan Schoreels, `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`, never `git add -A`),
   only with `git add -f` of these files:
   - branch `sm219` (`wt/sm219`): `artifacts/small-model/sm219/RESULT.md`, `HANDOFF.md`, `sm219-verdict.{md,json}`,
     `gpu/*.log`, `gpu/*.out`, `gpu/*.json`, `gpu/gpu-minutes.jsonl`, `gpu/sm219-sm217tth-rows.jsonl`,
     `gpu/sm219-sm217tio-rows.jsonl`, `gpu/sm219-rows-732.jsonl`, `gpu/sm219-rows-decisive.jsonl`,
     `gpu/grade-rows-*.jsonl` (no `grade-dump-*`, no `.npz`, nothing under `work/`).
   - branch `sm219-run` (`wt/sm219-run`): `artifacts/small-model/sm219/<key>-gate.json`, `sm219/sm219-result.{md,json}`,
     `sm219-<key>-head/train.json`, `sm219-recal/sm219-recal-result.{md,json}`, `sm219-recal/rows/*.jsonl`,
     `sm120/gpu/sm120-<key>-rows.jsonl` (never `.pth`, `resume.pt`, dumps, `work/`).
   Fetch + merge before each push; push right after committing; no force-push. Do not edit `pages/` or
   `docs/decisions/` (the main session logs the decision and updates the factory page).
5. Report to the main session: verdict, the numbers above, GPU minutes. If NOT READY or NEAR: stop there (the export
   waits for the main session's call). If READY: the export below is the next agent's job (Opus).

## Export (later, a separate agent, only after READY or the main session accepts NEAR) - the D-1208-02 procedure

Precedents (read first): `origin/sm214:artifacts/small-model/sm214/HANDOFF.md` "Export" (the latest run of this
procedure, one key), its `export/run_cpu_export.sh`, `export/tools/finish_package.py`, `export/time_heads_package.py`
(copy of `wt/sm214-run/artifacts/small-model/sm214/time_heads_package.py`); `origin/export-instant-lo:artifacts/small-model/export-instant-lo/HANDOFF.md`
(the two-key Instant-Only run: `sm204tio` + `sm205sio`, steps 2-6, `tools/to_fixture.py`, `make_lowrank_vectors.py`);
`C:/Users/jonat/workspace/rc-next-family/EXPORT.md`. Nothing of this was done by SM219.

1. **Package both models (CPU, `CUDA_VISIBLE_DEVICES=` empty, `SM179_INPUTS=session RWKV_DELETED_CARDS=neighbour
   PYTORCH_JIT=0 RWKV_NO_JIT=1`).** Copy SM214's `run_cpu_export.sh` into `artifacts/small-model/sm219/export/` with keys
   `sm217tth` and `sm217tio`, arch `w64-c1-d2p1u1`, profile `next-w64`, format `t24`, checkpoints + sha256 above, `RC` =
   `C:/Users/jonat/workspace/rc-sm219` (scratch, outside both repos), run from `wt/sm219-run`. Steps: package (export +
   fp32/int8 parity vs PyTorch on 3 held-out users, rule 1e-5), canonical files (`release/package/sources.py` of
   anki-rwkv main, read only; `sources.py check --profile next-w64`), **synthetic test vectors only (users 900001 /
   900002; `to_fixture.py` refuses others; never a dataset row)**, fixtures `<key>-vectors.json.gz` and
   `<key>-lowrank-vectors.json.gz` (t24), `check_testvectors.py`, `finish_package.py` (manifest evaluation from
   `origin/sm217` `sm217-result.json`, seed b members tk0b / thk2b, plus the report-only comparison with the replaced
   key). `WEIGHTS-NOTICE.md` in every package (weights are not MIT).
2. **Package both heads (CPU).** Copy SM214's `time_heads_package.py` with the keys `"sm217tth": ("expertium",
   "w64-c1-d2p1u1", 346)` and `"sm217tio": ("expertium", "w64-c1-d2p1u1", 346)` and the head folders
   `wt/sm219-run/artifacts/small-model/sm219-<key>-head`; run with the synthetic data env (`RWKV_TESTVECTOR_DATA=$RC/work/synth
   SM179_TIME_DATA=$RC/work/synth-time ... --fork <fork worktree>`); then `$RC/models/<key>/testvectors/check_time_vectors.py`.
   It checks the trunk (head folder `master.pth` = pinned master = the package's `weights.f32.bin`, bit for bit) and
   writes `qt/aqt/rwkv_inference/<key>/time_head.{f32,int8}.bin`, `time_head.json` (format 2),
   `rslib/src/rwkv/testdata/<key>-time-vectors.json.gz` into the fork worktree and `artifacts/small-model/sm219/export-<key>.json`.
3. **Fork change set** on a new fork branch (e.g. `next-tiny-sm217`, cut from fork `main` after `git fetch`; use a fork
   worktree no other job uses):
   - the two package folders, the fixtures in `rslib/src/rwkv/testdata/`, `.gitattributes`, `.dprint.json`, the build
     copy lists if fork main still has them;
   - `ModelKind::Sm217Tth` (two-head, session inputs, leak-free, plans as `Sm209Tth`) and `ModelKind::Sm217Tio`
     (Instant-Only, as `Sm204Tio`) in `rslib/src/rwkv/runtime.rs`; the next-family Tiny mapping points to `sm217tth` +
     `sm217tio` (`sm209tth` / `sm204tio` stay bundled); the ensemble weight: if E2 go, a constant for
     `(ModelKind::Sm217Tth, ModelKind::Sm217Tio)` = `fork_ensemble_weight` from `sm219-verdict.json` (doc comment: the
     100-user fit and the 732 numbers incl. E3), keep 0.66 for (`Sm209Tth`, `Sm204Tio`), 0.70 for (`Sm197Tth`,
     `Sm204Tio`), 0.72 for (`Sm197Tth`, `Sm189Tio`); update `rwkv_next_tiny_instant_ensemble_weight` and
     `rwkv_tiny_instant_ensemble_runs_only_in_tiny_default_mode`; if no go, None for the new pair and say so;
   - `rslib/src/rwkv/next_family_tests.rs` (both models + their `answer_time_fixture` arms), `model_size_bench.rs`,
     `rwkv_runtime_answer_time_head_is_optional_and_leaves_grades_unchanged` (add both), `qt/aqt/rwkv_model.py`,
     `qt/tests/test_rwkv_model.py`, `qt/tests/test_rwkv_inference_process.py`;
   - `HANDOFF-next-family.md` and `docs/rwkv-next-family-2026-12-03.MD`: a short section (keys, why, numbers from
     SM217 and SM219, the accepted grade-split cost of K 0).
   - Tests: `export PATH="$HOME/.cargo/bin:$PATH"; cargo test -p anki --lib rwkv::` with default features and with
     `--no-default-features`; `rustfmt +nightly-2025-03-20 --edition 2021 --check <changed .rs>`; `git grep -n
     "INTERIM\|HEADS_PENDING"` empty for the new keys. Python suites run on the Mac.
4. **Push (fork, D-1208-02 / user 11-24: finished fork work goes to fork main)** only when all hold: both models + heads
   + time fixtures + fixtures + ensemble decision in code, Rust tests pass in both feature sets. Commit (Jonathan
   Schoreels identity, Co-Authored-By line), `git fetch origin && git merge origin/main` (rerun the Rust tests if main
   moved), push the branch, then `git push origin <branch>:main` and `<branch>:next-family` (fast-forward only, no
   force). **No release build, tag, GitHub release, Hugging Face upload or install** (the user's OK is needed).
5. **rc-next-family** (`C:/Users/jonat/workspace/rc-next-family`, local): copy `rc-sm219/models/<key>` (whole folders,
   heads and `time_user_*.npz` included) and the fixtures; `sources.py check --profile next-w64`; update `SHA256SUMS`,
   `EXPORT.md`, `COMPARISON.md`, `RELEASE-NOTES-draft.md` (Tiny rows: SM217 pair vs the shipped ensemble; the new
   weight), `HANDOFF-next-family.md`. Keep the old packages.
6. **Commit and push `sm219`** (`export-<key>.json`, the export scripts, this HANDOFF's status line). The decision log
   entry and the factory page are the main session's. The kuma3 port comes later with the rest.
