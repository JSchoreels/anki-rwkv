# Handoff: export of the labels-only Instant-Only models (branch `export-instant-lo`)

**Status Tue 2026-12-08 ~16:30: steps 1-6 of "After `SM200LO DONE`" done.** Read-out `sm200lo/RESULT.md` (both heads
pass, both recalibrations go, Tiny ensemble w 0.70 go); heads packaged (`sm200lo/export-<key>.json`); fork change set
merged with fork main `eeb33543b` and pushed as `4a7997c87` to `instant-labels-only`, `main` and `next-family` (Rust
`rwkv::` 481 passed in both feature sets); `rc-next-family` holds the two new packages. Left: the kuma3 port (below)
and the Mac Python suites. Earlier status (Sun 2026-12-06 ~21:00) follows.

Status Sun 2026-12-06 ~21:00. Decisions D-1206-01 / D-1206-02: the six-layer Tiny Instant-Only model with session
inputs cooled down without the teacher (SM204 arm I) replaces `sm189tio`, the Small Instant-Only model with session
inputs cooled down without the teacher (SM205) replaces `sm197sio`, in the fork in ONE change set, then rc-next-family,
then the kuma3 port.

**Where it stands:** every CPU step is done and tested; the fork change set sits on fork branch `instant-labels-only`
(pushed as a branch, NOT on main / next-family). What is missing before the fork push: the two answer-time heads (SM200
recipe, GPU) and the Tiny instant-ensemble weight of the new Tiny pair (fit on CPU, 732-set check on GPU). A detached
launcher waits for the GPU and runs all of it.

## Decisions taken here

- **Keys `sm204tio` and `sm205sio`.** Pattern of the next family: `sm<ID of the experiment that produced the
  checkpoint><size: t / s><role: tio, sio, tth, th>` (`sm189tio` = SM189's Tiny Instant-Only, `sm197sio` = SM197's
  Small Instant-Only). New keys, not the old keys in place: a key names one checkpoint (model id = weights sha256, the
  replay key of saved state, the build lists, the fixtures), and in the fork's history no model folder was ever
  replaced or removed. `sm189tio` / `sm197sio` stay bundled (as `sm98`, `sm101`, `sm115` did); the next-family
  mapping (`RWKV_NEXT_SMALL_INSTANT_MODEL`, `RWKV_NEXT_TINY_INSTANT_MODEL`, model size benchmark runtimes) points to the
  new keys. Dropping the two old folders (~2 MB) later is possible, they were never released.
- **Run tag `sm200lo`** for the head re-fit (SM200 recipe on the labels-only models): heads
  `artifacts/small-model/sm200lo-<key>-head`, gates / result `artifacts/small-model/sm200lo/`, recalibration
  `artifacts/small-model/sm200lo-recal/`, SM120 rows `artifacts/small-model/sm120/gpu/sm120-<key>-rows.jsonl`.
- **The Tiny instant ensemble needs a refit.** The fork's `NEXT_TINY_INSTANT_ENSEMBLE_WEIGHT` (0.72) was fitted for
  (`sm197tth`, `sm189tio`). The new pair (`sm197tth`, `sm204tio`) gets its own fit with the same protocol (SM160: grid
  0.00..1.00 on the 100 training users at T24, CPU; then the 732-set go check on the GPU, D <= -0.05% and CI upper < 0).
  Interim fork state: no weight for the new pair (None).
- **The head re-fit needs the GPU.** SM200's head training ran 38-55 GPU minutes per model (Tiny 86, Small 97 GPU
  minutes all steps, peak 8.0 / 8.4 GiB); on the CPU it would take days. The SM200 CPU proof runs on the CPU and passed.

## Done (CPU only, no GPU, no run tree edited)

1. **Packages** in `C:/Users/jonat/workspace/rc-instant-lo/models/<key>/` (scratch, outside both repos; same layout as
   rc-next-family): `run_cpu_export.sh` = the steps of `rc-next-family/EXPORT.md`. Checkpoints (read only):
   - `sm204tio`: `wt/sm179-run/artifacts/small-model/sm204-io-lo-p2/expertium/E89-F65e-F77a/master.pth`, sha256
     `2e2d8b16d2c2b60b478714d0bbeb78dca5556c916bec90adb8a4d7da6b8ce080`, 185,825 parameters, `w64-c1-d2p1u1`.
   - `sm205sio`: `wt/sm179-run/artifacts/small-model/sm205-io-lo-p2/expertium/E89-F65e-F77a/master.pth`, sha256
     `27311904cfaf1418a7d024848c8ae6c51036b72ead9544661691f0e0d9b19487`, 332,279 parameters, `w64`.
   - Parity PyTorch vs NumPy reference (3 held-out users, labelled rows): `sm204tio` fp32 <= 1.25e-6, int8 <= 1.97e-6;
     `sm205sio` fp32 <= 1.67e-6, int8 <= 2.06e-6 (rule 1e-5): PASS. Synthetic test vectors (users 900001 / 900002)
     `check_testvectors.py` PASS; `release/package/sources.py check --profile next-w64` PASS (9 identical).
   - Manifests finished like the 12-03 family (`tools/finish_package.py`, evaluation from `sm204-result.json` rule I /
     `sm205-result.json` rule S plus the report-only comparison with the replaced key).
   - Fixtures `rc-instant-lo/fixtures/<key>-vectors.json.gz` and `<key>-lowrank-vectors.json.gz` (Tiny `t24`, Small
     `t24_q6`), synthetic users only (to_fixture.py refuses others). Logs `rc-instant-lo/logs/`.
2. **Fork branch `instant-labels-only`** (worktree `C:/Users/jonat/workspace/wt/fork-next-family`, now checked out on
   this branch; cut from fork main `0afd90e6d`): commit `2990c53b4`, pushed as a branch. Contents: the two package
   folders, the four fixtures, `ModelKind::Sm204Tio` / `Sm205Sio` (session inputs, leak-free, instant-only, plans),
   build copy list, `.gitattributes`, `.dprint.json`, next_family_tests (8 models), model size benchmark, Python
   constants and tests. INTERIM markers: `HEADS_PENDING` in `rslib/src/rwkv/next_family_tests.rs` and the
   `// INTERIM (instant-labels-only)` lines in `rslib/src/rwkv/runtime.rs` (`rwkv_next_tiny_instant_ensemble_weight`).
   `cargo test -p anki --lib rwkv::`: **481 passed, 0 failed** with default features (52 ignored) and with
   `--no-default-features` (51 ignored). New keys: published vectors within 1.6e-6, feature builder exact (session
   inputs bit for bit), scorer rule t24 / t24_q6 instant LogLoss within 4.0e-5 (rule 3e-4). rustfmt clean. Python
   edits compile (Python suites: Mac only).
3. **SM200 CPU proof** on both models: `artifacts/small-model/sm200lo/check-cpu-sm200lo.json`, 18 checks PASS
   (C0-C10, 111 s).
4. **Tiny ensemble weight fit** (CPU): `artifacts/small-model/export-instant-lo/ens/run_wfit_cpu.sh` (data in
   `rc-instant-lo/work/ens/`, done 21:2x Sun): **w = 0.70** (probability average 0.70) for (`sm197tth`,
   `sm204tio`) on the 100 training users (4,050,530 reviews), -0.091% instant LogLoss vs the Instant-Only model alone
   on those users (the sm189tio pair: 0.72, -0.066%); dumps match rows within 4.9e-7. `ens/wfit-T24.json`,
   `ens/fit.out`. The 732-set go check (SM160 rule) is the launcher's GPU ticket; the fork gets the weight only if it
   is valid and go.

## Waiting for the GPU (running, detached)

- Launcher `artifacts/small-model/sm200lo/heads-sm200lo-gpu.sh`, started 20:46 Sun 12-06 via WMI (ShowWindow=0,
  wrapper Windows PID 44656). Log `artifacts/small-model/sm200lo/gpu/heads-sm200lo-gpu.log` (lines `[sm200lo ...]`),
  stdout `gpu/heads-sm200lo-gpu.nohup`; last line `SM200LO DONE` or `SM200LO STOP`. Queue owner `export-instant-lo`.
- Order: waits until the LAST line of `wt/sm207/artifacts/small-model/sm207/gpu/launch-sm207-gpu.log` is `SM207 DONE`
  or `SM207 STOP` (poll 5 min), then until `scripts/factory_idle_check.py` prints IDLE (poll 2 min); GPU smoke R (SM204 /
  SM205 committed REF rows reproduced within 1.5e-6 on 3 users); per model (Tiny then Small) smoke, head training,
  bitwise grade check, scoring, decide (gate), report, SM120 scoring, dump, background CPU recalibration; then the
  ensemble 732 ticket (2 Tiny models x 723 users, T24, dump) and `ens_report.py report`; recalibrations; reports;
  final check. Budget 360 GPU min (plan ~230).
- The launcher's name avoids `launch-sm*` on purpose: `factory_idle_check.py` counts such processes as BUSY.
- **ETA:** SM207 ends about Mon 12-07 18:00 (maybe Tue 07:00). GPU part about 4 h, last recalibration about 2 h after
  the last dump: **`SM200LO DONE` about Tue 12-08 00:00-02:00** (about Tue 13:00-15:00 if SM207 runs to Tue 07:00).
- Wait (background; matches only the final line):

```bash
L=C:/Users/jonat/workspace/wt/export-instant-lo/artifacts/small-model/sm200lo/gpu/heads-sm200lo-gpu.log; until tail -1 $L | grep -qE 'SM200LO (DONE|STOP)'; do sleep 300; done; tail -8 $L
```

- Alive (PowerShell): `Get-CimInstance Win32_Process -Filter "Name='bash.exe'" | Where-Object { $_.CommandLine -like '*heads-sm200lo*' } | Select ProcessId, CommandLine`
- Stop between tickets: `touch C:/Users/jonat/workspace/wt/export-instant-lo/artifacts/small-model/sm200lo/gpu/STOP`
  (a running ticket: `r01_queue.py cancel <ticket>` and kill the launcher; head training resumes from `resume.pt`).
- Relaunch / resume (remove `gpu/STOP` first; finished steps are skipped; `gpu/sm207-ended` and `gpu/idle-seen` skip
  the waits). Do not edit `scripts/`, `expertium/`, `rwkv/`, the launcher, `sm200lo_gpu_check.py` or
  `export-instant-lo/ens/` while it runs (the launcher refuses uncommitted changes there). Never `git checkout` the
  launcher (it must stay LF in the working copy; `core.autocrlf` is true here). After any gap (session restart, power
  event) check the process and relaunch:

```powershell
$si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0}; Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='"C:\Program Files\Git\usr\bin\bash.exe" -c "export PATH=/usr/bin:/mingw64/bin:$PATH; bash C:/Users/jonat/workspace/wt/export-instant-lo/artifacts/small-model/sm200lo/heads-sm200lo-gpu.sh >> C:/Users/jonat/workspace/wt/export-instant-lo/artifacts/small-model/sm200lo/gpu/heads-sm200lo-gpu.nohup 2>&1"'; ProcessStartupInformation=$si}
```

## After `SM200LO DONE` (fresh agents; Sonnet medium for 1 and 4, Opus for 2-3)

1. **Read-out** (CPU): `grep -E 'smoke|head training|bitwise|scored users|decide|report|recalibrated|dumped|ensemble|GPU minutes|DONE|STOP' artifacts/small-model/sm200lo/gpu/heads-sm200lo-gpu.log | cut -c1-400`;
   `artifacts/small-model/sm200lo/sm200lo-result.md` (gate per head: grade unchanged bitwise + head beats the card's
   last time and the user median, CI clear of zero), `artifacts/small-model/sm200lo-recal/sm200lo-recal-result.md`
   (G1-G4), `sm200lo/gpu/ens-result.json` (`valid`, `e732.go`, `w_fit`, `D_fit`, `D_old_w_072`). Compare each head
   with the SM200 head of the key it replaces (`origin/sm200:artifacts/small-model/sm200/sm200-result.md`).
   Write `artifacts/small-model/sm200lo/RESULT.md`; commit with `git add -f` only: RESULT.md, HANDOFF.md,
   `sm200lo/sm200lo-result.{md,json}`, `sm200lo/*-gate.json`, `sm200lo/gpu/*.log`, `*.out`, `*.json`,
   `gpu-minutes.jsonl`, `sm200lo-*-rows.jsonl`, `grade-rows-*.jsonl`, `../sm200lo-*-head/train.json`,
   `../sm200lo-recal/sm200lo-recal-result.{md,json}`, `../sm200lo-recal/rows/*.jsonl`, `../sm120/gpu/sm120-sm204tio-rows.jsonl`,
   `../sm120/gpu/sm120-sm205sio-rows.jsonl`; never `.pth`, `resume.pt`, `.npz`, dumps, `work/`, `data/`.
   If a gate fails or recalibration is no go: stop and ask the main session (the export then waits).
2. **Package the heads** (CPU):

```bash
cd C:/Users/jonat/workspace/wt/export-instant-lo
PY=C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe; RC=C:/Users/jonat/workspace/rc-instant-lo
for key in sm204tio sm205sio; do
  CUDA_VISIBLE_DEVICES= SM179_INPUTS=session RWKV_DELETED_CARDS=neighbour PYTORCH_JIT=0 RWKV_NO_JIT=1 \
  RWKV_TESTVECTOR_DATA=$RC/work/synth SM179_TIME_DATA=$RC/work/synth-time \
    $PY -X utf8 artifacts/small-model/sm200lo/time_heads_package.py $key --fork C:/Users/jonat/workspace/wt/fork-next-family
  $PY -X utf8 $RC/models/$key/testvectors/check_time_vectors.py
done
```

   It checks the trunk (head folder's master.pth = pinned master = the fork's weights.f32.bin, bit for bit), writes
   `qt/aqt/rwkv_inference/<key>/time_head.{f32,int8}.bin` + `time_head.json` (format 2) and
   `rslib/src/rwkv/testdata/<key>-time-vectors.json.gz` into the fork worktree, the head files + `time_user_*.npz`
   into the rc package, and `artifacts/small-model/sm200lo/export-<key>.json` (commit it).
3. **Fork final change set** (on `instant-labels-only`, worktree `wt/fork-next-family`):
   - `rslib/src/rwkv/next_family_tests.rs`: remove `HEADS_PENDING` / `with_head()` (back to `this_engine()`), add the
     `answer_time_fixture` arms for `sm204tio` / `sm205sio`.
   - `rslib/src/rwkv/runtime.rs`: `rwkv_runtime_answer_time_head_is_optional_and_leaves_grades_unchanged` adds
     `ModelKind::Sm205Sio, ModelKind::Sm204Tio` to the `SMALL_MODEL` list; if the ensemble is valid and go, add
     `NEXT_TINY_LO_INSTANT_ENSEMBLE_WEIGHT = <w_fit>` (doc: fit and 732 numbers) with the match arm
     `(ModelKind::Sm197Tth, ModelKind::Sm204Tio)`, replace the INTERIM lines of `rwkv_next_tiny_instant_ensemble_weight`
     (assert the new weight, keep 0.72 for the old pair), and point `next_tiny` in
     `rwkv_tiny_instant_ensemble_runs_only_in_tiny_default_mode` to `sm204tio` (and `next_small` to `sm205sio`); if no
     go, keep None and say so in the commit. `qt/aqt/rwkv_model.py`: the "0.72" comment.
   - `build/configure/src/aqt.rs`: add `"sm204tio", "sm205sio"` to the time-head copy list.
   - `HANDOFF-next-family.md` and `docs/rwkv-next-family-2026-12-03.MD`: a short section (keys, why, numbers).
   - Tests: `export PATH="$HOME/.cargo/bin:$PATH"; cargo test -p anki --lib rwkv::` and `--no-default-features`;
     `rustfmt +nightly-2025-03-20 --edition 2021 --check <changed .rs>`.
4. **Push checklist (fork)**, only when ALL hold: both models + both heads + both time fixtures + build lists (weights
   and heads) + ensemble decision in code, no `INTERIM` / `HEADS_PENDING` left (`git grep -n "INTERIM (instant-labels-only)\|HEADS_PENDING"` empty),
   Rust tests pass in both feature sets. Then: commit (Jonathan Schoreels identity, Co-Authored-By line),
   `git fetch origin && git merge origin/main` (re-run the Rust tests if main moved), `git push origin
   instant-labels-only`, `git push origin instant-labels-only:main`, `git push origin instant-labels-only:next-family`
   (both fast-forward; no force), `git branch -f next-family instant-labels-only`. No release build, tag, GitHub
   release or HF upload (user's OK needed). The Python suites run on the Mac (`just test-py-target
   qt/tests/test_rwkv_model.py qt/tests/test_rwkv_inference_process.py`).
5. **rc-next-family** (`C:/Users/jonat/workspace/rc-next-family`, local): copy `rc-instant-lo/models/sm204tio`,
   `sm205sio` (whole folders, incl. heads and `time_user_*.npz`) into `models/`, the four fixtures + two time fixtures
   into `fixtures/`; `python release/package/sources.py check --profile next-w64 <pkg>` (anki-rwkv main) for both;
   update `SHA256SUMS` (weights, architecture, manifest, WEIGHTS-NOTICE, time heads of the two packages), `EXPORT.md`
   (a section: keys, checkpoints, sha256, parity, commands = `run_cpu_export.sh`), `COMPARISON.md` and
   `RELEASE-NOTES-draft.md` (Small / Tiny Instant-Only rows: SM205 -0.067% instant vs `sm197sio` on the 732 set, SM204
   arm I -0.048% vs `sm189tio`; the new Tiny ensemble weight), `HANDOFF-next-family.md`. Keep the old packages.
6. **Commit and push this branch** (`export-instant-lo`): results, `export-<key>.json`, this HANDOFF (status line).

## kuma3 port (later step; nothing changed in `C:/Users/jonat/workspace/kuma3/`)

What it will need (see `kuma3/HANDOFF-phase3.md`): merge the final fork main into core `port-next-family`, bump the
backend; in the app `anki-common/src/main/kotlin/com/ichi2/anki/RwkvOffline.kt` `NEXT_SIZES`: `rwkv-sm197sio.bin`
(1,354,625 B) -> `rwkv-sm205sio.bin` (1,354,625 B) and `rwkv-sm189tio.bin` (755,481 B) -> `rwkv-sm204tio.bin`
(755,481 B) plus the asset files, `RwkvOfflineTest.kt` and `RWKV.md`; core
`rslib/src/scheduler/rwkv/offline_session_input_tests.rs` (pairs `sm195th + sm197sio`, `sm197tth + sm189tio` -> the new
keys); `offline_engine.rs::instant_ensemble_weight` picks the weight by layer plan + session inputs only, so it must
return the new pair's weight (the fork's new constant) for the session-input six-layer pair instead of 0.72 (kuma3 ships
only the new pair). Answer-time heads are not bundled in kuma3 (no reader there). Then `core-test.sh 'rwkv::'`, backend
and APK rebuild, app unit tests; one PR after the tests (memory: kuma3 port), no push without the user.
