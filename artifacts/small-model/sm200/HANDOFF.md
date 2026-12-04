# Handoff: answer-time heads for the next family (SM200)

**Status (Fri 12-04 ~20:30): CLOSED. `SM200 DONE` 19:40:57, 584 GPU min; read-out steps 1-3 done (RESULT.md). All six heads pass the gate (-19.8% to -21.9% vs user median), recalibration go for all six; Big heads trained on 1,922 users (69 OOM skips). Step 4 (export) DONE 12-04 evening: `time_heads_package.py` (+ `export-<key>.json`), fork main `371d9a4a4` (heads, fixtures, build copy list, tests; next-family fast-forwarded to it), rc-next-family packages refreshed (sources.py check, check_testvectors, check_time_vectors PASS for all six); Python suites still to run on the Mac.** (Old status: launcher running, waiting for SM199; nothing had run on the GPU yet.) Design
`design.md` (pre-registered before any GPU ticket). CPU proof PASS (SM117 checks C0-C9 + the new C10 session-input check on all six models, 44 checks, 864 s) (`check-cpu-sm200.json`, log
`check-cpu-sm200.out`). Dry run OK (`gpu/launch-sm200-gpu-dryrun.log`). Branch `sm200`, worktree
`C:/Users/jonat/workspace/wt/sm200`, launched from commit `0a461b1f`.

## The running launcher

- `launch-sm200-gpu.sh`, started 01:36 Fri 12-04 hidden via WMI (ShowWindow=0): Windows PID 38892 (wrapper bash), MSYS PIDs 95870 (wrapper) and 95871 (launcher). At 01:36 it logged "waiting for SM199 DONE / STOP (lines after 83 ...)".
- Log: `C:/Users/jonat/workspace/wt/sm200/artifacts/small-model/sm200/gpu/launch-sm200-gpu.log` (lines
  `[sm200 MM-DD HH:MM:SS] ...`); stdout/stderr `gpu/launch-sm200-gpu.nohup`. Last line `SM200 DONE` or `SM200 STOP`
  (the line before a `SM200 STOP` names the step and file). Queue owner `sm200`, purposes start with
  `Answer-time heads for the next family (SM200): `.
- Order: (0) waits for `SM199 DONE|STOP` (new lines of `wt/sm199/.../gpu/launch-sm199-gpu.log`, poll 5 min), then for
  the RC agent's GPU work (`rc-next-family/work/ens/launch-ens-gpu.sh`, the Tiny ensemble ticket of ~25-40 min, or any
  other `rc-next-family/**/launch-*.sh` / `rc-next-family` queue ticket; gives up after 120 min without a ticket);
  (1) GPU smoke R (committed REF rows of all six reproduced, `gpu/check-gpu-sm200.json`); (2) per model in the order
  Tiny two-head (`sm197tth`), Tiny Instant-Only (`sm189tio`), Small two-head (`sm195th`), Small Instant-Only
  (`sm197sio`), Big two-head (`sm187`), Big Instant-Only (`sm188`): head smoke (peak GPU memory logged), head training,
  bitwise grade check, scoring, `decide` (gate), head report, SM120 scoring, (once) dump smoke, dump, background CPU
  recalibration; (3) wait for the recalibrations, recalibration report, final check, `SM200 DONE`.
- Budget: used + expected <= 840 GPU min (14 h hard stop) before every ticket, else `STOP: GPU budget` (the head report
  is still written). `gpu/gpu-minutes.jsonl` records every ticket's minutes.

## ETA

SM199 DONE expected about 05:30-07:00 Fri 12-04, the RC Tiny ensemble ticket after it (~25-40 min), so SM200's first
ticket about 06:00-07:45. GPU plan about 11 h (Tiny ~1.6 h per model, Small ~1.9 h, Big ~2.1 h, from SM117 / SM119 /
SM138 / SM140 timings), then the last background recalibration and the report about 2 h (SM128's Big pair took 2 h 10
from the last dump to the report). **`SM200 DONE` about 19:00-21:00 Fri 12-04** (later if SM199 runs its arm c: SM199's
own ETA with c was about 11:20, which moves everything about 4.5 h).

## Wait (background, matches only NEW lines)

```bash
L=C:/Users/jonat/workspace/wt/sm200/artifacts/small-model/sm200/gpu/launch-sm200-gpu.log; N0=$(wc -l < $L); until tail -n +$((N0 + 1)) $L | grep -qE 'SM200 (DONE|STOP)[[:space:]]*$'; do sleep 300; done; tail -5 $L
```

Alive (PowerShell): `Get-CimInstance Win32_Process -Filter "Name='bash.exe'" | Where-Object { $_.CommandLine -like '*launch-sm200*' } | Select ProcessId, CommandLine`

## Stop / resume

- Stop between tickets: `touch C:/Users/jonat/workspace/wt/sm200/artifacts/small-model/sm200/gpu/STOP`. A running
  head training: cancel its ticket (`C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe
  C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py cancel <ticket>`) and kill the launcher; a relaunch resumes
  from `resume.pt`.
- Resume (remove `gpu/STOP` first; finished steps are skipped; the SM199 / RC waits are skipped once
  `gpu/sm199-ended` / `gpu/rc-cleared` exist; `gpu/gpu-minutes.jsonl` keeps the budget):

```powershell
$si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0}; Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='"C:\Program Files\Git\usr\bin\bash.exe" -c "export PATH=/usr/bin:/mingw64/bin:$PATH; bash C:/Users/jonat/workspace/wt/sm200/artifacts/small-model/sm200/launch-sm200-gpu.sh >> C:/Users/jonat/workspace/wt/sm200/artifacts/small-model/sm200/gpu/launch-sm200-gpu.nohup 2>&1"'; ProcessStartupInformation=$si}
```

- Do not edit `scripts/`, `expertium/`, `rwkv/` of `wt/sm200` and do not merge into it while it runs (the launcher
  refuses uncommitted source at start; SourceWatch). Edits elsewhere under `artifacts/` are fine. Never `git checkout`
  the launcher (LF in the working copy).

## Read-out after `SM200 DONE` (CPU, fresh agent; Sonnet medium is enough)

```bash
cd C:/Users/jonat/workspace/wt/sm200
PY=C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe; D=artifacts/small-model/sm200
grep -E 'GPU smoke|smoke head|smoke:|head training:|bitwise|scored users|decide|report|recalibrated|dumped|GPU minutes|DONE|STOP' $D/gpu/launch-sm200-gpu.log | cut -c1-400
# re-print only if needed (the launcher already ran them; every command needs SM179_INPUTS=session):
SM179_INPUTS=session PYTORCH_JIT=0 $PY -X utf8 scripts/sm117_head.py report        # -> $D/sm200-result.{md,json}
SM179_INPUTS=session PYTORCH_JIT=0 SM125_TAG=sm200-recal SM125_MODELS="sm197tth sm189tio sm195th sm197sio sm187 sm188" \
  SM125_TITLE="# Rolling recalibration for the next family (SM200): result" $PY -X utf8 scripts/sm125_recal.py report
$PY C:/Users/jonat/workspace/anki-rwkv/scripts/r01_inspect.py $D/sm200-result.md --lines 60
```

1. **RESULT.md** in `artifacts/small-model/sm200/`: per model the head gate (grade unchanged bitwise; answer-time
   LogLoss of the head vs the card's last time and the user's running median, with CI and %; mean |ln error|), the
   reliability of P(recall within S seconds) at the seven S (report only), and the recalibration verdict (G1-G4, the
   21 cells of 2-10 s). Compare as information with the 11-28 heads of the same size: Big
   `wt/sm117/artifacts/small-model/sm117/sm117-result.md` (the show-time big model (SM91s2), the show-time
   instant-only big model (SM99)), Small `wt/sm119/artifacts/small-model/sm119/sm119-result.md` (the show-time
   two-head cool-down for Small (SM118), the longer Small Instant-Only model (SM113)), Tiny
   `wt/sm138/artifacts/small-model/sm138/sm138-result.md` (the six-layer Tiny (SM130)); recalibration
   `sm125` / `sm128` / `sm140` results. GPU minutes per step from `gpu/gpu-minutes.jsonl`, peak GPU memory from the
   smoke lines. Every model as "plain name (ID)" in every sentence, "%" never "points". Answer time = front + back,
   question shown to grade press, capped at the maximum answer seconds; recall within S s includes reading the back.
2. **Commit** on `sm200` (`git -c user.name="Jonathan Schoreels" -c user.email="jonathan.schoreels@gmail.com" commit`,
   message ending with a blank line + `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`), `git add -f`
   only: `RESULT.md`, `HANDOFF.md`, `sm200-result.{md,json}`, `*-gate.json`, `gpu/*.log`, `gpu/*.out`, `gpu/*.json`,
   `gpu/gpu-minutes.jsonl`, `gpu/sm200-*-rows.jsonl`, `gpu/grade-rows-*.jsonl`, `../sm200-*-head/train.json`,
   `../sm200-recal/sm200-recal-result.{md,json}`, `../sm200-recal/rows/*.jsonl` (gzip if > 20 MB, as SM140),
   `../sm200-recal/gpu/dump-*.jsonl` (index only), `../sm120/gpu/sm120-<key>-rows.jsonl`; never `.pth`, `resume.pt`,
   `.npz`, `*.hist/`, `grade-dump-*`, `work/`, `data/`. Never `git add -A`. `git fetch` + merge `origin/sm200`, push
   `sm200`; no force-push, no hook bypass. Do NOT edit `pages/` or `docs/decisions/` (the main session does).
3. Mark this HANDOFF closed (verdicts in one line). Tell the main session: verdicts, GPU minutes, whether the export
   step 4 can start.
4. **Export step** (separate fresh agent, only for heads whose gate passed; Opus, since the fixture needs the session
   raw values): see design.md "Export to the fork". Start from
   `wt/fork-rc-export/artifacts/small-model/fork-rc/time_heads_package.py` (the SM138 heads' packager; copy it into
   `artifacts/small-model/sm200/` with six TARGETS: kind / arch / weights file `<key>/weights.f32.bin` in the fork,
   head stem `<key>/time_head`, fixture `<key>`), run with `SM179_INPUTS=session PYTORCH_JIT=0`
   `RWKV_TESTVECTOR_DATA=<synthetic users>` `SM179_TIME_DATA=<synthetic show-time export>` (regenerate both with
   `synthetic_testvector_users.py` and `--show-time-layout` as in `rc-next-family/EXPORT.md` step 1; synthetic users
   900001 / 900002 only), `--head-dir artifacts/small-model/sm200-<key>-head --master <pinned master> --fork
   C:/Users/jonat/workspace/wt/fork-next-family`. Parity: trunk bitwise vs the fork's `weights.f32.bin`, PyTorch head
   vs the files f32 and int8, `check_time_vectors.py` PASS at 1e-5. Then copy the three head files into
   `C:/Users/jonat/workspace/rc-next-family/models/<key>/` (update `SHA256SUMS`) and commit them on fork branch
   `next-family` (`qt/aqt/rwkv_inference/<key>/time_head.*`, the fixture, the runtime wiring that maps each next key to
   its head; `cargo test -p anki --lib rwkv::` as in `HANDOFF-next-family.md`), push the branch. No release build, tag
   or upload without the user's OK.
