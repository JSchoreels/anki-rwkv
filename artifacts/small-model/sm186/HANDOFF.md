# Session models at shipped formats (SM186): handoff

Status: RUNNING since 07:35 Sun 11-29 (relaunch after the first smoke stopped on the missing int6 codec; see design.md "Amendment").
Launcher hidden via WMI (wrapper pid 41112). Tickets: GPU smoke (~3 min), then 732-set scoring of `sm183-th-ses` at T24,
`sm183-io-ses` at T24, `sm185-th-ses` at F6 (~15-25 min each), then the CPU read-out. ETA `SM186 DONE` about 08:45.

- Run tree `C:/Users/jonat/workspace/wt/sm186-run` (branch `sm186-run`, `2bf73744` = `cd220759` + SM152 codec files from `a2554b1c`). Never edit it.
- Log `gpu/launch-sm186-gpu.log`; patterns `smoke OK`, `SM186 DONE`, `SM186 STOP` (cause on the `STOP:` line; scorer output `gpu/score.out`, smoke `gpu/smoke.out`, `gpu/smoke-check.json`).
- Wait (Bash, run_in_background): `until sed -n '/07:35:46\] launch/,$p' C:/Users/jonat/workspace/wt/sm186/artifacts/small-model/sm186/gpu/launch-sm186-gpu.log | grep -qE 'SM186 (DONE|STOP)'; do sleep 60; done`
- Stop: `touch gpu/STOP`. Resume (scored users kept): rerun the same WMI command line as SM183's handoff with `wt/sm186/artifacts/small-model/sm186/launch-sm186-gpu.sh` and `.../gpu/launch-sm186-gpu.nohup`.
- Read-out (fresh Sonnet medium agent): `cd` here, `OMP_NUM_THREADS=2 C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe -X utf8 sm186_report.py report` (exit 0 decided, 2 pending) -> `sm186-result.{json,md}`. Report per model (a) new vs release at the format, (b) own format cost vs own REF and vs the release's format cost (rule 2: growth <= 0.05%), budget vs Big int8 CI upper (Tiny <= +1.0%, Small <= +0.5%). Write RESULT.md, update this status; `git add -f` RESULT.md, HANDOFF.md, sm186-result.*, gpu/sm186-rows-732.jsonl, gpu/smoke-rows.jsonl, gpu/smoke-check.json, gpu/*.log, gpu/*.out, gpu/gpu-minutes.jsonl, gpu/smoke-ok; identity Jonathan Schoreels; fetch + merge origin/sm186 before push. Never work/, data/, .pth, .npz, quiet.json, .claude/. No pages/ edits.
- Pre-launch check (CPU): the release REF rows of SM183 / SM185 equal SM148's REF rows exactly (723 users, both heads), so SM148 (T24) / SM152 (F6) release rows are reused. The report already reproduces SM164's release-vs-Big cells (e.g. Tiny two-head curve +0.722% [+0.548, +0.899]) and SM183 / SM185's gains.
