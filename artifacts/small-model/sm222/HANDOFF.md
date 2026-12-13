# Mixed-weight Tiny Instant-Only (SM222, originally SM221-MIX)

Jonathan approved automatic continuation including this screen on December 13. This supersedes the earlier local proposal's approval hold. Track branch codex/sm222, checkout C:/Users/jonat/.codex/worktrees/sm222/anki-rwkv. Read design.md for the registered comparison. The detached launcher uses the main anki-rwkv checkout's queue, owner sm222. Do not edit the training trees sm221-run, sm179-run or sm195-run while running.

## Supervision and recovery

- Inspect gpu/launch-sm222-gpu.log, gpu/launch-sm222-gpu.nohup, gpu/smoke.out, gpu/train-*.out, gpu/score.out, gpu/gpu-minutes.jsonl and gpu/report.out. Per-step logs and the main queue history contain ticket IDs. Never repeat a live step. Expected sequence in GPU minutes is trainer smoke 8, stock control 15, GPU smoke 20, cool-down twice 165, extra pass 60, scoring 15 + 22 + 20, optional before-extra score 15. Budget 570. A requested snapshot stop after 400 control users may exit 1. Require a passing G1 comparison and matching stock snapshot before continuing.
- For a user stop set the main local supervisor PAUSE and gpu/STOP. Do not resume without explicit permission. Respect quiet windows. Investigate SM222 STOP and report the cause. Never bypass a failed proof or budget limit. Check ticket files, real Windows processes and current outputs before any recovery. A stopped partial extra pass is preserved for inspection. Use the same hidden WMI launch from the owning chat only after resolving the cause and confirming no duplicate.
- Detached Windows command with ShowWindow=0 and current directory at the main checkout follows. The launcher resumes completed steps and retained snapshots. A shell alone may die with its parent.

```text
"C:\Program Files\Git\usr\bin\bash.exe" -c "export PATH=/usr/bin:/mingw64/bin:$PATH; exec bash C:/Users/jonat/.codex/worktrees/sm222/anki-rwkv/artifacts/small-model/sm222/launch-sm222-gpu.sh >> C:/Users/jonat/.codex/worktrees/sm222/anki-rwkv/artifacts/small-model/sm222/gpu/launch-sm222-gpu.nohup 2>&1"
```

## Read-out

After the last GPU ticket, allow the CPU report to finish. Require SM222 DONE and inspect sm222-result.json and sm222-result.md. A missing or stale report with no running reporter can be regenerated from this folder using `C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe -B -X utf8 sm222_report.py report` (0 decided, 2 pending). Verify 723 reference users on both standard formats, 761 on decisive REF and 723 T24 ensemble users. Keep Curve outside this Instant-Only test. Report grade guards, coverage, before/after extra pass, LogLoss changes and paired intervals, training seconds, throughput vs controls, peak MiB and GPU minutes. A GO needs a second seed before export. Apply D-1207-01 only to a full GO.

A fresh result agent checks and commits only sm222-result.md, sm222-result.json, gpu/launch-sm222-gpu.log, gpu/gpu-minutes.jsonl, gpu/check-gpu-sm222.json, gpu/check-ctl-sm222.json, gpu/sm222-rows-732.jsonl, gpu/sm222-rows-decisive.jsonl, gpu/train-sm222-rk2x-result.json, gpu/report.out and gpu/smoke.out on codex/sm222. Check for private content before pushing. Exclude work/, checkpoints, predictions, raw histories and private records. The owning chat updates the decision logs, factory page and measured track, performs fresh audits and re-ranks the next authorized work automatically.
