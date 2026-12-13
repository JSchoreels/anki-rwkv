# Mixed-weight Tiny confirmation (SM223)

The first screen (SM222) passed on seed 2025. Repeat with cool-down seed 2026 on the same cohorts under automatic continuation (D-1213-01). Track branch codex/sm223, checkout C:/Users/jonat/.codex/worktrees/sm223/anki-rwkv. Read design.md for the registered comparison. The detached launcher uses the main anki-rwkv checkout's queue, owner sm223. Do not edit the training trees sm221-run, sm179-run or sm195-run while running.

## Supervision and recovery

- Inspect gpu/launch-sm223-gpu.log, gpu/launch-sm223-gpu.nohup, gpu/smoke.out, gpu/train-*.out, gpu/score.out, gpu/gpu-minutes.jsonl and gpu/report.out. Per-step logs and the main queue history contain ticket IDs. Never repeat a live step. Expected sequence in GPU minutes is trainer smoke 8, stock control 15, GPU smoke 20, cool-down twice 165, extra pass 60, scoring 15 + 22 + 20, optional before-extra score 15. Budget 570. A requested snapshot stop after 400 control users may exit 1. Require a passing G1 comparison and matching stock snapshot before continuing.
- For a user stop set the main local supervisor PAUSE and gpu/STOP. Do not resume without explicit permission. Respect quiet windows. Investigate SM223 STOP and report the cause. Never bypass a failed proof or budget limit. Check ticket files, real Windows processes and current outputs before any recovery. A stopped partial extra pass is preserved for inspection. Use the same hidden WMI launch from the owning chat only after resolving the cause and confirming no duplicate.
- Detached Windows command with ShowWindow=0 and current directory at the main checkout follows. The launcher resumes completed steps and retained snapshots. A shell alone may die with its parent.

```text
"C:\Program Files\Git\usr\bin\bash.exe" -c "export PATH=/usr/bin:/mingw64/bin:$PATH; exec bash C:/Users/jonat/.codex/worktrees/sm223/anki-rwkv/artifacts/small-model/sm223/launch-sm223-gpu.sh >> C:/Users/jonat/.codex/worktrees/sm223/anki-rwkv/artifacts/small-model/sm223/gpu/launch-sm223-gpu.nohup 2>&1"
```

## Read-out

After the last GPU ticket, allow the CPU report to finish. Require SM223 DONE and inspect sm223-result.json and sm223-result.md. A missing or stale report with no running reporter can be regenerated from this folder using `C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe -B -X utf8 sm223_report.py report` (0 decided, 2 pending). Verify 723 reference users on both standard formats, 761 on decisive REF and 723 T24 ensemble users. Keep Curve outside this Instant-Only test. Report grade guards, coverage, before/after extra pass, LogLoss changes and paired intervals, training seconds, throughput vs controls, peak MiB and GPU minutes. A GO completes the two-seed test. Reconcile both reports and check the grade limits before any separate integration review. Do not export or alter Anki here. Apply D-1207-01 only to a full GO.

A fresh result agent checks and commits only sm223-result.md, sm223-result.json, gpu/launch-sm223-gpu.log, gpu/gpu-minutes.jsonl, gpu/check-gpu-sm223.json, gpu/check-ctl-sm223.json, gpu/sm223-rows-732.jsonl, gpu/sm223-rows-decisive.jsonl, gpu/train-sm223-rk2x-result.json, gpu/report.out and gpu/smoke.out on codex/sm223. Check for private content before pushing. Exclude work/, checkpoints, predictions, raw histories and private records. Factory Log updates the decision logs, factory page and measured track, performs fresh audits and re-ranks the next authorized work automatically.
