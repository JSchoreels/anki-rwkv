# Synthetic six-bit arithmetic (SM227)

Closed on 16 December. Synthetic check (002656) completed in five seconds. See [the verified result](sm227-result.md) and [aggregate data](gpu/summary.json). No remedy. Do not retry or reopen user scoring.

## Original instructions

Read design.md and main AGENT.md. Only Factory Log dispatches, once from the main checkout, with the main venv Python, -B -X utf8 and the absolute path to this directory's fixture.py cpu, then launch.py detached only after CPU success. No retries. The launcher's sole GPU ticket is recorded in gpu/check.out. Check gpu/launch-sm227-gpu.log, gpu/STOP, gpu/cpu.json and gpu/gpu.json. Keep gpu/frozen.pt local. Inspect the actual queue before any action. Require the exact clean script revision and the pinned scoring tree at ../wt/sm195-run. A fresh reviewer verifies the aggregate results, first differing recorded writes and whether unfused encoding avoids discrepancies. Preserve the existing scoring stop, do not infer model quality or open another ticket. Reassess under the standing authorization.
