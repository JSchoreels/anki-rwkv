# Full Tiny update timing (SM228)

Closed on 16 December. Full Tiny update timing (002657-sm228) ran once at 14:57:07–14:57:31 Brussels. The ticket ID is in gpu/check.out. See the [reviewed verdict](sm228-result.md) and [aggregate data](gpu/summary.json). No repeat or model reuse.

## Original registration

Read design.md, the main AGENT.md and the operator handoff. Only Factory Log dispatches. From main run the absolute phase.py path with original then isolated in fresh CPU processes using the main venv Python with -B -X utf8. Those preflight receipts are already present locally. Do not repeat. The two SHA-256 values match. Instrumented trainer SHA-256 (LF) is 2e4568b550095b2153acca40e93c4fca1db9eaba2b8228e9a57e47df490f5268.

Check the live queue, quiet windows, stops and outside load before the only detached launch.py call. It requests GPU timing and exclusive heavy CPU use. No direct timed child calls. Inspect gpu/launch-sm228-gpu.log, gpu/check.out, gpu/STOP, gpu/passed.json and gpu/sample/expertium/E89-F65e-F77a/result.json and updates.jsonl. All raw files and weights stay local. On stop investigate without retry. A fresh reviewer verifies the 25 comparisons, timing scope and phase shares before reporting or ranking the next work. Never use the diagnostic master or interpret incidental throughput from accuracy runs as a benchmark.
