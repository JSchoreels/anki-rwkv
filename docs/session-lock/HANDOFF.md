# Session-opening freeze (SESSION-LOCK)

The public CPU pilot (002739-sessionlock) started on December 18 at 21:25:08 Brussels under a single heavy CPU claim. Use the existing completion event. One attempt, one thread, 30 minutes maximum including setup. Preserve any failure. No retry, training, GPU use or wider validation.

The first show after a break of at least 30 minutes stands in for session opening. Compare predictions frozen at that point with predictions after each answer and at the recorded show. Use only previously seen cards and the first 5,000 answers including warm-up in the first paired block of matched six-bit Small (SM231). The current Small model (SM205) uses the same six-bit state. Compare the remaining original pool with a refreshed pool at 82% after removing answered cards. These recorded sequences cannot establish how users would respond to a different queue.

The local runbook and design are under `artifacts/stable-due-count/session-lock/`. The queued command uses the main checkout's virtual environment with `-B` and the absolute path to `pilot.py run`. The operator directory `artifacts/factory-page/codex/session-lock/` holds the launch pins, `status.md`, `queue.log` and `queue.err`. Keep the local arrays private.

Require one clean exit, the release of the CPU claim and a matching `output/passed.json` under the runbook directory. Check the script, protocol, checkpoint, reference scorer and output hashes. Within the 32-history block, require 14 covered histories and 29,517 control keys, with both live and last-answer LogLoss within 0.0002 of the archived values for each history. These checks cover the reference predictions. Report the eligible opening subset separately. The analysis owner handles the aggregate comparison after verification.
