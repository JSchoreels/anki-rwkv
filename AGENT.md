**R01 speed-loop agents, start here:** read [Token efficiency](#token-efficiency) and [R01 iteration quick reference](#r01-iteration-quick-reference) below, then [docs/R01_HOST_PATH.md](docs/R01_HOST_PATH.md), the current round order, decisions and promotion gate in [docs/R01_NEXT_ROUND_PLAN.md](docs/R01_NEXT_ROUND_PLAN.md), and the latest round summary linked from `artifacts/retraining/gpu-retrain-r01/README.md`. The rest of this file still applies; skim it once and reread only the section you are about to act on. Data quality and broader validation do not arise in R01 speed iterations unless the human asks for them.

**Parallel sessions:** when several agents share this checkout, follow [docs/R01_PARALLEL_SESSIONS.md](docs/R01_PARALLEL_SESSIONS.md) for file ownership, the `scripts/r01_queue.py` run queue (launch a GPU job once as one background job; it waits its turn without polling and the session is notified when it ends), `scripts/r01_claim.py` edit claims and the commit rules.

**Subagent rotation (human decision 2026-10-14):** never keep a subagent alive while it waits on a long job.
- **Hand off before waiting:** before any wait on a GPU queue job, training or evaluation:
  1. enqueue the job detached, so the agent has no background children and the job's completion doesn't wake it;
  2. write its outputs to files;
  3. commit a short `HANDOFF.md` with tickets, output paths and the exact follow-up commands;
  4. stop.
- **Respawn fresh:** when results land, start a fresh agent from the handoff file.
- **Why:** long-lived agents re-sent 300–685k tokens of context on every wake, while a fresh agent finished a task in about 53k.
- **Model choice:** keep mechanical work such as scoring, tables and runbooks separate from design. In Claude use Sonnet for routine tasks and Opus for design. In Codex follow the delegation guidance under Token efficiency.
- **Queue position:** detach jobs when first enqueued; re-registering a waiting ticket loses its queue position.

## Factory supervision and continuation (confirmed 2026-12-13)

- **Ownership and recovery.** Keep one orchestrator. On transfer or restart, read this section, the current decision logs, the local supervisor handoff and the active experiment handoff. Reconcile them with the latest user instructions, live queue, actual launchers and results before dispatching. Keep project rules here so the next owner can apply them without another assistant's private memory.
- **Continuous work.** Within the approved goal of better recall prediction or smaller models, choose and start the next eligible backlog item automatically. Tell Jonathan what started, why, its GPU budget and what it decides. Continue independent CPU preparation alongside accuracy runs within resource limits. A design agent may prepare the next experiment while the current one finishes. On an empty queue, check for ongoing read-outs, crashes, quiet windows, stops and pending decisions before starting work. A result receipt only suppresses repeat processing of that result. An idle GPU still requires a decision.
- **Pending decisions (December 16).** A pending decision blocks only work that depends on the answer. Identify those dependencies, send the question once and immediately move work that remains useful under either answer to the front of the backlog. Start the highest-ranked eligible item in the same turn. If accuracy or evaluation is blocked, consider smaller models, reviewing training throughput and preparing speed improvements within the existing authorization. Keep a concrete independent fallback in the plan with its next action and completion criteria. If no GPU item is eligible, do useful CPU work and reassess after each result. A healthy watcher, a repeated audit or a status refresh alone does not count as progress. If every productive option is blocked, record why for each option, alert Jonathan once and reconsider on the next existing wake. Respect the limits below.
- **Limits.** Respect explicit stops until explicit resumption, queue ownership, quiet windows, fixed budgets, pre-registered quality and size gates and the exploration stop in D-1207-01. Once two consecutive completed ISO weeks from 2026-12-07 lack a qualifying GO of at least 0.05%, stop opening exploration screens and continue only authorized preparation or delivery work. Ask before changing priorities or limits, accepting a real trade-off, starting broader validation, touching private profiles, installing software, releasing or publishing externally beyond approved factory operations. The separate R01 iteration and validation requirements below remain in force.
- **Reporting.** Use English with Jonathan, including automatic updates. In chat, headings, tables and follow-ups, introduce every model, experiment, ticket and commit with a short descriptive name followed by its ID in parentheses. Log each new finding or decision once, including negative and inconclusive results. Give the matched reference, effect, uncertainty, coverage, verdict and next step. For speed results include reviews/s and the matched control. Separate Curve and Instant, candidate status and actual activation. Keep routine checks quiet.
- **Planning.** Use the [factory roadmap](pages/README.md#factory-roadmap) at each ranking. Compare four weeks of completed GPU time with the flexible goals of 40% accuracy, 30% smaller models, 20% training speed and 10% delivery. Prefer a neglected objective when the evidence and costs justify it. Never spend a quota for its own sake. Review progress and priorities every Monday and reassess milestones and cumulative gains at each calendar month change through the existing wake mechanism.
- **Speed experiments (19 December, D-1219-01).** Within the existing approved budget, automatically prepare and dispatch correctness-preserving speed comparisons. This supersedes older per-round approval requirements for that scope. Freeze a matched control, exactness checks, timing isolation, memory limits, stop conditions and the remaining budget before launch. Stop on any mismatch or overrun. Keep all applicable R01 acceptance, drift, round-count and validation rules. Never infer more budget from an idle GPU. Ask only for a budget extension, a changed scope or a real trade-off.
- **Reserve ownership (D-1219-02).** The single operator owns each reserve shortage through recovery. At the early warning, commission a fresh design ranking under the existing priorities, prepare and verify the next independent packets, admit eligible work and recheck the unstarted reserve after dispatch. Do this alongside active work, before the next start could consume the 24-hour floor. No approval per ranking. Acknowledging an alert does not complete this assignment. Keep at least three independent CPU milestones ready. If a necessary input is missing, create the actionable prerequisite and continue other work. Record any irreducible shortage with a concrete restart condition. Follow [reserve recovery](docs/FACTORY_GRAPH.md#rolling-reserve-and-automatic-dispatch).
- **Anki integration.** For future model families accepted for integration, activate the new defaults in the same fork integration, verify model selection, loading and weights without an opt-in flag and announce the change. Respect explicit choices and existing release gates. This is prospective.

**Priority re-assessment:** after each final result or gate stop, re-rank the next steps before a new experiment. Intermediate tickets follow the active protocol.
- **Who:** once the result agent has committed its verdict, start a fresh design agent with high reasoning effort for the re-assessment.
- **Input:** the current goal, latest decision logs, live plan and backlog in `pages/data/factory-curated.json`, the track's design and results, and parked items. Use branch-specific documents such as `docs/SMALL_MODEL.md` on the small-model branch as historical context.
- **Output:**
  1. updates the backlog rows the result touches (status, next step, items superseded or newly justified);
  2. proposes a ranked top 3 in the track's "Priorities" section, each with a one-line reason against the goal, GPU cost and what it decides;
  3. names any queued step that the result made pointless or mis-sized.
- **Dispatch:** the design agent only proposes. The owning session checks the ranking against the standing authorization, records the decision in both decision logs and updates the factory page. Proceed with eligible work without a new approval for every ranking. If one item needs a decision, continue independent authorized items and explain the specific blocker.

**Supervision and audits.** Use completion events and one hourly fallback. On each wake check the queue history and post-push cursor. Run a fresh lightweight agent through [FLOW_AUDIT.md](docs/FLOW_AUDIT.md) only for uncovered completed tickets and another fresh lightweight reviewer for each new digest part. Hourly checks cover service health, deployment, idle recovery and missed events. Skip already reviewed ranges and unchanged status reports. Never bypass pre-push checks.

**Campaign activity.** On the existing hourly Factory Log wake, respect PAUSED, then run `.venv/Scripts/python.exe -B scripts/donations_activity.py --record` even if the gate returns OK. Keep the four-hour counts private in `artifacts/factory-page/codex/campaign-uploads.jsonl`. A donor group counts once per window with a nonempty campaign upload, including repeat donors. The [checker](scripts/donations_activity.py) compares equivalent UTC hours on recent days and detects abrupt stops. Follow the [alert rule](docs/decisions/DECISIONS-full.md#d-1216-13---monitor-campaign-uploaders-hourly-you). On ALERT, notify Jonathan in the discussion once and use `--ack EVENT_ID` only after successful delivery. On UNAVAILABLE, check the ingestion worker and freshness. A missing count cannot establish a drop. Skip this check on ticket completions.

# Optimization records

`docs/GPU_OPTIMIZATIONS.md` is the persistent list of GPU and general training
optimization tracks, including ideas that have not been implemented or tested.

- Record newly proposed optimization ideas in that file before finishing the
  task. Give each track a stable ID, a short description, status, and next step.
- Keep pending, running, failed, inconclusive, and completed tracks visible.
  Never remove an idea because it lacks measurements or a trial failed. Update
  its existing row rather than creating duplicates.
- Leave unmeasured values as `—` and label them pending. Do not substitute zero,
  projected gains, or another experiment's results for missing measurements.
- Compare held-out Curve and Instant binary log loss separately, together with
  elapsed training seconds and raw review presentations per second. The composite
  training objective and four-rating cross-entropy are different metrics.
- Record data splits, seeds, precision, batch/chunk sizes, update counts, label
  counts, and the timing scope. Compare optimizations against their own matched
  control. Disclose changes to training exposure or update schedules when
  comparing architectures or techniques that change training behavior.
- Distinguish measured throughput from complete training time and quality from
  numerical parity. Keep startup, preparation, transfer, validation, and capture
  costs explicit; do not divide log loss by time as an accuracy metric.
- Preserve the pending-track section when generating benchmark reports. Retain
  raw JSON/logs under `artifacts/` and link the evidence from the document.
- Record the full experiment Git commit ID when the process starts, together with
  whether the working tree is dirty and a preserved source snapshot for local
  edits/untracked code. Use `scripts/experiment_provenance.py` in experiment
  runners; keep this metadata in raw results and display it in the report.
- Record implementation commit IDs separately in `docs/GPU_OPTIMIZATIONS.md`
  after committing a change, with its track/bundle and experiment artifact links.
  A later implementation commit is not the revision tested by an earlier run.
  Until committed, label the change uncommitted. Never fill a missing historical
  experiment revision with the current HEAD or infer it from a timestamp.
- Preserve provenance for reused results and for each resumed training session.
  Restart experiment processes after source changes; their initial source
  snapshot cannot establish which later edits an already running process loaded.
- Preserve existing training checkpoints and unrelated workspace changes. Other
  chats can be working in this same checkout; inspect active runs before launching
  GPU benchmarks so timing is not distorted by competing jobs.
- Launch R01 cases through the current workspace's `scripts/run_gpu_r01.py` or `scripts/run_isolated_gpu_r01.py`; these apply live LOOP guards and isolate source before training. Do not directly launch archived runtime runners, which can retain obsolete rules. Reuse compatible recorded results and checks; provide a concrete repeat reason and a changed-behaviour purpose for any new smoke.

## Human-readable documentation

- Keep `docs/GPU_OPTIMIZATIONS.md` as a concise overview with stable tracks, statuses, decisions and links. Preserve full historical notes in `docs/GPU_OPTIMIZATION_HISTORY.md`.
- Put detailed progress, diagnostic attempts and per-step evidence in the relevant run or iteration file; avoid duplicating them in overview documents.
- Keep folder READMEs short: purpose, what to open first, and where supporting evidence lives. Preserve raw results and source snapshots even when they are not routine reading.
- Write each Markdown paragraph or list item on one source line, without fixed-width hard wrapping; retain line breaks required by Markdown structure.
- For tables with a user-specified schema, use only the requested or explicitly approved columns. Suggest additional columns and obtain the user's confirmation before adding them.

## Data quality records

- Record dataset anomaly investigations, review-pattern audits, and proposed
  filtering rules in `docs/DATA_QUALITY.md`, with stable IDs, status, evidence,
  and next steps. Keep these separate from GPU and training optimization tracks.
- Preserve pending and completed investigations. Any claimed training benefit
  from filtering remains subject to the validation requirements below.

## Evaluation tolerance (adopted 2026-10-14)

- Training changes still need bit-identical parity (weights, updates, losses, held-out inputs) as before; this rule covers the evaluation path only.
- An evaluation path may differ from `scripts/fast_evaluation.py --mode reference` only by floating-point reduction order, and only when all of these hold against the reference on the same checkpoint and users (`scripts/check_fast_evaluation.py compare`, field `tolerance.passes`):
  - identical `validation_input_sha256` and identical label counts, benchmark sizes and coverage;
  - every aggregate metric (Curve/Instant log loss label-weighted and user-averaged; benchmark LogLoss, RMSE(bins), AUC and RMSE for both heads, review-weighted and user-averaged) within |Δ| ≤ 1e-6;
  - every per-user loss (the four R01 losses; benchmark LogLoss, RMSE(bins), RMSE) within |Δ| ≤ 1e-5;
  - per-user AUC within |Δ| ≤ 1e-4: AUC is a rank statistic, so a 1e-7 change can swap near-tied predictions and move one user's six-decimal AUC by about 1e-5.
- Every evaluation result records its mode (`fast`/`reference`, batch chunks) and the commit; `--mode reference` and the exact one-section mode (`--batch-chunks 8`) stay available, and any claim of bit-identical scores uses one of them.
- A new evaluation path, a changed batch size, precision, kernel or model architecture is re-checked against the reference before its numbers are used. Evidence and thresholds: [EVAL_SPEED.md](docs/EVAL_SPEED.md#evaluation-tolerance-rule).

### Discrete state codecs (adopted 2026-10-20)

- For +vq variants (discrete codeword choices) the GPU-vs-CPU check uses a looser rule than the strict one above; the base float state and the int8/int4 (+s) variants keep the strict 1e-5 rule.
- A +vq GPU check passes when, over the check users: no predictions are missing and per-user |Δ benchmark LogLoss| ≤ 3e-4 on both heads (curve/ahead and instant); and the review-weighted mean of the signed Δ is ≤ 1e-4 in absolute value on both heads. Both thresholds are flags of the check script (`--discrete-tol`, `--discrete-mean-tol`); the check JSON records the rule, the per-user Δ and the weighted mean.
- Extended 2026-10-21 (user approved, SM49): the coarse int formats with int4 note rows or int4 shift vectors (`s4` notes, `x4`, per-head scales `g`, e.g. w8+s4hx8, w8+s4hx4, w8+s4hgx4, w8+s4hgx4c8hx8n) also use this rule. With 15 levels, float noise of one ulp (±2^-23) before the rounding already moves their CPU results by 1.6e-5 to 2.9e-5 (the older int variants: 1e-6 to 3e-6), so the strict 1e-5 rule cannot hold. Every other int variant keeps the strict rule.
- Why: bitwise GPU = CPU is impossible for discrete codecs. The float state already differs by about 2e-6 between devices, and that flips any nearest-codeword pick whose squared-distance gap is about 1e-7 or less (near ties). The recurrence amplifies a flip, but the flips have random sign and average out over users. No first-flip instrumentation is required.

## Validation requires an explicit user request

- Before treating a set of changes as validated, run a matched multi-user quality
  and speed comparison on the user-approved number of distinct evaluation users.
  Implementation, numerical parity, finite losses, throughput benchmarks, and a
  single-user quality screen do not satisfy this validation gate.
- The human user must explicitly request this broader validation phase. A request
  to implement changes, keep an idea list, or recommend a sample size does not
  authorize launching it. Existing explicit run authorization remains valid within
  its original scope; do not silently enlarge it.
- Several changes may be tested together against a control. Record the exact
  bundle/configuration; validation of a bundle does not establish independent
  validation of every component.
- Before the approved run, record the comparison/control, evaluation user count
  and IDs or sampling rule, training/evaluation review budgets, holdout protocol,
  seeds, and acceptance criterion in `docs/GPU_OPTIMIZATIONS.md`. Keep the status
  as implemented, screened, or pending broader validation until this gate passes.
- User-agreed validation minimum: 500 distinct evaluation users sampled from
  IDs 1–5000. A 100-user run is only a preliminary regression screen and does
  not satisfy this gate. Consider 1,000 or more for numerical, architecture, or
  training-strategy changes and inconclusive results. Agreement on the sample
  size does not authorize launching a run; an explicit request is still required.
- Count distinct held-out evaluation users separately from training users. Use
  representative history sizes and paired per-user loss deltas; preserve an
  independent final test cohort. Explain whether a result concerns unseen users
  or later reviews of known users. Report both label-weighted and user-averaged
  Curve/Instant losses, uncertainty at the user level, and end-to-end timing.

## Token efficiency

- Keep tool output small: aim for at most 6,000 characters across a call, usually less. Use `scripts/r01_inspect.py <file> --section '## Heading'` for Markdown, `--start N --lines 40` for source, or repeated `--field dotted.path` for JSON; `@keys` lists object keys/array indices, and `/JSON/pointer` handles keys containing dots or slashes. The inspector defaults to 40 lines/6,000 characters and refuses whole JSON/JSONL dumps. Scope `rg` to known files and cap matches. Never print full process lists, `resources.jsonl`, `updates.jsonl`, profiler dumps, PTX/SASS or whole `result.json` files. Save detailed analyses under `artifacts/` and read back their short conclusions.
- Read this file once, then revisit only the relevant sections. `docs/GPU_OPTIMIZATIONS.md`, `docs/GPU_OPTIMIZATIONS_LOG.md`, `scripts/gpu_r01_training.py` and iteration reports must be read by section or selected fields; do not repeatedly dump them while waiting.
- When you know which fields or numbers you need, extract them with a short filtered script rather than a subagent.
- Delegate exploratory searches and reading to a lightweight subagent: use Haiku in Claude Code (`model: "haiku"`, Explore type for searches), or GPT-6 Luna in Codex (`spawn_agent` with `model: "gpt-6-luna"` and `fork_turns: "none"`). Use delegation when locating and summarizing evidence is substantial enough to justify a separate agent.
- Give each subagent a self-contained brief naming relevant files or search boundaries, the exact question, and the required output. Request concise findings with file paths and line numbers. Keep design, kernel/exactness reasoning, experiment decisions, and verification of consequential findings in the main agent.
- Before reading model or training code to pick R01 candidates, read [docs/R01_HOST_PATH.md](docs/R01_HOST_PATH.md) (structure, launch/sync counts, machine and noise facts) and update it when you learn something new.
- Run `scripts/r01_preflight.py --output artifacts/diagnostics/<round>/preflight.json --main-threads 1` once before diagnostics; it sets workspace-owned TMP/TEMP and CuPy cache, thread environment and UTF-8 before Torch/CuPy imports. Add `--cuda` only when a CUDA/NVRTC setup probe is needed; it is not a training or parity check. Compatible runtime records/probes are reused; changed runtime metadata requires a new output. Repeating a failed probe requires `--repeat-reason`. Helpers never change privileges or automatically retry failures. If a CUDA check stalls, inspect its `.log.run.json` resource counters and log tail once; diagnose system-call overhead early and use the available approval mechanism when a different execution environment is required.
- Finish all relevant source edits before exactness checks. Run a focused check through `scripts/r01_preflight.py --output <same preflight.json> --run scripts/check_<name>.py <arguments>`; it records command/exit/timing, preserves prior attempt logs and rejects training-source changes during the check. Do not edit training/check code until it finishes. Reuse compatible recorded checks; add a concrete repaired-failure or changed-behaviour reason for repeats. `r01_iterate.py --check <result.json>` records successful source-compatible evidence in the plan and checks it before freezing; runtime/build compatibility and purpose still need review. A worker-only change needs batch/RNG byte checks, not another identical GPU arithmetic check. New kernels still require their synthetic and real-model checks.
- Wait inside one helper/background job. Helpers emit one progress line every 60 seconds by default (`--heartbeat-seconds` permits 30–60). In Codex, after the initial session ID, use a 50–60 second `write_stdin` wait, with an outer `functions.exec` yield long enough to avoid unnecessary nested wait resumptions; never short-poll every 1–5 seconds or resample processes repeatedly. Keep user updates within the normal communication cadence. Check completion or actionable failure, then read only the final status and a bounded failure tail. Raw stdout and process counters remain in the log/sidecar; failures need an explicit resume after repair.
- Use `r01_close_round.py` to generate complete narratives, separate loss comparisons, provenance, a compact `*-handoff.json` and the README entry. Pass repeated `--next-step` arguments for concrete pending ideas. Do not write a new ad hoc report generator each round. Existing human summaries and commit records are preserved; use `--refresh-summary` or `--overwrite` only deliberately. `--preview <new artifacts directory>` tests rendering without changing recorded cases, the run log or the ledger.
- Prefer a fresh chat at a newly authorized round boundary, carrying the compact handoff, this file and the host-path notes. Creating another chat still requires the human's request. When continuing here, use those same small records instead of rereading the full history. A handoff closes the old budget; it never authorizes more iterations or broader validation.

## R01 iteration quick reference

An explicit human iteration count takes precedence over the three-consecutive-miss stop: complete the requested count, while retaining all acceptance, exactness and quality gates. Start such a round with `--round-authorization "<quoted request>" --round-iterations N` on `r01_iterate.py` (or `run_gpu_r01.py --prepare`); subsequent protocols inherit the count and progress. Never substitute the default three-miss stop for that count, infer a new budget from a handoff, or exceed the count. Uncounted rounds retain the three-miss stop.

For future rounds, bitwise-equal improvements are promoted when their measured throughput gain strictly exceeds the frozen measured timing-noise band, with no extra 2% or 5% floor. The original 5% target was a noise proxy. New protocols use `exact_promotion_rule=timing_noise`; missing measured noise leaves promotion pending. Preserve historical fixed-target protocols and decisions when reusing or reporting their evidence.

Run from the repository root with `.venv/Scripts/python.exe`; `R=artifacts/retraining/gpu-retrain-r01`.

Shortcut: `scripts/r01_iterate.py --iteration NNNN --previous PPPP --candidate <track> --set key=<json> --explanation "..." --evidence "..." --check-reason "..." --preflight artifacts/diagnostics/<round>/preflight.json` runs steps 1–6 below (control = previous accepted reference), compares the smoke bitwise, records background load and prints compact step/60-second progress lines. Optional repeated `--check <result.json>` arguments bind reusable evidence when creating the plan. Run it as one background job and resume failures with `--from-step`; prior console logs are preserved as numbered attempts. Pure profile/report resumes need no runtime probe. `scripts/report_gpu_r01_next.py --brief` prints one decision line. Fixed-window dispatch profiles are too noisy for effects under about 10%; pick small candidates on structure and let the full run measure them.

1. Write a plan in `$R/plans/iteration-NNNN-<agent>.json`: control track = previous accepted track with its exact options, one candidate track and options, and a 1–3 sentence case explanation (it becomes the run-log "What was tried" cell; put evidence in `selection_evidence`).
2. `scripts/run_gpu_r01.py --prepare --output $R/iteration-NNNN --iteration NNNN --previous $R/iteration-PPPP --plan <plan>`; add `--round-authorization "<quoted human request>"` only at the start of a newly authorized round.
3. `scripts/select_gpu_r01_next.py --model expertium --output $R/iteration-NNNN`.
4. Smoke: `scripts/run_gpu_r01.py --case --output $R/iteration-NNNN --model expertium --track <track> --smoke --check-reason "<changed behaviour>"`, then compare its `updates.jsonl` and hashes with the previous accepted smoke.
5. Full run: the same command without `--smoke` (about 2.5 minutes), redirected to `$R/iteration-NNNN-expertium-console.log`.
5b. Replicate blocks (rule `replicated_blocks`): `scripts/r01_replicates.py run --output $R/iteration-NNNN --sequence <control>,<candidate>,<control>,<candidate> --reason "<why>"` as one background job (each run about 90 s; it waits for system CPU at most 10%). Step 6's report reads the blocks; when its decision is "run replicate blocks to the next look", run two more blocks and rerun the report. Analyse ad hoc with `scripts/r01_replicate_stats.py --runs <case dirs> --calibrated-sd 1.01` and `scripts/r01_paired_timing.py`.
6. `scripts/profile_gpu_resources.py --case $R/iteration-NNNN/expertium/<track> --protocol $R/iteration-NNNN/protocol.json --output $R/iteration-NNNN/profiles/expertium-<track>`, then `scripts/report_gpu_r01_next.py --output $R/iteration-NNNN` (writes `summary.md`, `comparison.json` and the run-log rows).
7. Commit accepted code as the human, `git -c user.name="Jonathan Schoreels" -c user.email=jonathan.schoreels@jisko.be` (no global identity is configured; keep the agent's Co-Authored-By trailer), then run `scripts/r01_close_round.py --iterations FIRST-LAST --commit HEAD --agent <agent> --ledger-change "<change>" --ledger-tracks "<IDs>" --next-step "<pending idea>"`: it writes implementation records, reruns the reports with bounded logs, generates a complete round summary/handoff, updates the README and appends the ledger row. A failed report stops closure before a summary/ledger success is published. Existing commit identities must match; deliberate replacement preserves the earlier record. Review the generated narrative and add only material interpretation or caveats the recorded data cannot establish. Commit the ledger/log changes separately.
8. Sync the GitHub Pages dashboard (https://jschoreels.github.io/anki-rwkv/campaign.html; the site root is a hub page) whenever new results are recorded, at least at every round closure: run `scripts/build_r01_pages_data.py` (CPU-only; rewrites `pages/data/r01.json`), add a `MILESTONES` entry in that script for each newly promoted iteration (one plain-language sentence on what changed and why it helped), rerun the builder, commit `pages/data/r01.json` with the script, and push `main`. The human asked for this standing sync, so pushing for it needs no further confirmation. Pushes to `pages/**` trigger `.github/workflows/pages.yml`, which redeploys the site.

Exactness before freezing a protocol: `scripts/check_r01_exact_options.py --a <reference options> --b <candidate options> --output artifacts/diagnostics/<new dir>` compares loss and every gradient bitwise on five real batches (options as JSON or a plan path plus `--a-track/--b-track`); add kernel-level synthetic cases only for new kernels. The wrapper's `[drift]` and `[profile]` lines print queue wait, summed preparation, validation, primer, GC, worker CPU and GPU against the reference (`scripts/r01_metrics.py`); read those instead of extracting numbers by hand.

Pitfalls: new option keys must be added to the allowlist in `scripts/gpu_r01_prefetch.py` before freezing a protocol (the protocol freezes the source hash, so a missed key costs an iteration); new source files used by training belong in the `R01SourceWatch` list in `scripts/run_gpu_r01.py`; new track IDs need names in `describe()` in `scripts/report_gpu_r01_next.py`. Exact-parity kernels depend on the NVRTC/PyTorch build: rerun `scripts/check_gpu_row_tiles.py --exact` and `scripts/check_gpu_exact_group_norm.py` after toolkit, driver or PyTorch changes. Close other GPU/CPU-heavy apps before timing runs; background load shifts throughput by several percent.
