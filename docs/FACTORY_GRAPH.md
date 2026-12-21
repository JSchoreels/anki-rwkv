# Factory job graph

An explicit `superseded_by` mapping can resolve a historical failed attempt in the milestone display after its replacement in the same milestone finishes successfully. The original task, receipt and failure stay visible. This rule changes neither the queue nor any launch prerequisite.

[Job graph](https://jschoreels.github.io/anki-rwkv/factory.html#jobs) shows current and earlier work on one graph. Choose **Milestones** for decisions and deliverables or **Tasks** for individual jobs and recorded results. Each view offers **Open only**, **Last 24 hours**, **Last 7 days** (the default), **Last 30 days** and **All time**. Open work remains visible in every dated window. Filter by objective, model size and status, or search for a name or ID. For records with no timestamp, the graph uses the Brussels calendar date if available. Undated results appear under **All time**. Use the backlog for longer-term ideas. Every backlog item marked next needs a graph task with the same ID or an explicit ref. Split training, receipt checks, scoring and interpretation when they have separate dependencies or stop conditions.

**Expand** uses the whole browser window. The toolbar retains both views, time and other filters, zoom controls and **Fit graph**. The inspector starts closed in the expanded view. Select a card or choose **Inspector** to open it. It contains report links, timing and documented dependencies. **View tasks** drills into a milestone and **Explore branch** displays its connected work across dates. **Back** restores the prior filters, selection, zoom and graph position. The URL carries the current view, filters, selection, branch and zoom so the view can be reopened. Use **Close** or Escape to return to the page.

The hierarchy is initiative → milestone → task. The operator plan defines current membership. Maintain additional historical groupings in [graphMapping.ts](../factory-ui/src/graphMapping.ts) using documented experiments and checks. Group related checks under their shared outcome. The **Unassigned historical work** browsing group opens remaining records as individual tasks without claiming that the group is a milestone. The assigned and unassigned counts cover the full archive across all time windows.

Each task groups exact matching IDs. The inspector keeps each report and completed job separate, including repeated runs. Entries without IDs remain separate. The original 15–19 October 2026 entries specify dates only. Current milestones and jobs retain their live status.

Arrows trace registered prerequisites or [documented inputs](../factory-ui/src/historyEntries.ts) used by a later study. Select a card to read each link's reason. Add a historical edge only when the target protocol or report identifies the input explicitly. ID order, shared prefixes and timing cannot establish a dependency. The graph draws links between visible endpoints. Selecting a hidden dependency opens its documented branch. Historical links are for browsing only and have no scheduling effect.

## What belongs on the graph

Factory Log chooses milestones from results and the roadmap. A milestone answers a research question or delivers something independently useful. Record that decision or deliverable in `action`. Keep setup, receipt verification, intermediate proofs and routine checks under the same milestone even if they have their own reservations. For example, training and scoring checks belong to Causal Small (SM232). Small fallback readiness (SM230-STATE) is a separate decision about using Prior Small (SM113) alongside Current Small (SM205). Its build and timing steps lead to the fallback review (STATE-DECIDE).

Update the [milestone registry](../scripts/factory_milestones.json) with each plan change. Use existing research or backlog IDs, a short title, one goal such as training speed, size reduction or data quality, explicit model sizes and any related models or experiments with their names and IDs. Use an empty size list for dataset work. A follow-up can reference earlier evidence without producing a new checkpoint. Record a public `outcome` when closing a milestone. Done means every step finished. The outcome records whether the tested idea passed.

The [projection](../scripts/factory_milestones.py) assigns each task exactly once and derives dependencies and final steps from the actual edges. Cross-milestone arrows indicate a dependency between steps. A milestone can have other independent work. Its status follows active or available steps first and traces blocked steps to their upstream causes. The scheduler always works on the individual jobs. Missing or invalid membership or cycles in the grouped graph raise the existing `missing-milestone` alert. The page falls back to individual jobs so work remains visible; the new review details identify the missing assignment, and the task scheduler still permits otherwise eligible work.

## Rolling reserve and automatic dispatch

The [program registry](../scripts/factory_programs.json) extends the same dependency graph. Each automatic GPU task names a reviewed local packet by SHA-256. The [first studies](FACTORY_LIVE_RESERVE.md) use public training inputs only. The operator is responsible for scope, scientific value, eligibility of data and previously registered stops. A free GPU never grants a new permission.

Aim for **24 hours of useful unstarted GPU work** and three independent CPU milestones. Count realistic estimates after checking dependencies, permits, expiry, failures and quiet windows. Exclude active, claimed, queued, gated and expired jobs. The early warning and below-floor indicators measure distance to the planning target. They confer no obligation to fill the queue.

1. Freeze a unique work ID and output directory. Under the ignored operator directory `artifacts/factory-page/codex/approved/<ID>/`, review the exact bytes of `run.py` and `protocol.md`. Bind their hashes, task identity, authority, resource claims, expiry, estimate and evidence in `approval.json`. Set the task's `dispatch` to the digest of that file. Keep the corresponding plan, milestone, backlog and training handoff current. Never repurpose a started ID.
2. Factory Log runs one independent hidden `scripts/factory_watchdog.py serve <absolute Codex CLI path>` with the project interpreter. Check for an existing process first. Verify `status`, the local pulse and the plan, then enable new submissions with the private `automatic-dispatch` marker. Keep the completion watcher and hourly fallback. The watchdog wakes on coordination changes and checks locally at least every 30 seconds in normal operation. It sends exceptional conditions only to Factory Log. A missed acknowledgment gets one delayed retry. The hourly audit flags an overdue watchdog after 150 seconds.
3. Use `take` for operator work. Automatic tasks bypass manual pickup. The dispatcher rechecks rank inside the graph transaction, persists intent, reserves one real FIFO ticket and binds it before launch. The child verifies ownership, claims, hashes and start conditions and runs in a bounded Windows job. It writes exclusive start and completion evidence. Inspect any interrupted submission against the original ticket, claims, receipt and work ID. Never resubmit ambiguous work. A failure holds related arms while independent studies remain eligible.
4. Inspect `scripts/factory_watchdog.py status` for open incident numbers and assigned `refills`. Use `ack <numbers>` to accept responsibility, then reconcile live state. Acknowledgment neither resolves the shortage nor changes a ticket. Recheck actual coverage at every start and finish. Verify successful outputs before admitting scoring. A completed training job confers no release authority.

Under [measurement first (D-1221-06)](decisions/DECISIONS-full.md#d-1221-06---measure-trained-arms-first-you), Factory Log prioritizes scoring trained models over adding training. Review new evidence or changed eligibility, prepare useful prerequisites and record the reason and restart condition if none qualifies. Allow a smaller reserve or idle GPU. An unchanged warning alone requires no fresh ranking or synthetic work.

The watchdog persists the owner, shortfall, opening time and next review in its local database. If the warning persists, it renews the GPU assignment after two hours and the CPU assignment after six hours. A new incident number protects against delayed acknowledgments. The existing hourly audit and completion hooks remain active. A failed read or pause cannot certify recovery. These reminders go only to Factory Log. A refill never overrides a pause, failed study, expired approval, missing budget or quality requirement.

Removing `automatic-dispatch` stops new submissions. The `watchdog-off` marker stops this service. The existing `events-off` disables dispatch and notifications. Use `PAUSE` for an emergency stop of automatic training, or a packet's `STOP` for that run only. Preserve all receipts. For a restart, inspect the queue and claims and check for a surviving watcher before starting one instance. Run `.venv/Scripts/python.exe -B scripts/check_factory_dispatch.py` for isolated admission, interruption, alert and Windows queue tests.

## Status and time

- **Blocked** means the factory needs something external, such as a new authorized dataset. Set `hold` to the public reason, `owner` to the outside party and `resume_when` to the evidence that will allow work to continue. The inspector shows the owner and condition.
- **On hold** means Jonathan has a specific decision to make now. Only set `user_action` alongside a `hold` that states the requirement. The request appears after prerequisites finish. Keep future approval conditions in the requirement until they become actionable.
- **Waiting** covers unfinished prerequisites, pauses, quiet windows and operator review. Links point to the original cause of a wait, including through multiple levels. **Waiting for CPU** or **Waiting for GPU** indicates a reserved resource. **Queued** requires a real waiting ticket. **Ready** means available to take. **Assigned** means the operator has claimed the work.
- CPU assignment and finish times come from operator records. GPU queue, start and finish times come from the matching ticket. The page shows Brussels time. A milestone starts at its first recorded step and ends when all final steps have finish records.
- Supply `eta_at` as an ISO timestamp with an offset only for a supported estimate. A running ticket's expected duration may supply an estimate if it is below the job cap. Ignore elapsed estimates, leases and caps. Only the last remaining step can supply a milestone ETA.

## Scheduling

Factory Log is the sole executor. The [scheduler](../scripts/factory_dag.py) validates unique task IDs and exact queue bindings, rejects missing prerequisites and cycles, then walks the topological order. Each task requires every parent. A held or failed branch cannot elevate the priority of its prerequisites. A reverse pass passes the most urgent viable downstream priority to its prerequisites and calculates the longest remaining path in minutes. Among ready tasks the smallest effective priority wins. Ties use the longest path, the task's own priority and finally its stable ID. A task waiting for an occupied lane, pause, quiet window or unsatisfied dependency is ineligible. A ready CPU task can proceed alongside training.

The CPU lane is for one light operator task. Heavy CPU work must still use the real resource queue and requires a separately reviewed plan. The GPU lane admits one dispatch reservation. Only the existing queue can run a GPU command. A graph claim conveys ownership, never new permissions. Respect the project's quiet windows, exploration limits, data rules, timing exclusions and experiment caps. Review the real queue and active protocol before every launch. The public action text is descriptive and is never executed as a command.

## Resolving factory prerequisites

At each status audit, check what the factory can resolve within its existing authority, including independent preparation for work that still needs outside approval. Take the highest-ranked eligible work on each free lane. Preserve separate approval and resource gates.

For work the factory can do, put `factory_work` on the dependent step in the [task registry](../scripts/factory_tasks.json). Give the work a verifiable outcome and a public title. Use an action string for a short definition, or an object like this one.

```json
{
  "factory_work": {
    "id": "RUNNER-CHECK",
    "title": "Verify the matched runner",
    "action": "Run both paths on synthetic inputs and compare calls and output digests.",
    "minutes": 30
  }
}
```

The [prerequisite builder](../scripts/factory_prerequisites.py) inserts a CPU step before the dependent, inherits its original prerequisites, priority and milestone, then validates the resulting graph. Each audit and operator transition reconciles these steps under the same database lock. The first write records a single creation event. `view` previews the same graph without writing. Repeated checks and restarts reuse the ID and evidence. Keep registered definitions stable. For successive outcomes use an ordered array of work objects, each with a distinct ID. Append new steps in order so completed work keeps its receipts. Generated tasks belong to the operator database and must stay out of the manual milestone member lists.

If work remains subject to consent or a decision after preparation, keep its separate typed gate on the dependent. The gate appears once all prerequisites finish. Without a gate, successful prerequisite evidence returns the dependent to the normal eligibility checks. A legacy hold without a classification triggers one resolution task. It stays closed until the operator explicitly clears or classifies the original condition. A `classify` alert flags a missing decision about that condition. Never infer permission from a note.

## Operating the graph

Run the following from the main checkout through the project Python interpreter. The local database lives in the operator directory alongside the handoff. Initialize it once on a new installation. If an existing database disappears, reconcile the queue and saved work before recovery.

```powershell
.venv/Scripts/python.exe -B scripts/factory_tasks.py init
.venv/Scripts/python.exe -B scripts/factory_tasks.py audit
.venv/Scripts/python.exe -B scripts/factory_tasks.py view
.venv/Scripts/python.exe -B scripts/factory_tasks.py take
```

- When the status gate flags unclaimed work, take it and start it in the same wake. Each transition returns the next reservation if an eligible task exists. Check other free lanes too. The graph enforces one live reservation per lane. Never wait for the hourly check to progress a list of short tasks.
- For a CPU task use `finish KEY --token TOKEN --detail "verified evidence reference"` only after completing the stated action. For a GPU task check queue and protocol, submit once and use `attach KEY --token TOKEN --detail EXACT-TICKET`. A clean queue exit unlocks receipt review. An explicit successful review gates scoring. Neither an exit nor a claim is a quality decision.
- For an internal obstacle during execution use `block KEY --token TOKEN --detail "private description of obstacle"`. This revokes the reservation and creates a CPU prerequisite. Use `--factory-work` with a public JSON definition for a specific deliverable. A nested obstacle requires an explicit new ID. Recover private details with `claims`. Complete the prerequisite with evidence. The scheduler reconsiders the original work automatically.
- For an external dependency, add `--owner "Data provider" --resume-when "Authorized snapshot available"` to the block command. For a current decision use `--user-action "Approve the specified comparison"` instead. These fields are public. Use `resume KEY --detail "resolution"` only after verifying the external condition or decision. For gates declared directly in the registry, update the registry with the resolution. Re-rank after each verdict or stop. Refresh the registered fallback before it runs out. When nothing is eligible, record the reason and restart condition in the local idle log. No idle polling or repeated audits.
- Before taking the last independent fallback, inspect the next decision and the other lane. Split a blocked task only where a prerequisite has its own verifiable output. Keep mutually exclusive branches on hold until the result and review select one. A `review-backlog` alert while a timed job runs calls for checking useful light work against the roadmap. Leave the alert visible if every remaining path needs evidence, resources or permission. Record the restart condition and resume on the next existing event.
- Use `claims` locally to recover a reservation after a restart. A lease is valid for the specified minutes. Use `renew KEY --token TOKEN --detail "evidence of progress"` after verifying ownership and progress. Never replay a launch on timeout. A stale claim holds its lane until reconciled with the actual worker. Inspect missing, stale or failed tickets before recovery. Record a replacement attempt as a new task after authorization and explicitly rewire pending successors. Keep historical evidence.
- Keep the task ID, prerequisites, action and lane of claimed or completed work immutable. Reprioritization is supported. Preserve unresolved entries. Remove completed branches from the active plan together with their edges when archiving. Add new work to the JSON plan using the existing schema, a unique ID, descriptive title, public completion criteria, priority, lane, minutes and prerequisites. An explicit hold describes the outside requirement. A pre-existing ticket or documented completed prerequisite may seed a migration. Verify with `view` before committing a plan. The plan is public. Keep personal data, local paths and raw commands out of it.

## Audit and recovery

The [operator CLI](../scripts/factory_tasks.py) uses a local SQLite database. A write transaction locks before reading assignments and covers validation, advancement, successor selection, private evidence and an event record with the plan digest. A failure rolls back the transition. A second writer sees the committed state. Queue binding checks the exact ticket and its creation time. The queue remains independently locked. A crash between submission and binding produces an unlinked ticket for reconciliation. The GPU stays occupied. No launch occurs on the dashboard or in an audit.

The scheduled and completion gate imports `audit_flag()` after the pause check. Append any returned flags to the gate result before allowing an OK return. The detailed status reader calls `transact("audit")` and the tracked idle checker uses the same audit. Preserve both hooks on a supervisor rebuild. Each audit records active assignments, the first available job and alerts for each free lane, expired leases, missing queue receipts, failed jobs, missing planned work or an exhausted graph. Audit failures require inspection. A lease is evidence of ownership. Validate actual progress before renewal.

The audit also returns advisory `reviews` for missing or duplicate milestone assignments, missing prerequisite endpoints, isolated tasks within a multi-task milestone, and a single setup or check described without a decision, deliverable or outcome. Review each flag against its evidence. Independent jobs and genuine single-task milestones are valid. No duration threshold is used, and these advisory findings do not reserve work or prevent eligible jobs from running. The existing scheduler validation still rejects invalid task dependencies and cycles.

The page publisher projects the graph from the same scheduling function without reserving jobs. Only public milestone and task fields, recorded times, abbreviated tickets, states and alert codes go to Pages. An unavailable graph has an explicit fallback. The page reflects the latest published material change. Lease tokens, private notes and raw ticket records stay local.

Run `.venv/Scripts/python.exe -B scripts/check_factory_tasks.py` for isolated scheduler, race and restart tests. In `factory-ui` run `npm test`, `npm run build` and `npm run test:browser`.
