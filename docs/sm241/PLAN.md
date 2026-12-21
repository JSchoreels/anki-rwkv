# Reviews saved at equal knowledge (SM241)

**Offline research plan · 21 December 2026.** How many answers and minutes could a learner save over 90 days while remembering as much of the same material? Estimate the effect of replacing the current scheduler, then report the comparison with FSRS-7 separately. A negative result is useful. If a candidate predicts better but saves no work, the existing scheduler can stay.

This plan assigns no participants, changes no schedules, collects no new data and sends no questions to users. All hypothetical answers and memory checks happen inside the simulator. No application changes, live experiments, donor files or private collections. No compute allocation, validation expansion or release follows from planning.

## Work in dependency order

| Milestone | Requires | Deliverable and decision |
| --- | --- | --- |
| Historical baseline (SM241-ARCHIVE) | Saved November artifacts | Recover the cost and review curves and their denominators. Identify which comparisons the saved records actually support. |
| Evidence and forecasting (SM241-REPLAY) | Approved public split, event keys and model lineage | Compare predictions on identical recorded events. Document missing outcomes, timestamp ambiguity and gaps in coverage. |
| Simulator controls (SM241-ENGINE) | Archived engine inventory | Demonstrate identical starts, read-only memory checks, isolated future histories and correct counters on invented decks. |
| Learner calibration (SM241-LEARNERS) | Replay and engine controls | Test each simulated learner against observations and measure drift. Decide which learners support a comparison. |
| Policy comparison (SM241-PILOT) | Calibrated learners and verified scheduler implementations | Compare the existing scheduler with FSRS-7 and one candidate on development histories. Stop if the methods cannot distinguish savings from deferral. |
| Robustness and report (SM241-REPORT) | Successful pilot and a frozen comparison | Repeat across assumptions and report uncertainty, exclusions and disagreement. Publish observed and simulated findings separately. |

Begin with the archive. The engine controls can proceed while the data checks are pending. Keep each candidate independent so one missing checkpoint cannot stall the references. Record elapsed cost and memory on the small fixture before sizing a pilot. The current session studies and Tiny lapse benchmark keep their order. These proposed steps have no tickets or reserve credit.

## 1. Recover what we already measured

- Inventory the [November simulator (SM41)](https://github.com/JSchoreels/anki-rwkv/blob/f76e6f7f988b1c64b4499cf88ceb78a396ecb8d9/artifacts/small-model/sm41/DESIGN.md), [policy comparison (SM41d)](https://github.com/JSchoreels/anki-rwkv/blob/f76e6f7f988b1c64b4499cf88ceb78a396ecb8d9/artifacts/small-model/sm41/policy-result.md), [observed answer-time check (SM41r)](https://github.com/JSchoreels/anki-rwkv/blob/f76e6f7f988b1c64b4499cf88ceb78a396ecb8d9/artifacts/small-model/sm41/realcheck-result.md) and [matching code](https://github.com/JSchoreels/anki-rwkv/blob/f76e6f7f988b1c64b4499cf88ceb78a396ecb8d9/scripts/sm41_frontier.py). Pin the relevant versions and separate the original screen from its confirmation.
- Reproduce the historical selection effect first. The time-aware rule appeared to save 22.6% in minutes per memorised card at equal success on scheduled reviews. Matching the amount remembered gave 6.3% lower minutes on days 30–59 and 1.8% higher minutes over all 60 days, with uncertainty spanning zero for that full period. These figures describe simulated time. Neither percentage measures reviews saved.
- If the saved rows contain counts, compare total answers and minutes at common end-of-run knowledge using the original 60-day populations, horizons and seeds. Publish the overlap and exclusions. Mark missing counters unavailable. Never convert time savings into review counts. Historical results cannot establish performance of current checkpoints or a 90-day effect.

## 2. Establish what the logs can tell us

Use a chronological prefix per history for the opening state, initial parameters, past cadence, new-card intake and any user-specific fitting. Freeze model, version, settings, clocks, permitted split and event IDs before scoring. Keep development, calibration and evaluation roles distinct. Respect the [existing split and checkpoint limitations](../session-selector/COMPARISONS.md#development-split-feasibility-session-split-map). Preserve the sealed test set. Until eligible histories and lineage exist, limit work to saved aggregates and invented fixtures. Explicitly label any later known-user analysis.

On identical recorded events, score forecasts at the previous answer and actual question time separately. Use only inputs available at each decision. Keep live Instant and Curve losses separate. Report LogLoss, calibration and within-history ranking, including hard cards, long gaps, late-session reviews and timing sensitivity. Use a past-only definition of difficulty. Compare simulated duration distributions, failure rates, relearning, spacing and session lengths against the observed data. Flag censored durations and overlapping clocks.

Use [fixed pools and the existing refresh comparison](../session-cadence/HANDOFF.md) to measure which cards change after 25, 50, 100 and 200 answers. Report set overlap, changed first card, rank movement, count jumps and empty queues reopening without answers. State the pool sizes and omit unsupported horizons. A logged answer is evidence only for the card and time actually observed. Once policies diverge, leave missing outcomes unknown in replay. The [next-card control](../session-selector/HANDOFF.md#evidence-for-the-next-card-choice-session-choice-support) illustrates why the direction can reverse.

## 3. Simulate the same workload fairly

**Policies.** First pin the exact current fork default and a prefix-fitted FSRS-7 reference. Start with Small. Compare the session-aware Small model (SM205) and, when supported, the Small session variants (SM238), Tiny session variants (SM239) and Tiny lapse variants (SM240). Treat pilot weights as research candidates. Require each policy to define both eligibility and order using only its own past. Attach the same interval and Curve logic when isolating a change to Instant. Keep exact app behavior and experimental rules separate. An unavailable scheduler stays out of that comparison.

**First pilot.** Use the exact fork default, FSRS-7 and session-aware Small (SM205) first. Reuse the historical 80%, 85% and 90% target grid plus 82% and the pinned default where supported. Start with four paired seeds to estimate simulation noise. Increase precision only after checking costs, common coverage and variation across seeds. If a candidate cannot make decisions without future inputs, restrict it to the prediction comparison. A second comparison can vary how often the same policy refreshes. Include the session opening, every answer and every 10, 25 or 50 answers. Separate frozen membership from frozen ordering. Compare churn at 82% with sensitivity at 80% and 85%. Carry forward legitimate timer expirations. Report a pure reorder as such if it leaves workload unchanged.

**Simulated learners.** Apply every policy to each learner independently. Propose a fitted FSRS memory model, a separately trained recurrent learner with documented exposure, and a simpler empirical model of recall by previous difficulty and delay. A scheduler must never be its own sole judge. Mark shared-family results, repeat with each family excluded and keep disagreements visible. Fit grade, duration and lapse recovery from past information, with a sensitivity run using fixed grade costs. Reject a learner that fails predeclared calibration or drift limits. Set these limits using development evidence before comparing policies. If independent learners cannot support a conclusion, report that limitation.

**Paired 90-day runs.** Use the same initial cards, siblings, starting days, planned introductions, available study windows and paired random draws across strategies. Generate opportunities from the prefix. Let each scheduler determine how many reviews it uses. Count first presentations, reviews, retries and relearning, including failures. Each policy evolves on its own simulated answers and durations. Never import later recorded answers or hidden states to correct a diverging policy. Keep any resynchronised diagnostic separate. Key random draws to the history, seed, card and exposure index so one skipped card cannot shift unrelated draws.

**Controls.** Identical policies with identical randomness must give zero differences. Reordering simulation runs must preserve results. On an invented deck where neglected cards decay, a policy that hides hard cards must lose credit at the common memory checks. Verify that asking the simulator about a card does not update state, advance clocks or consume future review randomness. Check long runs against the recorded-policy replay before interpreting savings. Include steady, improving and declining learners, missed days, caps and slow cards.

## 4. Count savings at comparable knowledge

1. On days 7, 30, 60 and 90, at a common time, ask each simulated learner for the probability of recalling every card introduced by that date. Use the same preassigned card set across policies, including deferred and overdue cards. Credit a skipped introduction with no learned knowledge. No card is actually shown. Sum the probabilities for expected cards remembered and divide by the common card count for the recall percentage. Report difficult cards separately. Also check average knowledge across the study and a delayed check after a common seven-day break to expose last-minute cramming or deferral.
2. Use the current fork at its pinned setting as the primary knowledge reference. For each policy, vary its target on development histories to trace work versus knowledge. Prespecify the candidate setting before any independent comparison. Interpolate only inside a supported common range for descriptive curves. Never extrapolate, cherry-pick a different target per evaluation user or equate matching target settings with matching knowledge. If there is no overlap, report the comparison as unavailable.
3. At matched day-90 knowledge, calculate **reviews saved = reference answers − candidate answers**. Divide by reference answers for the percentage. Repeat separately for minutes. Report answers and minutes saved per learner per day, totals, typical learner and fraction helped. Average repeated seeds and starting days within person first. Use a ratio of totals for relative savings. Report the same-work comparison as additional expected cards remembered at equal minutes.
4. Report earlier knowledge, post-break recall, hard-card recall, skipped introductions, pending workload, worst days and extra state or latency alongside the headline. A policy that leaves a larger backlog or loses hard cards requires an explicit trade-off decision. Show actual success on scheduled reviews separately to expose selection effects.
5. Freeze the primary comparison, tolerances for knowledge loss, minimum worthwhile savings, calibration and drift limits, sample size, seeds and compute cap before a real run. Use paired 95% intervals by resampling people with all their starts and seeds together. Recompute matching in every resample and disclose unsupported draws. Correct for multiple primary comparisons or label secondary contrasts exploratory. Report uncertainty across learner models separately from sampling uncertainty.

## What the Factory should report

| Evidence | User-facing answer |
| --- | --- |
| Observed reviews | Which model predicted recorded outcomes better, and on how many histories? |
| Fixed-pool replay | Did selection or ranking change, and how much did the count move? |
| Simulation at comparable knowledge | How many reviews and minutes could be saved per day, with what uncertainty and under which learner assumptions? |
| Simulation at equal minutes | How many more cards might be remembered, and which groups lost ground? |

A credible candidate must preserve knowledge within the frozen tolerances and show a useful workload reduction across independent plausible learners. Otherwise report no clear advantage, an explicit trade-off or insufficient evidence. No offline estimate establishes the savings a real person would achieve.
