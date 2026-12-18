# Periodic queue refresh (SESSION-CADENCE)

## Completed comparison

Every 10 answers kept the most predictive gain of the three periodic schedules. Longer intervals produced fewer recalculations and larger typical jumps in the due count. Even the 10-answer interval kept only about half the improvement from refreshing after every answer.

The Small Instant (SM205) replay covered 19,380 known-card outcomes in the first 200 positions of 706 sessions from 14 public histories. Gain measures the share of the LogLoss reduction from opening only (0.347684) to every answer (0.325295). Intervals use 2,000 paired history resamples. The first-100 column covers only the 103 sessions reaching 100 answers.

| Refresh | LogLoss | Gain retained (95% interval) | First-100 gain | Median absolute jump | Mean absolute jump |
| --- | ---: | ---: | ---: | ---: | ---: |
| Every answer | 0.325295 | 100% | 100% | 1 | 3.41 |
| Every 10 | 0.336238 | 51.1% (39.0–68.7%) | 60.1% | 3 | 7.00 |
| Every 25 | 0.337993 | 43.3% (33.6–64.4%) | 47.7% | 4 | 8.64 |
| Every 50 | 0.340521 | 32.0% (24.8–49.2%) | 32.6% | 5 | 11.18 |
| Opening only | 0.347684 | 0% | 0% | — | — |

At 82%, jumps measure cards gained or lost per recalculation after removing answered cards from each of 25 fixed 128-card pools through answer 100. A zero change can hide swaps. These recorded answers cannot establish achieved retention or full-deck counts. The existing Advanced interval requires precomputation. Background behavior remains unverified. No defaults changed and no further scoring is scheduled.

## Receipt verification

The pilot exited successfully at 23:20:05 Brussels on December 18 after 279.8 seconds and released the CPU claim. The 14 contributing histories matched the earlier sample on 29,517 control keys, 19,380 primary outcomes and 25 opening pools. The verifier checked the output hashes and recorded 3,713 pool snapshots. Maximum absolute per-history LogLoss drift on reference forecasts was 0.00013843, within the 0.0002 limit.

At 82%, 12 of 128 shared snapshot rows differed from the earlier session-opening run despite matching pool sizes. The refreshed total differed in eight rows by up to four cards. The cause remains unresolved. All interval comparisons use controls from the same pass. Interpret small count differences cautiously.

## Protocol

The periodic Small pilot (002743-sessioncadence) started at 23:15:26 Brussels on December 18. The detached ticket holds only the heavy CPU lane. One attempt, one thread, 30 minutes including preparation, with a 1,780-second worker limit. Stop on failure or timeout. No retry or extension. No GPU, fitting, new cohort, app changes or private data.

The question is how much accuracy survives a refresh every 10, 25 or 50 answers, and how much the remaining due count changes at each refresh. Keep the existing [session-opening reference](../session-lock/HANDOFF.md) and its every-answer control. All recorded answers advance the model. The first choice affected by a refresh after N answers is choice N+1. For the 82% comparison remove answered cards first, then compare the same unreviewed candidates on both sides. The counts apply to fixed 128-card pools, not entire decks.

The local runbook is `artifacts/stable-due-count/session-cadence/cadence.py`, invoked from main with the absolute virtual environment interpreter, `-B`, the absolute runbook path and `run`. The design is in the same folder. The operator directory `artifacts/factory-page/codex/session-cadence/` holds `queue.log`, `queue.err`, `status.md` and the receipt verifier. After a successful queue exit and CPU release, verify `output/passed.json` under the runbook directory and the output hashes. Preserve the prior roster of 14 contributing slots, 29,517 control keys, 19,380 primary outcomes and 25 pools. Require per-history absolute LogLoss drift at most 0.0002 for the reference forecasts. Report any threshold drift separately.

The analysis owner handles the paired comparisons and jump distributions. Keep individual records local. No claim about full-deck workload, alternative answer trajectories, achieved retention or an app release.
