# Session-opening freeze (SESSION-LOCK)

## What changed when scores stayed fixed

**Refresh the recall estimate after each answer.** Holding the opening estimate for the whole session increased LogLoss by 6.88% relative to refreshing after answers (paired 95% interval +2.75% to +12.36%, 2,000 history resamples). Thirteen of 14 histories favored refreshing. The opening proxy was the first recorded show after a break of at least 30 minutes. Actual deck opening times were unavailable.

The pilot used session-aware Small Instant (SM205) with six-bit state. Of 32 public histories, 14 had archived control keys within the first 5,000 answers. The comparison covered 19,380 first presentations of known cards in the first 200 positions of 706 sessions. The observed recall rate was 83.04%.

| Forecast | Mean predicted recall | LogLoss | Brier score |
| --- | ---: | ---: | ---: |
| Fixed at opening | 80.83% | 0.347715 | 0.108426 |
| Refreshed after answers | 83.76% | 0.325319 | 0.101236 |
| At question time | 83.10% | 0.321623 | 0.100196 |

Across 103 sessions reaching 100 answers, freezing increased LogLoss over those first 100 answers by 9.47% (95% interval +3.91% to +15.69%). The separate test of whether forgotten cards received lower recall estimates than remembered cards was inconclusive for long sessions. Ranking accuracy on recorded cards does not settle which card to present next.

### Remaining due cards at 82%

Each of 25 sessions supplied a fixed pool of 128 recently seen cards. After removing answered cards on both sides, the frozen list could only shrink. Refreshed counts could rise or fall.

| Answers | Mean due with opening scores | Mean due after refresh | Median absolute difference |
| ---: | ---: | ---: | ---: |
| 0 | 32.32 | 32.32 | 0 |
| 1 | 31.96 | 29.88 | 4 |
| 10 | 28.56 | 23.64 | 6 |
| 50 | 23.92 | 26.16 | 6 |
| 100 | 22.12 | 24.72 | 6 |

After 100 answers, eight pools differed by at least ten cards. Refreshing increased the count in 16 pools, decreased it in seven and left two unchanged. The mean signed difference was +2.60 cards (paired 95% interval −8.23 to +11.85). Only three pools reached 200 answers. These results describe the recorded paths and sampled pools. They cannot establish full-deck counts, outcomes under different choices or achieved retention. No release or policy change follows.

## Verification

**Completed December 18 at 21:26:46 Brussels.** The single ticket exited successfully in 98.9 seconds and released the CPU claim. All 14 output digests and the pinned inputs matched. Across the 29,517 control events, the largest absolute per-history LogLoss differences from the six-bit reference were 0.00006336 at question time and 0.00008215 at the answer boundary. Both passed the 0.0002 limit. These differences measure reference agreement. Do not rerun.

The public CPU pilot (002739-sessionlock) started on December 18 at 21:25:08 Brussels under a single heavy CPU claim. The budget was one attempt, one thread and 30 minutes including setup. No retry, training, GPU use or wider validation.

The first show after a break of at least 30 minutes stands in for session opening. Compare predictions frozen at that point with predictions after each answer and at the recorded show. Use only previously seen cards and the first 5,000 answers including warm-up in the first paired block of matched six-bit Small (SM231). The current Small model (SM205) uses the same six-bit state. Compare the remaining original pool with a refreshed pool at 82% after removing answered cards. These recorded sequences cannot establish how users would respond to a different queue.

The local runbook and design are under `artifacts/stable-due-count/session-lock/`. The queued command uses the main checkout's virtual environment with `-B` and the absolute path to `pilot.py run`. The operator directory `artifacts/factory-page/codex/session-lock/` holds the launch pins, `status.md`, `queue.log` and `queue.err`. Keep the local arrays private.

Require one clean exit, the release of the CPU claim and a matching `output/passed.json` under the runbook directory. Check the script, protocol, checkpoint, reference scorer and output hashes. Within the 32-history block, require 14 covered histories and 29,517 control keys, with both live and last-answer LogLoss within 0.0002 of the archived values for each history. These checks cover the reference predictions. Report the eligible opening subset separately. The analysis owner handles the aggregate comparison after verification.
