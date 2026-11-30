# WL01 result: SM-2 workload vs FSRS at equal memorized

**Status: PILOT numbers (200 random eligible users). The full run on all 3,433 eligible users is running; this file is to be refreshed from `tables.md` when it ends (see `HANDOFF.md`).**

Definitions, eligibility, model and bias mitigation: [design.md](design.md). Full pilot tables: [pilot_tables.md](pilot_tables.md).

## Answer in plain words (pilot)

- **SM-2 users' workload.** Over their SM-2-era window (all answers before 2022-09-01), the average eligible user answered 98.9 cards per day (median 66.2), of which 54.3 were review-state answers (median 35.8), and spent 19.2 minutes per day (median 13.3, durations capped at 60 s per answer).
- **SM-2 users' memorized.** Their average memorized (sum of recall probability over introduced cards, averaged over days, from a per-user FSRS-6 fit) was 1,534 cards (median 773).
- **SM-2 true retention.** 87.1% of review-state answers were recalled (mean over users; median 89.7%). The per-user FSRS-6 fit predicts 87.2% on the same answers, and it is calibrated across interval lengths (1 day to more than 180 days).
- **FSRS at the same memorized, compared with what SM-2 users actually did:** FSRS needs on average 15.9% fewer answers per day (ratio 0.841, 95% CI 0.813 to 0.870; median 0.829, 95% CI 0.808 to 0.845), 27.6% fewer review-state answers (ratio 0.724) and 14.9% fewer seconds (ratio 0.851). 90% of users would do less work. The desired retention FSRS needs is 0.84 on average (median 0.85); 39 of 200 users already have less memorized than FSRS gets at 0.70, the lowest DR Anki allows, so their ratio is an upper bound.
- **With the bias mitigation (V1: scheduler fitted on half of the cards, truth fitted on the other half and recalibrated):** almost the same, ratio 0.847 (95% CI 0.819 to 0.876), median 0.825. The recalibration barely changes the truth (median coefficients close to identity), so this mitigation only removes parameter-estimation optimism, which is small here.
- **Replay check:** the default SM-2 rule run in the same simulator gives 5% more answers per day (median replay/actual 1.050), 10% more review-state answers and 3% higher retention (90.2% vs 87.1%) than the users really had. The simulator does not reproduce reality exactly: the users' own SM-2 settings and habits (interval modifiers, late reviews, backlogs) were less conservative than the defaults.
- **FSRS against the simulated default SM-2 (both arms in the simulator, so simulator errors common to both cancel):** FSRS needs 8.2% fewer answers per day (ratio 0.918, 95% CI 0.901 to 0.933; median 0.936), 14.2% fewer review-state answers, at a DR of 0.90 on average (median 0.92). V1 gives 0.925 (95% CI 0.910 to 0.940).
- **Equal workload instead:** at the SM-2 user's own answers per day, FSRS keeps 6.1% more cards memorized against the actual SM-2 (median +2.9%), and 0.8% more against the simulated SM-2. Memorized changes little with DR (it saturates near the number of cards), which is why a small memorized gap becomes a large workload gap.
- **One DR for everybody:** matching the average memorized of the population needs DR 0.77, where the average workload ratio is 0.73.

## How to read the two numbers

The honest range for "same memorized, less work" is between the comparison with the simulated SM-2 (about 6% to 8% fewer answers, conservative: both arms use the same simulator and the same model) and the comparison with what SM-2 users actually did (about 16% fewer answers, the direct answer to the question, but it inherits the simulator's 3% higher retention and the model-based optimism of letting FSRS schedule with the model that also draws the outcomes).

## Main caveats

- The SM-2 label is by date only; some users may have used other schedulers or add-ons before 2022-09.
- Model-based optimism is reduced (cross-fit, recalibration, simulated-vs-simulated) but not removed: the truth is still an FSRS-6 shape fitted on SM-2-era intervals, and FSRS intervals outside that range are extrapolations. No structurally independent truth (for example the RWKV curve model) was used.
- The learning phase (learning steps, their answers and seconds) is kept as it was in both arms; seconds per review answer are per-user means and do not depend on the interval.
- Cards are assumed independent (no daily limits); a due card waits until the next day the user actually studied.
- Cards never answered after the cut-off by users with at least a year of later data are treated as deleted or suspended after their last SM-2 answer, in both arms.
- Memorized is flat in DR near the top, so the equal-memorized matching amplifies small memorized differences into large workload differences.
