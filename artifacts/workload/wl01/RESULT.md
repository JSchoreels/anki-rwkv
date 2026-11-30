# WL01 result: SM-2 workload vs FSRS at equal memorized

**Status: full run on all 3,433 eligible users (3,433 users, 0 errors).** The 200-user pilot is superseded; its tables stay in [pilot_tables.md](pilot_tables.md).

Definitions, eligibility, model and bias mitigation: [design.md](design.md). Full tables: [tables.md](tables.md). Machine-readable summary: `summary.json`; per-user numbers: `per_user.jsonl.gz`.

## Answer in plain words

- **SM-2 users' workload.** Over their SM-2-era window (all answers before 2022-09-01), the average eligible user answered 94.5 cards per day (median 61.1), of which 52.5 were review-state answers (median 31.4), and spent 19.5 minutes per day (median 14.6, durations capped at 60 s per answer). The 3,433 users contribute 261.7M SM-2-era answers.
- **SM-2 users' memorized.** Their average memorized (sum of recall probability over introduced cards, averaged over days, from a per-user FSRS-6 fit) was 1,565 cards (median 755).
- **SM-2 true retention.** 87.7% of review-state answers were recalled (mean over users; median 90.0%). The per-user FSRS-6 fit predicts 87.6% on the same answers, and it is calibrated across interval lengths (within about 1% from 1 day to more than 180 days).
- **FSRS at the same memorized, compared with what SM-2 users actually did:** FSRS needs on average 15.9% fewer answers per day (ratio 0.841, 95% CI 0.831 to 0.852; median 0.818, 95% CI 0.813 to 0.822), 27.4% fewer review-state answers (ratio 0.726) and 15.0% fewer seconds (ratio 0.850). 90% of users would do less work. The desired retention FSRS needs is 0.84 on average (median 0.85). 651 of 3,433 users (19%) already have less memorized than FSRS gets at 0.70, the lowest DR Anki allows, so their ratio is an upper bound.
- **With the bias mitigation (V1: scheduler fitted on half of the cards, truth fitted on the other half and recalibrated):** almost the same, ratio 0.847 (95% CI 0.835 to 0.860), median 0.820, 89% of users with less work, 680 users at the 0.70 floor. The recalibration barely changes the truth (median coefficients close to identity), so this mitigation only removes parameter-estimation optimism, which is small here.
- **Replay check:** the default SM-2 rule run in the same simulator gives 4% more answers per day (median replay/actual 1.040), 8.5% more review-state answers and about 3% higher retention (90.4% vs 87.7%) than the users really had. The simulator does not reproduce reality exactly: the users' own SM-2 settings and habits (interval modifiers, late reviews, backlogs) were less conservative than the defaults.
- **FSRS against the simulated default SM-2 (both arms in the simulator, so simulator errors common to both cancel):** FSRS needs 9.1% fewer answers per day (ratio 0.909, 95% CI 0.905 to 0.913; median 0.934, 95% CI 0.932 to 0.937), 15.4% fewer review-state answers, at a DR of 0.90 on average (median 0.92); 84% of users do less work. V1 gives 0.912 (95% CI 0.907 to 0.916), median 0.938.
- **Equal workload instead:** at the SM-2 user's own answers per day, FSRS keeps 6.6% more cards memorized against the actual SM-2 (median +2.7%), and 0.9% more against the simulated SM-2. Memorized changes little with DR (it saturates near the number of cards), which is why a small memorized gap becomes a large workload gap.
- **One DR for everybody:** matching the average memorized of the population needs DR 0.76, where the average workload ratio is 0.71 (against the actual SM-2).
- **Change from the pilot:** none of the headline numbers moved notably. The ratio against actual SM-2 stayed at 0.841 (pilot 0.841), the V1 ratio at 0.847 (pilot 0.847), the ratio against the replay went from 0.918 to 0.909, and the average DR stayed near 0.84. The confidence intervals are about three times narrower.

## How to read the two numbers

The honest range for "same memorized, less work" is between the comparison with the simulated SM-2 (about 9% fewer answers, conservative: both arms use the same simulator and the same model) and the comparison with what SM-2 users actually did (about 16% fewer answers, the direct answer to the question, but it inherits the simulator's 3% higher retention and the model-based optimism of letting FSRS schedule with the model that also draws the outcomes).

## Main caveats

- The SM-2 label is by date only; some users may have used other schedulers or add-ons before 2022-09.
- Model-based optimism is reduced (cross-fit, recalibration, simulated-vs-simulated) but not removed: the truth is still an FSRS-6 shape fitted on SM-2-era intervals, and FSRS intervals outside that range are extrapolations. No structurally independent truth (for example the RWKV curve model) was used.
- The learning phase (learning steps, their answers and seconds) is kept as it was in both arms; seconds per review answer are per-user means and do not depend on the interval.
- Cards are assumed independent (no daily limits); a due card waits until the next day the user actually studied. At most 4,000 cards per user are simulated.
- Cards never answered after the cut-off by users with at least a year of later data are treated as deleted or suspended after their last SM-2 answer, in both arms.
- Memorized is flat in DR near the top, so the equal-memorized matching amplifies small memorized differences into large workload differences.
- The DR grid floor is 0.70 (Anki's minimum); users at the floor have ratios that are upper bounds. Rerun without the floor (grid down to 0.40, 727 users, added 11-30): against actual SM-2 the average ratio goes from 0.841 to 0.799 and the users with more work from 357 to 199; against the simulated SM-2 almost nothing changes (0.909 to 0.906). See [floor_result.md](floor_result.md).

## Second view: FSRS at the same retention as SM-2 (added 11-30)

Question from the user: equal memorized lets FSRS pick a lower retention at review time (about 0.84 against SM-2's
87.7%), so what if FSRS instead matched SM-2's retention? Here each user's FSRS desired retention is chosen so that
FSRS's simulated retention on review answers equals the reference retention (interpolated on the same per-user
desired-retention grid as the main result, `per_user.jsonl.gz`; users whose retention falls outside the grid's range
are left out).

| matched to | users | workload ratio FSRS / SM-2 [95% CI] (median) | memorized ratio [95% CI] (median) | users with less work | users with more memorized |
|---|---|---|---|---|---|
| actual retention (no mitigation) | 3,095 | 1.011 [1.002, 1.020] (0.966) | 1.052 [1.049, 1.056] (1.024) | 61% | 89% |
| actual retention (split-half mitigation) | 3,177 | 1.009 [0.996, 1.024] (0.957) | 1.051 [1.047, 1.055] (1.019) | 64% | 86% |
| simulated SM-2 replay retention (no mitigation) | 3,219 | 1.022 [1.018, 1.026] (1.013) | 1.012 [1.011, 1.012] (1.007) | 40% | 79% |
| simulated SM-2 replay retention (split-half mitigation) | 3,258 | 1.020 [1.014, 1.025] (1.015) | 1.011 [1.010, 1.012] (1.005) | 40% | 77% |

At the same retention FSRS does about the same amount of work (1% to 2% more on average) and memorizes 1% to 5% more.
The 9% to 16% saving of the main result therefore comes from FSRS spreading recall more evenly: at equal memorized
(the same cards, so the same average recall over time) it reviews each card near one target instead of keeping easy
cards near certain recall and letting hard ones drop, and that lets it review at a lower retention for the same
memorized total. Computed by `retention_match.py`.
