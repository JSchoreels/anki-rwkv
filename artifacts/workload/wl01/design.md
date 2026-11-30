# WL01 design: SM-2 workload vs FSRS at equal memorized

Study ID: WL01. Asked by the user on 2026-11-30: compute the average workload of people who used SM-2, their average memorized (sum of R), and the workload FSRS would need to reach the same memorized. CPU only; written before the full run.

## Data and the SM-2 era

- Source: the local `anki-revlogs-10k` (-id variant, show-time `review_time`), revlogs per user. There is no scheduler column, so the scheduler is inferred from the date, as agreed with the user.
- FSRS did not exist in any form before about September 2022 (the FSRS4Anki custom-scheduling add-on needed Anki 2.1.55, autumn 2022; built-in FSRS came with Anki 23.10, about 2023-11-01). The **SM-2 era** of a user is every answer with `review_time` before 2022-09-01 00:00 UTC (the time zone moves the cut by a few hours at most).
- Caveat: before that date some users may have used other schedulers (add-ons, or Anki's v3 scheduler, which is still SM-2-based). The label means "not FSRS", in practice SM-2.
- States (dataset builder: state = revlog type + 1, and 0 on the card's last learning start): 0 learning start, 1 learning, 2 review, 3 relearning, 4 filtered-deck answer with rescheduling. The builder already drops filtered-deck rows without rescheduling and manual reschedule rows (no answer), and keeps each card from its last learning start, so every card begins with a state-0 row. In the scan no SM-2-era row has state 5 or higher.
- Review-state answers = states 2 and 4. Learning phase of a card = its rows before its first review-state answer.

## Eligibility (scan over all 10,000 users, `scan_users.py`)

A user is eligible when the SM-2-era segment has: a window (first to last SM-2-era answer day) of at least 180 days; at least 1,000 review-state answers; at least 100 cards introduced; and answers on at least 30% of the window's days.

- Why: 180 days and 1,000 reviews make the workload and retention steady enough to measure and give the per-user FSRS fit enough data; the 30% study-day share drops users whose segment is mostly multi-month breaks (median share over all users is 28%), for whom "daily workload" has no steady meaning.
- Result: 8,728 users have SM-2-era answers (352.8M answers); 3,433 are eligible (261.7M SM-2-era answers, median 33k answers, median 4,142 cards, median window 517 days).

## Measures (per user, over the SM-2-era window)

- **Window**: day 0 = first SM-2-era answer day; last day = last SM-2-era answer day (days are the dataset's Anki days). n_days = window length in calendar days.
- **Workload**: answers per calendar day (all states); review-state answers per day; seconds per day = sum of `duration` capped at 60 s per answer, divided by n_days (reported as minutes per day).
- **True retention**: share of review-state answers that are not Again.
- **Memorized**: the mean over days of the sum over alive introduced cards of R(card, day), R from the memory model at the end of that day (t = day minus the card's last answer day, using the stability after that answer; a card answered that day counts with R = 1). It is averaged over every 5th day of the window (5 is coprime with 7, so weekdays rotate); both arms use the same days.
- **Alive cards**: a card counts from its learning start. When the user still has at least 365 days of data after the cut-off and the card is never answered again after the cut-off, the card was most likely deleted or suspended: it retires the day after its last SM-2-era answer (in both arms: no review after that day, no memorized after that day). Otherwise it stays alive to the end of the window.

## Memory model

- FSRS-6 (21 parameters), formulas and parameter bounds of py-fsrs 6.3.4 (the reference implementation, installed with the user's OK under `pylibs/fsrs`; same as fsrs-rs `model_v6.rs`). FSRS-6 is used instead of FSRS-7 because the simulation is day-level and FSRS-6 is the version the reference package implements; FSRS-7's extra short-term machinery adds nothing at day granularity.
- The replay and simulation are vectorised numpy; the fit is a vectorised torch full-batch Adam (learning rate 0.1, cosine, 150 steps, from the default parameters, clamped to the bounds). `check_vs_pyfsrs.py` shows the numpy replay equals py-fsrs `Scheduler.review_card` to 1e-15 on real histories, and the fit reached a lower in-sample LogLoss than py-fsrs `Optimizer` on 200-card samples of two users (0.440 vs 0.459 and 0.292 vs 0.298; `check_pyfsrs.json`).
- Fit data: every SM-2-era answer, including same-day answers (short-term update); the loss uses answers at least one day after the previous one; card histories are truncated to 32 answers and at most 6,000 random cards per fit (fitting only; the replay uses everything).

## Counterfactual simulation

Same cards, same learning phases (the actual learning-phase answers, their count and their seconds are kept as they were: learning steps are not the scheduler's choice), same graduation day, same study days (a due card waits until the next day the user actually studied), same retirement days, no daily limits (so cards are independent and a random subset of at most 4,000 cards per user is simulated; the actual SM-2 numbers used in the ratios are computed on the same subset).

After graduation each review: t = days since the last answer, recall drawn with the truth model's probability; a pass gets Hard/Good/Easy with the user's own SM-2-era review-state frequencies; a lapse adds the user's mean number of relearning answers per lapse (state 3 answers / review lapses) to the workload and one same-day Good update to the memory state (when that mean is above 0.5). Seconds: the user's mean capped duration of a review pass, a review lapse and a relearning answer.

- **FSRS arms**: interval = round(S / factor * (DR^(-1/w20) - 1)), at least 1 day, from the scheduler's own memory state, for DR in {0.70, 0.75, 0.80, 0.83, 0.86, 0.88, 0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99}. No fuzz.
- **SM-2 replay arm**: Anki v2 default rule (starting ease 2.5; graduating interval 1 day, 4 days after Easy; Again: ease -0.2, new interval 1 day; Hard: max(ivl+1, (ivl + delay/4) * 1.2), ease -0.15; Good: max(hard+1, (ivl + delay/2) * ease); Easy: max(good+1, (ivl + delay) * ease * 1.3), ease +0.15; ease floor 1.3).
- **Matching**: per user, memorized(DR) is forced monotone and interpolated to find DR* where FSRS memorized equals the SM-2 user's actual memorized; FSRS workload at DR* is interpolated from the grid. Workload ratio = FSRS / SM-2 (all answers, review-state answers, seconds). Users whose SM-2 memorized is outside the FSRS grid range are kept at the grid end and counted. Reverse view: the DR where FSRS answers per day equal the SM-2 user's, and the memorized ratio there.
- **Population**: mean and median over users of the ratios, with 95% bootstrap CIs over users (2,000 resamples), plus percentiles and the share of users below 1. Also one DR for everybody (where the mean over users of memorized FSRS/SM-2 equals 1).

## Main bias and its mitigation

Using the same model to schedule FSRS and to draw outcomes favours FSRS ("model-based optimism"): the scheduler knows the true forgetting curve exactly, so it hits its target retention, while SM-2's actual numbers come from reality. Reported:

- **V0 in-model**: scheduler = truth = FSRS-6 fit on all of the user's SM-2-era answers (the optimistic number).
- **V1 cross-fit + recalibrated truth** (mitigation a): cards are split at random into halves A and B; the scheduler uses the FSRS-6 fit on half A only, the truth is the FSRS-6 fit on half B followed by a per-user logistic recalibration z = a + b logit(R) + c log(1 + t) fitted on half B's actual outcomes. The scheduler therefore neither knows the truth's parameters nor its systematic interval-dependent miscalibration. SM-2's actual memorized is re-measured with this truth.
- **Replay check** (mitigation b): the default SM-2 rule in the same simulator against the users' actual workload, retention and memorized; if they do not match, the simulator's numbers are not trusted as they stand.
- **Simulated vs simulated**: the FSRS/SM-2 ratio is also reported against the SM-2 replay (both arms under the same truth), which cancels simulator errors common to both arms.

What the mitigations do not remove: the truth is still an FSRS-6 shape fitted to SM-2-era intervals, so FSRS intervals outside that range (much longer or shorter than SM-2 used) are extrapolations; the RWKV curve model would be a structurally independent truth but has no practical CPU scorer for millions of simulated sequential answers (the GPU is busy and not used).

## DR grid floor

The grid starts at 0.70, the lowest desired retention Anki allows. Users whose SM-2 memorized is below what FSRS reaches at 0.70 are kept at 0.70, so their workload ratio is an upper bound (FSRS could be even cheaper only by going below what Anki permits).

## Pilot (200 random eligible users, seed 11301) and run size

The pilot took 16.7 s of one CPU thread per user (3,345 s in total, 8 single-thread processes, about 7 minutes). It showed no errors, a calibrated fit (predicted 87.2% vs actual 87.1% retention on review answers) and a replay that runs about 5% more answers and about 3% higher retention than the users really had (default SM-2 settings are more conservative than what these users ran). The full run (3,433 users, the 200 pilot users reused unchanged) needs about 2 hours on 8 single-thread processes. Pilot tables: `pilot_tables.md`.

## Outputs

- `scan_users.py` (eligibility inventory), `wl01.py` (per-user fits, actual metrics, simulations; one JSON per user, resumable, aggregate numbers only), `aggregate.py` (matching, bootstrap, tables), `check_vs_pyfsrs.py` (reference check).
- Committed: code, `design.md`, `RESULT.md`, `tables.md`, `summary.json`, per-user JSON files of benchmark users (aggregate per-user numbers and fitted parameters, no raw rows). Committed as well: `scan.csv` (per-user SM-2-era counts for all 10,000 users) and `eligible.txt`. Not committed: `work/` (per-user JSON while running, logs); the final run is packed into `per_user.jsonl.gz`.
