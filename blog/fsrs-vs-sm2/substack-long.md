# Why FSRS has a lower workload than SM-2

I replayed the pre-FSRS review histories of 3,433 Anki users through both schedulers. For the same number of cards remembered, FSRS has a 9% to 16% lower workload, and not by accepting more forgetting: it stops over-reviewing easy cards and spends that time on hard ones.

## Two capitals

Two new cards, learned the same day. "What is the capital of France?" You know it at once and press Easy. "What is the capital of Burkina Faso?" You fail it twice before Ouagadougou sticks.

Anki's old scheduler, SM-2, treats them almost alike: each interval is the previous one times the card's ease (250% by default), and ease only drops when you forget. Paris comes back after 4 days, then 10, 25, 62 and so on, about 6 times in the first year, each time when you would still recall it about 95% of the time. Ouagadougou fades much faster but its intervals grow almost as fast, so you meet it at about 86% recall and forget it almost twice a year.

FSRS estimates how likely you are to recall each card on each day and brings it back when that falls to your target (90% here): Paris about 4 times in the year, Ouagadougou about 15 times, each close to 90%.

![Capital of France: chance of remembering over one year, SM-2 vs FSRS](png/france.png)
*An easy card: SM-2 reviews it at about 95% recall, FSRS at its 90% target, with fewer reviews.*

![Capital of Burkina Faso: chance of remembering over one year, SM-2 vs FSRS](png/burkina.png)
*A hard card: SM-2 lets recall drop to about 87%, FSRS reviews it a bit more often to stay near 90%.*

How to read the two capital charts: Each line is the predicted chance of remembering that one card over a year, in one typical simulated year; each jump up is a review. Time is stretched at the start (square-root scale) so the first weeks stay readable. The hard card's first review, for both schedulers, comes the day after a hard first day (Again, Again, Good, Good), when the card is still barely learned: about 72%. Coloured dash-dot lines: average chance of remembering at the moment of review in that year (the shared day-1 review left out). Model: FSRS-6 with the median parameters of the 3,433 users. Averages over 20,000 simulated years: Paris 6.4 reviews with SM-2, 4.4 with FSRS; Ouagadougou 12.3 and 14.7.

The pair has about the same total workload (18.7 reviews against 19.1), but with FSRS it is a little better remembered over the year (95.0% average recall against 94.3%). That is the whole story in small: FSRS moves workload from cards you know well to cards you don't.

## What I measured

The data is a public research dataset with the full review histories of 10,000 Anki users. FSRS did not exist before autumn 2022, so reviews before September 2022 count as SM-2 history; 3,433 users have at least six months and 1,000 reviews of it. On average they answered 94.5 cards a day (median 61), studied 19.5 minutes a day and passed 87.7% of their reviews.

To compare work you also need a measure of knowledge. I use **memorized**: the chance that you would recall each card if asked today, added up over all your cards. A thousand cards at 90% count as 900. The average user had 1,565 cards memorized.

Those chances come from an FSRS-6 model fitted to each user's own history (87.6% predicted pass rate, 87.7% actual). I then replayed the same cards on the same study days with SM-2's default rules and with FSRS, drawing "remembered" or "forgotten" from that model.

## Two fair comparisons

**Same memorized.** Pick each user's FSRS desired retention so they end with the same memorized total as under SM-2. FSRS then needs **9% fewer answers** than SM-2 replayed in the same simulator, and **16% fewer** than what users actually did; 84% to 90% of users do less work, at a desired retention of about 0.84 to 0.90.

![Share of users by workload change with FSRS at the same memorized](png/ratio_hist.png)
*Share of the 3,433 users by workload change with FSRS at the same number of cards memorized; triangles mark the averages.*

**Who is in the orange zone?** Against what users actually did, 357 users (10%) would do more work with FSRS. Most of them forgot a lot under SM-2: their real retention was around 75%, against 90% for the median user. To memorize as little as they did, FSRS would have to go below Anki's 70% minimum desired retention, so at 70% it does a bit more work but keeps far more in memory (a median 22% more cards memorized for the 225 of them at that minimum). Without Anki's 70% minimum, most of those 225 users (160) would need less work too: the orange zone would shrink from 357 to 199 users, and the average saving against real behaviour would grow from 16% to 20%. The chart keeps Anki's real setting. Against SM-2 in the simulator, the minimum hardly matters (9% either way).

![Share of users by real SM-2 retention, split into less and more work with FSRS](png/retention_hist.png)
*Share of users by real SM-2 retention; orange = more work with FSRS than they actually did (with Anki's 70% minimum; without it, 23% instead of 67% below 70%).*

**Same retention.** Maybe FSRS just lets you forget more? So I also set FSRS to SM-2's pass rate at review. Then the work is about the same (1% to 2% more) and memorized is 1% to 5% higher.

So the saving is not "lower retention". At equal memorized the average recall over time is the same, since it is the same cards adding up to the same total. What changes is *where* the recall sits.

### Easy cards less, hard cards about the same

Grouping cards by FSRS's difficulty estimate, at equal memorized (against SM-2 in the simulator):

![Reviews per card per year by difficulty, SM-2 vs FSRS](png/bins.png)
*Reviews per card per year by difficulty at the same total memorized, against SM-2 in the simulator.*

| Cards | Reviews per card per year, SM-2 → FSRS | Average recall, SM-2 → FSRS |
|---|---|---|
| Easy | 7.9 → 5.4 | 96.7% → 95.7% |
| Medium | 9.3 → 7.6 | 95.4% → 94.9% |
| Hard | 12.8 → 12.5 | 91.6% → 92.5% |
| All | 10.4 → 9.0 | 94.1% → 94.1% |

Easy cards lose about a third of their reviews, medium cards a fifth. Hard cards keep about as many, better timed, so their recall goes up and they take 60% of the workload instead of 55%. Against the users' real histories the pattern is the same, with larger gaps.

## SM-2's hidden desired retention

SM-2 has no target retention, but you can measure the one it ends up with: run each user's fitted model over their real SM-2 history and average the recall chance at each review. That gives about **95% for easy cards, 90% for medium and 82% for hard ones**. It is not an artefact of mixing users: within a user, easy cards are reviewed at about 9% higher recall than hard ones (median), for 97% of users.

Now the reverse: give FSRS those targets, a desired retention that depends on difficulty, and simulate again. It reproduces SM-2's memorized total (within 0.4%) with 7% fewer answers. With targets by difficulty and card maturity, memorized is again equal and answers are 4% fewer; 62% of users land within 5% of their SM-2 workload. So FSRS can imitate SM-2 closely. The reverse is impossible: SM-2 has no estimate of recall, so it cannot aim at any target.

## The real strength: describing memory

The lower workload is a consequence. FSRS's main strength is that it estimates, for every card at every moment, how likely you are to remember it. That allows policies SM-2 cannot express: a target per card or per deck, an imitation of SM-2 if you like how it feels, and an honest "how much do I know right now" overview.

## What about RWKV?

I use [RWKV models in my Anki fork](https://github.com/JSchoreels/anki-rwkv): neural networks trained on the review histories of thousands of users. **This study did not measure workload with RWKV scheduling.** RWKV-Curve also schedules toward a desired retention, so I expect savings against SM-2 in the same range, but that is an expectation, not a result (an earlier, smaller simulation gave mixed results; see the details below). Measuring it is future work. What RWKV measurably does better is describing memory:

- **More accurate predictions:** on users it was not trained on, the small RWKV-Instant model has a log loss 13.6% lower than FSRS-7 fitted to each user.
- **Better at ranking your easy and hard cards:** within-user AUC 0.83 against 0.74.
- **It adapts within a session:** what happened earlier in the session lowers the instant log loss by a further 0.5% to 0.6%.
- **Two views of each card:** RWKV-Instant predicts your answer when the card is shown; RWKV-Curve predicts its whole forgetting curve, which drives scheduling and gives a point-in-time "how much should I know right now" view.

## Caveats

- **SM-2 by date.** The dataset has no scheduler column; some pre-September-2022 users may have used add-ons or custom settings.
- **FSRS-6 is the judge.** The same kind of model schedules FSRS and decides what is remembered, which favours FSRS. Fitting scheduler and judge on different halves of the cards changed little (16% became 15%), but no structurally different judge was used.
- **Extrapolation.** FSRS sometimes uses intervals outside anything in the user's SM-2 history.
- **The 0.70 floor.** 19% of users would need a desired retention below Anki's minimum of 0.70; for them the saving shown is a lower bound. Rerunning them with targets down to 0.40 raises the average saving against real behaviour from 16% to 20% and leaves the simulated comparison at 9%. The model's predictions for these users are well calibrated at low recall on their SM-2 answers (74.4% predicted, 74.1% actual), but such low targets use intervals longer than most of their SM-2 intervals, so those numbers rely more on extrapolation.
- **Simulation is not reality.** Replayed SM-2 gives 4% more answers and about 3% higher retention than the real users had, hence two numbers: 9% against the simulated SM-2, 16% against real behaviour.

## For the curious: methods and extra numbers

### Data and eligibility

anki-revlogs-10k (one row per answer, with show-time review timestamps). SM-2 era: answers before 2022-09-01 UTC. Eligible users: at least 180 days between first and last SM-2-era answer, at least 1,000 review answers, at least 100 cards, and answers on at least 30% of days. 3,433 of 8,728 users with SM-2-era data qualify (261.7M answers).

### Model and simulator

FSRS-6 (21 parameters, the py-fsrs 6.3.4 formulas) fitted per user on all SM-2-era answers. Calibration across interval lengths is within about 1% (for example 85.1% predicted vs 84.0% actual at 1 to 2 days, 83.9% vs 84.6% beyond 180 days). The simulator keeps each card's real learning steps, graduation day, the user's real study days and the user's own Hard/Good/Easy shares; no daily limits; at most 4,000 cards per user. SM-2 replay: Anki's default rules (ease 250%, -20% per lapse, floor 130%, lapse interval 1 day). FSRS: interval from stability and desired retention, no fuzz. Memorized is averaged over every 5th day.

### Main result (mean over users, 95% bootstrap CI)

| Comparison | FSRS ÷ SM-2 answers per day | Users with less work | FSRS desired retention |
|---|---|---|---|
| Same memorized, vs simulated SM-2 | 0.909 [0.905, 0.913] | 84% | 0.90 |
| Same memorized, vs real users | 0.841 [0.831, 0.852] | 90% | 0.84 |
| Same memorized, vs real users, split-half judge | 0.847 [0.835, 0.860] | 89% | 0.84 |

| Same retention as | Workload ratio | Memorized ratio |
|---|---|---|
| Real users (3,095 users) | 1.011 [1.002, 1.020] | 1.052 [1.049, 1.056] |
| Simulated SM-2 (3,219 users) | 1.022 [1.018, 1.026] | 1.012 [1.011, 1.012] |

Users whose SM-2 memorized lies outside what FSRS reaches between 0.70 and 0.99 are kept at the end of that range (651 below 0.70 against the real histories). In the same-retention view, users outside the range are left out.

### Difficulty groups against the real histories

Easy: D below 4, medium: 4 to 7, hard: 7 and above (FSRS-6 difficulty runs from 1 to 10). Reviews are grouped by the card's difficulty just before the review, card-days by its current difficulty; pooled over users. Against the real SM-2 histories (2,522 users matched inside the 0.70 to 0.99 range; FSRS at 0.86 on average, 0.80 of their answers):

| Cards | Reviews per card per year | Average recall | Recall at review |
|---|---|---|---|
| Easy | 7.3 → 4.0 | 95.9% → 94.5% | 95.0% → 90.2% |
| Medium | 9.0 → 5.5 | 93.9% → 93.2% | 91.7% → 87.7% |
| Hard | 11.8 → 9.3 | 89.2% → 91.1% | 85.1% → 84.1% |

The table in the main text is the same analysis against SM-2 replayed in the simulator (2,915 users matched, FSRS at 0.90 on average, 0.92 of the answers).

### SM-2's hidden desired retention by difficulty (real histories)

| Difficulty | 1–2 | 2–3 | 3–4 | 4–5 | 5–6 | 6–7 | 7–8 | 8–9 | 9–10 |
|---|---|---|---|---|---|---|---|---|---|
| Recall at review | 95.7% | 92.7% | 91.8% | 92.2% | 90.5% | 89.0% | 87.2% | 83.7% | 80.5% |

Mean recall chance at review-state answers at least one day after the previous answer, 59.3M reviews on the simulated cards. Within users (1,965 users with at least 200 easy and 200 hard reviews): easy minus hard, median 9.3%, positive for 97%.

### FSRS imitating SM-2 (against SM-2 replayed in the simulator, all 3,433 users)

| Policy | Answers ratio | Memorized ratio | Users within 5% of SM-2's answers |
|---|---|---|---|
| FSRS, one target, same memorized | 0.909 [0.905, 0.913] | 1 (matched) | – |
| FSRS, target by difficulty | 0.933 [0.929, 0.936] | 1.004 [1.003, 1.004] | 37% |
| FSRS, target by difficulty and stability | 0.956 [0.953, 0.959] | 1.005 [1.004, 1.005] | 62% |

Targets are each user's own mean recall at review per group, taken from that user's simulated SM-2 run (9 difficulty bins, times 6 stability bins: under 3 days, 3–10, 10–30, 30–100, 100–365, over 365). Sparse groups are pulled toward the user's average. Using targets from the real history instead (difficulty only) gives 0.928 of the real answers with 5.2% more memorized, because the simulator itself drifts from real behaviour.

### The two capitals

Median FSRS-6 parameters of the 3,433 fits. Paris: first answer Easy (difficulty 1.0, stability 13.3 days). Ouagadougou: Again, Again, Good, Good on day one (difficulty 8.7, stability 0.14 days). Later recalled reviews are answered Good; a lapse adds one relearning step. SM-2: Anki defaults (graduating interval 1 day, easy interval 4 days). FSRS: desired retention 0.90, no fuzz. 20,000 simulated years each:

| Card | Reviews per year | Lapses per year | Average recall | Recall at review |
|---|---|---|---|---|
| Paris, SM-2 | 6.4 | 0.34 | 97.2% | 95.0% |
| Paris, FSRS | 4.4 | 0.45 | 95.2% | 90.1% |
| Ouagadougou, SM-2 | 12.3 | 1.74 | 91.5% | 84.4% |
| Ouagadougou, FSRS | 14.7 | 1.71 | 94.8% | 88.3% |

Ouagadougou's FSRS recall at review stays below 90% early on because intervals cannot be shorter than one day. Paris is forgotten slightly more often under FSRS (0.45 vs 0.34 lapses a year): that is the price of the lower workload.

### RWKV numbers

From this project's evaluations on held-out users, with FSRS-7 fitted per user on the same earlier reviews (5 time-ordered folds): small RWKV-Instant model log loss 0.28122 vs 0.32562, within-user AUC 0.8278 vs 0.7372. Session inputs: -0.5% to -0.6% instant log loss for each of the small models against matched controls.

### The earlier RWKV workload simulation

117 users, 60 simulated days, a different simulator with daily re-syncing to the real review stream: scheduling directly on RWKV's instant prediction cost 14.5% ± 7.4% more minutes per memorized card than FSRS-7 at the same retention; a variant that lowers the target for slow-answering cards was 6.3% ± 3.7% cheaper at the same memorized cards on days 30 to 59, but not over the full 60 days.

Code and numbers: folder artifacts/workload/wl01 on branch wl01 of the anki-rwkv repository (wl01.py, aggregate.py, retention_match.py, blog_policy.py, blog_cards.py, blog_numbers.json).
