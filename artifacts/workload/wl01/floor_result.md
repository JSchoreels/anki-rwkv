# WL01 floor rerun: what changes without Anki's 0.70 minimum desired retention

727 users whose match was clamped at desired retention 0.70 in at least one of v0/v1 x actual/replay x equal-memorized/equal-workload were rerun with the desired-retention grid extended down to 0.40 (`WL01_DR_GRID`, `launch_floor.ps1`, users in `floor_users.txt`). Their new rows replace the old ones; the other 2,706 users are unchanged. Numbers from `floor_result.py`; machine-readable: `floor_result.json`; new rows: `floor_users_rows.jsonl.gz`.

## In plain words

- Against what SM-2 users actually did, 651 users were stuck at Anki's 0.70 minimum. Without it, FSRS would match their memorized at a desired retention of 0.59 (median); 93 of them would need even less than 0.40. Their workload ratio drops from 1.039 to 0.819 on average.
- Users with more work than under SM-2 (vs actual): 357 -> 199; share with less work 90% -> 94%; average ratio 0.841 -> 0.799, median 0.818 -> 0.802.
- Against the simulated SM-2, only 68 users were at the floor, so almost nothing changes (average 0.909 -> 0.906, less work 84% -> 85%).
- The FSRS-6 fits of the users matched below 0.70 are calibrated at low recall on the SM-2 answers they have (predicted 74.4% vs actual 74.1%; within 1.5% in every predicted-recall group, slightly optimistic between 50% and 70% predicted recall). But a desired retention of 0.40 to 0.70 schedules intervals longer than most of their SM-2 intervals, so those workload numbers rely on the fitted forgetting curve outside the range of their own data, and Anki does not allow such targets anyway. The blog keeps the Anki-floor numbers.

Note: the rerun draws new simulation outcomes, so the floor users' SM-2 replay and FSRS values also move a little where they were not at the floor (median absolute change of the replay answers per day shown below).

Median absolute change of the simulated SM-2 answers per day for the rerun users: 0.81%.

## 1. Floor users: desired retention found and workload ratio, at equal memorized

| Comparison | users at 0.70 before | DR after: mean / median | still below 0.40 | ratio before: mean / median | ratio after: mean / median | less work before / after |
|---|---|---|---|---|---|---|
| v0 vs actual SM-2 | 651 | 0.57 / 0.59 | 93 | 1.039 / 0.906 | 0.819 / 0.786 | 65% / 90% |
| v0 vs simulated SM-2 | 68 | 0.64 / 0.66 | 1 | 1.029 / 0.998 | 0.871 / 0.913 | 50% / 88% |
| v1 vs actual SM-2 | 680 | 0.56 / 0.58 | 125 | 1.028 / 0.894 | 0.803 / 0.782 | 67% / 89% |
| v1 vs simulated SM-2 | 94 | 0.55 / 0.61 | 35 | 0.807 / 0.879 | 0.679 / 0.779 | 72% / 93% |

Equal workload (FSRS at the SM-2 user's own answers per day): users whose match fell below the lowest grid point, before (0.70) / after (0.40): v0 vs actual SM-2 236 / 42; v0 vs simulated SM-2 37 / 2; v1 vs actual SM-2 236 / 45; v1 vs simulated SM-2 28 / 1.

## 2-3. All users: more-work zone, averages, medians, histogram

| Comparison | users with more work before / after | share with less work before / after | mean ratio before / after | median ratio before / after |
|---|---|---|---|---|
| v0 vs actual SM-2 | 357 / 199 | 89.6% / 94.2% | 0.841 / 0.799 | 0.818 / 0.802 |
| v0 vs simulated SM-2 | 542 / 513 | 84.2% / 85.1% | 0.909 / 0.906 | 0.934 / 0.933 |
| v1 vs actual SM-2 | 382 / 227 | 88.9% / 93.4% | 0.847 / 0.802 | 0.820 / 0.805 |
| v1 vs simulated SM-2 | 652 / 620 | 81.0% / 81.9% | 0.912 / 0.908 | 0.938 / 0.937 |

Histogram of the blog chart (share of users per workload-change bin, v0), before -> after:

| Bin | ≥40% less | 30–40% less | 20–30% less | 10–20% less | 0–10% less | 0–10% more | ≥10% more |
|---|---|---|---|---|---|---|---|
| vs simulated SM-2 | 2.7% -> 2.7% | 3.6% -> 3.8% | 8.0% -> 8.2% | 22.1% -> 22.2% | 47.8% -> 48.2% | 13.7% -> 13.5% | 2.0% -> 1.4% |
| vs actual SM-2 | 6.9% -> 8.0% | 13.3% -> 15.0% | 24.5% -> 26.6% | 28.5% -> 29.3% | 16.4% -> 15.4% | 4.7% -> 3.7% | 5.7% -> 2.1% |

Equal workload: mean memorized ratio FSRS / SM-2 before -> after: v0 vs actual SM-2 1.066 -> 1.054; v0 vs simulated SM-2 1.009 -> 1.008; v1 vs actual SM-2 1.062 -> 1.050; v1 vs simulated SM-2 1.008 -> 1.008.

### More-work users (the orange zone of the blog histogram), v0

| Comparison | more work before | of them at 0.70 | of those, still more work without the floor | other more-work users still more work | more work after | median real SM-2 retention of more-work users before / after | users < 80% real retention with more work before / after | users >= 80% with more work before / after |
|---|---|---|---|---|---|---|---|---|
| vs actual SM-2 | 357 | 225 | 65 | 132 | 199 | 75.1% / 86.3% | 36% / 11% | 5% / 5% |
| vs simulated SM-2 | 542 | 34 | 7 | 486 | 513 | 89.2% / 90.0% | 21% / 15% | 15% / 15% |

Real SM-2 retention = retention on review answers of the simulated card subset (`v0.actual.retention`). At the floor, FSRS at 0.70 memorizes a median 22% more than these users did under SM-2 (vs actual).

## 4. Calibration of the users matched below 0.70 (v0 vs actual SM-2)

647 users. FSRS-6 predicted retention on their SM-2 review answers: mean 74.4%; actual: 74.1%.

| Days since previous answer | Answers | Predicted recall | Actual recall |
|---|---|---|---|
| 1-2 | 8,310,827 | 76.1% | 74.5% |
| 3-7 | 7,515,443 | 78.5% | 79.1% |
| 8-21 | 5,114,499 | 76.8% | 77.1% |
| 22-60 | 3,338,688 | 72.5% | 72.1% |
| 61-180 | 2,030,970 | 66.8% | 66.2% |
| 181+ | 995,433 | 57.6% | 57.7% |

Same answers grouped by the predicted recall of each user's interval bin (grouping on the prediction, not the outcome):

| Predicted recall of the cell | Answers | Predicted | Actual |
|---|---|---|---|
| 0–50% | 1,309,832 | 35.5% | 34.9% |
| 50–60% | 1,530,071 | 55.7% | 54.3% |
| 60–70% | 5,096,846 | 66.2% | 64.8% |
| 70–80% | 8,751,068 | 75.3% | 75.2% |
| 80–90% | 7,631,603 | 84.5% | 84.6% |
| 90–100% | 2,986,440 | 92.9% | 93.1% |

Share of these users' review answers in cells with predicted recall below 60%: 10.4%.

## 5. Runtime

6 single-thread CPU shards, 2026-11-30T18:35:47 to 2026-11-30T19:03:58 (28 minutes wall), 2.8 CPU hours in total, 13.7 s per user on average.

