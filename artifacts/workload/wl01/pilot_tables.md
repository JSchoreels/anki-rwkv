Users: 200 (errors 0); SM-2-era answers: 14,258,864; review-state answers: 8,405,652.

### SM-2 era, actual (whole collection, per-user values; mean [95% CI] and median)

| Measure | Mean | 95% CI of mean | Median | P10 | P90 |
|---|---|---|---|---|---|
| Answers per day (all) | 98.9 | 85.3 to 112.8 | 66.2 | 18.7 | 199.3 |
| Review-state answers per day | 54.3 | 46.0 to 64.0 | 35.8 | 10.3 | 115.4 |
| Minutes per day (60 s cap) | 19.2 | 16.9 to 21.5 | 13.3 | 4.1 | 46.0 |
| True retention (review state) | 87.1 | 85.6 to 88.6 | 89.7 | 77.2 | 97.4 |
| Memorized (cards, FSRS-6 fit) | 1534 | 1224 to 1880 | 773 | 193 | 3350 |
| Cards introduced | 8028 | 6569 to 9634 | 4361 | 1326 | 17666 |
| Window length (days) | 808 | 700 to 926 | 460 | 222 | 1820 |
| Share of days studied (%) | 56.3 | 53.5 to 59.6 | 50.3 | 34.2 | 92.1 |

FSRS-6 predicted mean retention on the same review-state answers: mean 87.2% vs actual 87.1%.

### Calibration of the per-user FSRS-6 fit on SM-2-era answers (all users pooled, t >= 1 day)

| Days since previous answer | Answers | Predicted recall | Actual recall |
|---|---|---|---|
| 1-2 | 2,214,645 | 84.0% | 82.8% |
| 3-7 | 2,475,692 | 88.1% | 89.1% |
| 8-21 | 2,080,880 | 89.6% | 90.0% |
| 22-60 | 1,349,451 | 88.8% | 88.6% |
| 61-180 | 759,910 | 86.8% | 86.6% |
| 181+ | 379,221 | 86.7% | 87.6% |

Recalibration on half B (V1 truth): LogLoss 0.3078 -> 0.3060 (mean over users); median coefficients a=-0.009, b=0.989, c=0.015.

### V0 in-model (scheduler = truth = FSRS-6 fit on all SM-2-era answers)

Replay check: the default SM-2 rule run in the simulator on the same cards, learning phases, study days and retirement days, outcomes drawn from the truth model, against what the SM-2 users actually did (simulated card subset).

| Measure | Actual (mean) | Replay (mean) | Median of replay/actual | P10 to P90 of replay/actual |
|---|---|---|---|---|
| Answers per day | 53.7 | 56.9 | 1.050 | 0.897 to 1.337 |
| Review-state answers per day | 29.6 | 33.1 | 1.105 | 0.872 to 1.747 |
| Minutes per day | 11.3 | 12.0 | 1.044 | 0.891 to 1.323 |
| Retention (%) | 87.1 | 90.2 | 1.018 | 0.995 to 1.096 |
| Memorized (cards) | 727.2 | 760.4 | 1.023 | 1.000 to 1.152 |

**FSRS (simulated) vs SM-2 actual, at equal memorized** (users matched inside the DR grid 0.70-0.99: 152; SM-2 memorized below FSRS at DR 0.70: 39; above FSRS at DR 0.99: 9; all users kept, out-of-grid users at the grid end)

| Workload ratio FSRS / SM-2 | Mean | 95% CI | Median | 95% CI | P10 | P25 | P75 | P90 | Users with ratio < 1 |
|---|---|---|---|---|---|---|---|---|---|
| All answers per day | 0.841 | 0.813 to 0.870 | 0.829 | 0.808 to 0.845 | 0.657 | 0.728 | 0.905 | 0.998 | 90% |
| Review-state answers per day | 0.724 | 0.663 to 0.795 | 0.679 | 0.630 to 0.728 | 0.355 | 0.483 | 0.825 | 0.966 | 90% |
| Seconds per day (60 s cap) | 0.851 | 0.824 to 0.881 | 0.837 | 0.815 to 0.856 | 0.675 | 0.741 | 0.918 | 1.006 | 90% |

DR needed by FSRS: mean 0.839, median 0.847, P10 0.700, P90 0.963. FSRS true retention there: mean 82.2%. FSRS workload there (simulated subset, mean per user): 45.1 answers/day, 21.2 review-state answers/day, 9.5 min/day.
Aggregate ratio (sum over users of FSRS workload / sum of SM-2 workload, all answers): 0.839.
Reverse view, equal workload (all answers per day): memorized ratio FSRS / SM-2 mean 1.061 (95% CI 1.049 to 1.076), median 1.029 (95% CI 1.022 to 1.040); users inside the grid 177.


**FSRS (simulated) vs SM-2 replay (both simulated), at equal memorized** (users matched inside the DR grid 0.70-0.99: 188; SM-2 memorized below FSRS at DR 0.70: 2; above FSRS at DR 0.99: 10; all users kept, out-of-grid users at the grid end)

| Workload ratio FSRS / SM-2 | Mean | 95% CI | Median | 95% CI | P10 | P25 | P75 | P90 | Users with ratio < 1 |
|---|---|---|---|---|---|---|---|---|---|
| All answers per day | 0.918 | 0.901 to 0.933 | 0.936 | 0.930 to 0.949 | 0.787 | 0.882 | 0.978 | 1.006 | 88% |
| Review-state answers per day | 0.858 | 0.834 to 0.881 | 0.890 | 0.870 to 0.906 | 0.644 | 0.779 | 0.952 | 1.022 | 87% |
| Seconds per day (60 s cap) | 0.922 | 0.906 to 0.937 | 0.940 | 0.933 to 0.951 | 0.789 | 0.892 | 0.981 | 1.007 | 87% |

DR needed by FSRS: mean 0.904, median 0.919, P10 0.807, P90 0.977. FSRS true retention there: mean 88.3%. FSRS workload there (simulated subset, mean per user): 52.6 answers/day, 28.7 review-state answers/day, 11.1 min/day.
Aggregate ratio (sum over users of FSRS workload / sum of SM-2 workload, all answers): 0.925.
Reverse view, equal workload (all answers per day): memorized ratio FSRS / SM-2 mean 1.008 (95% CI 1.006 to 1.010), median 1.004 (95% CI 1.003 to 1.005); users inside the grid 184.

One DR for everybody: the DR at which the mean over users of memorized FSRS/SM-2 equals 1 is 0.771 (in); mean workload ratio there 0.731.

### V1 cross-fit (scheduler = FSRS-6 fit on card half A; truth = FSRS-6 fit on half B + logistic recalibration)

Replay check: the default SM-2 rule run in the simulator on the same cards, learning phases, study days and retirement days, outcomes drawn from the truth model, against what the SM-2 users actually did (simulated card subset).

| Measure | Actual (mean) | Replay (mean) | Median of replay/actual | P10 to P90 of replay/actual |
|---|---|---|---|---|
| Answers per day | 53.7 | 57.2 | 1.047 | 0.901 to 1.379 |
| Review-state answers per day | 29.6 | 33.3 | 1.098 | 0.868 to 1.771 |
| Minutes per day | 11.3 | 12.0 | 1.042 | 0.898 to 1.367 |
| Retention (%) | 87.1 | 90.0 | 1.014 | 0.997 to 1.088 |
| Memorized (cards) | 728.2 | 761.4 | 1.017 | 1.000 to 1.165 |

**FSRS (simulated) vs SM-2 actual, at equal memorized** (users matched inside the DR grid 0.70-0.99: 153; SM-2 memorized below FSRS at DR 0.70: 39; above FSRS at DR 0.99: 8; all users kept, out-of-grid users at the grid end)

| Workload ratio FSRS / SM-2 | Mean | 95% CI | Median | 95% CI | P10 | P25 | P75 | P90 | Users with ratio < 1 |
|---|---|---|---|---|---|---|---|---|---|
| All answers per day | 0.847 | 0.819 to 0.876 | 0.825 | 0.807 to 0.851 | 0.644 | 0.722 | 0.894 | 1.034 | 88% |
| Review-state answers per day | 0.735 | 0.672 to 0.808 | 0.672 | 0.627 to 0.732 | 0.399 | 0.484 | 0.823 | 1.019 | 89% |
| Seconds per day (60 s cap) | 0.856 | 0.829 to 0.883 | 0.841 | 0.819 to 0.858 | 0.677 | 0.742 | 0.900 | 1.033 | 88% |

DR needed by FSRS: mean 0.840, median 0.851, P10 0.700, P90 0.964. FSRS true retention there: mean 82.6%. FSRS workload there (simulated subset, mean per user): 45.2 answers/day, 21.3 review-state answers/day, 9.5 min/day.
Aggregate ratio (sum over users of FSRS workload / sum of SM-2 workload, all answers): 0.841.
Reverse view, equal workload (all answers per day): memorized ratio FSRS / SM-2 mean 1.056 (95% CI 1.044 to 1.071), median 1.026 (95% CI 1.019 to 1.034); users inside the grid 177.


**FSRS (simulated) vs SM-2 replay (both simulated), at equal memorized** (users matched inside the DR grid 0.70-0.99: 187; SM-2 memorized below FSRS at DR 0.70: 3; above FSRS at DR 0.99: 10; all users kept, out-of-grid users at the grid end)

| Workload ratio FSRS / SM-2 | Mean | 95% CI | Median | 95% CI | P10 | P25 | P75 | P90 | Users with ratio < 1 |
|---|---|---|---|---|---|---|---|---|---|
| All answers per day | 0.925 | 0.910 to 0.940 | 0.944 | 0.932 to 0.953 | 0.799 | 0.891 | 0.984 | 1.017 | 84% |
| Review-state answers per day | 0.871 | 0.845 to 0.896 | 0.893 | 0.878 to 0.908 | 0.686 | 0.810 | 0.967 | 1.030 | 86% |
| Seconds per day (60 s cap) | 0.929 | 0.914 to 0.944 | 0.950 | 0.935 to 0.955 | 0.804 | 0.896 | 0.986 | 1.019 | 83% |

DR needed by FSRS: mean 0.904, median 0.917, P10 0.816, P90 0.978. FSRS true retention there: mean 88.4%. FSRS workload there (simulated subset, mean per user): 53.5 answers/day, 29.4 review-state answers/day, 11.3 min/day.
Aggregate ratio (sum over users of FSRS workload / sum of SM-2 workload, all answers): 0.935.
Reverse view, equal workload (all answers per day): memorized ratio FSRS / SM-2 mean 1.007 (95% CI 1.005 to 1.010), median 1.004 (95% CI 1.003 to 1.005); users inside the grid 185.

One DR for everybody: the DR at which the mean over users of memorized FSRS/SM-2 equals 1 is 0.770 (in); mean workload ratio there 0.729.

