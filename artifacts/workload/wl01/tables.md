Users: 3433 (errors 0); SM-2-era answers: 261,669,646; review-state answers: 158,694,393.

### SM-2 era, actual (whole collection, per-user values; mean [95% CI] and median)

| Measure | Mean | 95% CI of mean | Median | P10 | P90 |
|---|---|---|---|---|---|
| Answers per day (all) | 94.5 | 90.9 to 98.2 | 61.1 | 18.8 | 204.1 |
| Review-state answers per day | 52.5 | 50.6 to 54.5 | 31.4 | 9.3 | 117.2 |
| Minutes per day (60 s cap) | 19.5 | 18.9 to 20.1 | 14.6 | 4.4 | 42.1 |
| True retention (review state) | 87.7 | 87.3 to 88.0 | 90.0 | 75.1 | 98.0 |
| Memorized (cards, FSRS-6 fit) | 1565 | 1483 to 1654 | 755 | 172 | 3553 |
| Cards introduced | 8476 | 8093 to 8867 | 4142 | 1010 | 21143 |
| Window length (days) | 819 | 792 to 847 | 517 | 224 | 1839 |
| Share of days studied (%) | 56.8 | 56.1 to 57.5 | 51.7 | 33.5 | 90.5 |

FSRS-6 predicted mean retention on the same review-state answers: mean 87.6% vs actual 87.7%.

### Calibration of the per-user FSRS-6 fit on SM-2-era answers (all users pooled, t >= 1 day)

| Days since previous answer | Answers | Predicted recall | Actual recall |
|---|---|---|---|
| 1-2 | 40,212,198 | 85.1% | 84.0% |
| 3-7 | 46,505,304 | 88.1% | 88.9% |
| 8-21 | 37,459,100 | 89.3% | 89.6% |
| 22-60 | 25,649,330 | 88.9% | 88.6% |
| 61-180 | 15,251,669 | 87.4% | 87.0% |
| 181+ | 6,655,072 | 83.9% | 84.6% |

Recalibration on half B (V1 truth): LogLoss 0.2998 -> 0.2987 (mean over users); median coefficients a=0.024, b=0.982, c=0.005.

### V0 in-model (scheduler = truth = FSRS-6 fit on all SM-2-era answers)

Replay check: the default SM-2 rule run in the simulator on the same cards, learning phases, study days and retirement days, outcomes drawn from the truth model, against what the SM-2 users actually did (simulated card subset).

| Measure | Actual (mean) | Replay (mean) | Median of replay/actual | P10 to P90 of replay/actual |
|---|---|---|---|---|
| Answers per day | 49.2 | 53.9 | 1.040 | 0.901 to 1.408 |
| Review-state answers per day | 27.7 | 31.7 | 1.085 | 0.865 to 1.900 |
| Minutes per day | 11.3 | 12.4 | 1.035 | 0.901 to 1.390 |
| Retention (%) | 87.7 | 90.4 | 1.015 | 0.995 to 1.103 |
| Memorized (cards) | 708.6 | 740.6 | 1.020 | 1.000 to 1.169 |

**FSRS (simulated) vs SM-2 actual, at equal memorized** (users matched inside the DR grid 0.70-0.99: 2633; SM-2 memorized below FSRS at DR 0.70: 651; above FSRS at DR 0.99: 149; all users kept, out-of-grid users at the grid end)

| Workload ratio FSRS / SM-2 | Mean | 95% CI | Median | 95% CI | P10 | P25 | P75 | P90 | Users with ratio < 1 |
|---|---|---|---|---|---|---|---|---|---|
| All answers per day | 0.841 | 0.831 to 0.852 | 0.818 | 0.813 to 0.822 | 0.634 | 0.723 | 0.906 | 1.006 | 90% |
| Review-state answers per day | 0.726 | 0.705 to 0.750 | 0.673 | 0.663 to 0.681 | 0.350 | 0.501 | 0.827 | 0.990 | 90% |
| Seconds per day (60 s cap) | 0.850 | 0.841 to 0.860 | 0.828 | 0.823 to 0.834 | 0.647 | 0.740 | 0.915 | 1.008 | 89% |

DR needed by FSRS: mean 0.841, median 0.854, P10 0.700, P90 0.971. FSRS true retention there: mean 82.5%. FSRS workload there (simulated subset, mean per user): 43.3 answers/day, 20.8 review-state answers/day, 9.9 min/day.
Aggregate ratio (sum over users of FSRS workload / sum of SM-2 workload, all answers): 0.880.
Reverse view, equal workload (all answers per day): memorized ratio FSRS / SM-2 mean 1.066 (95% CI 1.060 to 1.072), median 1.027 (95% CI 1.025 to 1.029); users inside the grid 2943.


**FSRS (simulated) vs SM-2 replay (both simulated), at equal memorized** (users matched inside the DR grid 0.70-0.99: 3113; SM-2 memorized below FSRS at DR 0.70: 68; above FSRS at DR 0.99: 252; all users kept, out-of-grid users at the grid end)

| Workload ratio FSRS / SM-2 | Mean | 95% CI | Median | 95% CI | P10 | P25 | P75 | P90 | Users with ratio < 1 |
|---|---|---|---|---|---|---|---|---|---|
| All answers per day | 0.909 | 0.905 to 0.913 | 0.934 | 0.932 to 0.937 | 0.760 | 0.861 | 0.981 | 1.019 | 84% |
| Review-state answers per day | 0.846 | 0.840 to 0.851 | 0.876 | 0.870 to 0.883 | 0.616 | 0.759 | 0.962 | 1.029 | 85% |
| Seconds per day (60 s cap) | 0.914 | 0.910 to 0.918 | 0.940 | 0.936 to 0.943 | 0.771 | 0.868 | 0.983 | 1.019 | 84% |

DR needed by FSRS: mean 0.903, median 0.916, P10 0.808, P90 0.985. FSRS true retention there: mean 88.5%. FSRS workload there (simulated subset, mean per user): 50.2 answers/day, 27.6 review-state answers/day, 11.5 min/day.
Aggregate ratio (sum over users of FSRS workload / sum of SM-2 workload, all answers): 0.931.
Reverse view, equal workload (all answers per day): memorized ratio FSRS / SM-2 mean 1.009 (95% CI 1.008 to 1.009), median 1.004 (95% CI 1.004 to 1.005); users inside the grid 3109.

One DR for everybody: the DR at which the mean over users of memorized FSRS/SM-2 equals 1 is 0.762 (in); mean workload ratio there 0.720.

### V1 cross-fit (scheduler = FSRS-6 fit on card half A; truth = FSRS-6 fit on half B + logistic recalibration)

Replay check: the default SM-2 rule run in the simulator on the same cards, learning phases, study days and retirement days, outcomes drawn from the truth model, against what the SM-2 users actually did (simulated card subset).

| Measure | Actual (mean) | Replay (mean) | Median of replay/actual | P10 to P90 of replay/actual |
|---|---|---|---|---|
| Answers per day | 49.2 | 54.4 | 1.042 | 0.903 to 1.419 |
| Review-state answers per day | 27.7 | 32.0 | 1.088 | 0.868 to 1.911 |
| Minutes per day | 11.3 | 12.5 | 1.037 | 0.903 to 1.397 |
| Retention (%) | 87.7 | 90.3 | 1.014 | 0.997 to 1.094 |
| Memorized (cards) | 710.8 | 741.5 | 1.017 | 1.000 to 1.163 |

**FSRS (simulated) vs SM-2 actual, at equal memorized** (users matched inside the DR grid 0.70-0.99: 2616; SM-2 memorized below FSRS at DR 0.70: 680; above FSRS at DR 0.99: 137; all users kept, out-of-grid users at the grid end)

| Workload ratio FSRS / SM-2 | Mean | 95% CI | Median | 95% CI | P10 | P25 | P75 | P90 | Users with ratio < 1 |
|---|---|---|---|---|---|---|---|---|---|
| All answers per day | 0.847 | 0.835 to 0.860 | 0.820 | 0.816 to 0.826 | 0.632 | 0.727 | 0.911 | 1.016 | 89% |
| Review-state answers per day | 0.736 | 0.714 to 0.762 | 0.676 | 0.666 to 0.686 | 0.345 | 0.506 | 0.840 | 1.003 | 90% |
| Seconds per day (60 s cap) | 0.855 | 0.845 to 0.868 | 0.832 | 0.828 to 0.836 | 0.645 | 0.743 | 0.918 | 1.016 | 89% |

DR needed by FSRS: mean 0.841, median 0.853, P10 0.700, P90 0.970. FSRS true retention there: mean 83.0%. FSRS workload there (simulated subset, mean per user): 43.7 answers/day, 21.0 review-state answers/day, 9.9 min/day.
Aggregate ratio (sum over users of FSRS workload / sum of SM-2 workload, all answers): 0.888.
Reverse view, equal workload (all answers per day): memorized ratio FSRS / SM-2 mean 1.062 (95% CI 1.057 to 1.068), median 1.023 (95% CI 1.021 to 1.024); users inside the grid 2940.


**FSRS (simulated) vs SM-2 replay (both simulated), at equal memorized** (users matched inside the DR grid 0.70-0.99: 3129; SM-2 memorized below FSRS at DR 0.70: 94; above FSRS at DR 0.99: 210; all users kept, out-of-grid users at the grid end)

| Workload ratio FSRS / SM-2 | Mean | 95% CI | Median | 95% CI | P10 | P25 | P75 | P90 | Users with ratio < 1 |
|---|---|---|---|---|---|---|---|---|---|
| All answers per day | 0.912 | 0.907 to 0.916 | 0.938 | 0.934 to 0.942 | 0.755 | 0.864 | 0.987 | 1.029 | 81% |
| Review-state answers per day | 0.851 | 0.845 to 0.858 | 0.884 | 0.879 to 0.891 | 0.616 | 0.765 | 0.972 | 1.043 | 82% |
| Seconds per day (60 s cap) | 0.916 | 0.912 to 0.921 | 0.944 | 0.941 to 0.947 | 0.766 | 0.873 | 0.990 | 1.027 | 81% |

DR needed by FSRS: mean 0.902, median 0.916, P10 0.804, P90 0.983. FSRS true retention there: mean 88.5%. FSRS workload there (simulated subset, mean per user): 50.8 answers/day, 27.9 review-state answers/day, 11.6 min/day.
Aggregate ratio (sum over users of FSRS workload / sum of SM-2 workload, all answers): 0.935.
Reverse view, equal workload (all answers per day): memorized ratio FSRS / SM-2 mean 1.008 (95% CI 1.007 to 1.009), median 1.004 (95% CI 1.003 to 1.004); users inside the grid 3122.

One DR for everybody: the DR at which the mean over users of memorized FSRS/SM-2 equals 1 is 0.757 (in); mean workload ratio there 0.714.

