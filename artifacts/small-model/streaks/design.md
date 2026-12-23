# Do good and bad streaks hold signal the model misses? (STREAK)

Written 2026-12-23 before the read-out. Jonathan's idea: people have sudden good or bad stretches, and a sharp change
may announce a big shift in performance. CPU only, saved predictions, no training.

- **Data:** saved question-time predictions of Small without session inputs (SM238-NONE), 723 reused users.
- **Signal:** the model's own earlier errors (recalled minus predicted), averaged over about the last 5, 20, 100 and 500
  answers, only from answers before the one predicted. A sudden shift = the short average minus the long one.
- **Test:** correct the prediction's logit with these signals. Weights are fitted on half the users and judged on the
  other half, then swapped. Compared with a plain recalibration that has no history (offset and slope only).
- **Reading:** at least 0.05% lower LogLoss than the plain recalibration, upper 95% limit below 0, on held-out users:
  worth a model design. Below 0.02%: the model already tracks streaks. A linear correction can miss complex patterns, so a
  small tree model is run as a second check.

## Result (2026-12-23, 30,479,310 answers)

**Closed: the model already tracks streaks.** On held-out users all signals together improve LogLoss by 0.0011%
[0.0004, 0.0017], against a 0.05% bar. The tree check is 0.0083% worse. After the sharpest drops (29,201 answers) recall
is 1.5% below the prediction, but these are 0.1% of answers. Limits: windows count answers, not hours or days, and this
measures what is missing from one trained model.

## Follow-up: 20 other signals (scan.py, scan.txt) and nearby cards (nearby.py, nearby.txt)

Only recent errors on cards created next to this one help: 0.0265% [0.0201, 0.0338] with a linear correction, 0.0257% from the
last hour alone. These looks were exploratory, so a trained test needs its own rules.

## Input design (nearby2.py, nearby2.txt)

Using only cards already reviewed (closest two created on each side), plain pass or fail with neighbour counts gains 0.0343%
[0.0277, 0.0413]. It needs no model prediction, so it can be a normal input column. Closest pair and last hour matter most.
