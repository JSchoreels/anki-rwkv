# Grade-weight read-out for Small (SM234) and Tiny (SM235)

Written 2026-12-22 before any score of these four models existed. Operator: Claude (interim, for Codex). Authority:
measure trained arms first (D-1221-06). Scoring only: no training, export, activation or release.

## Why the evidence hold is lifted
D-1222-13 asked for proof that the arms trained on the same ordered grades and masks. The protocols of the three Small
arms are identical except for the grade weight (`instant_recall_kappa` 1.0 / 0.2 / 0.5), study name and output paths;
Tiny 10% matches the filtered Tiny arms (SM226) the same way. All 22,006 updates of each pass have the same user,
offset, reviews, seed, label counts and learning rate in every arm. Same code, rows and order give the same labels.

## Comparisons (standard 732 set, 723 users; reused for model selection, so no independent confirmation)
- Small: 20% (mix, primary) and 50% (mid, secondary) vs 100% (stock), all after pass two. Two contrasts: 97.5% intervals.
- Tiny: 10% (light) vs 100% (SM226 stock) and vs 20% (SM226 mix), saved SM226 rows after pass two. 95% intervals.
- Report only: every Small arm vs the session-input Small (SM205), trained on unfiltered data.

## Gates (set in docs/FACTORY_LIVE_RESERVE.md on 17 December)
Instant LogLoss at least 0.05% lower with the upper limit below 0; four-grade loss below +0.5% and grade given pass
below +1.0% vs the matched 100% arm. Small must pass at REF (w8+s8hx8) and F6 (w8+lr2.16.4q6x8); Tiny is read at REF.
Calibration: RMSE(bins) no worse than the control is reported; a clear regression blocks a GO.
A Small pass leads to: decisive set, then the previous-answer clock, before any claim. A Tiny win only over 100% is not
progress: 20% (SM226) already has that, so 10% must also beat 20% by 0.02% (upper limit below 0).

## Cost
Smoke 1 min, REF 4 x 12 min, F6 3 x 16 min: about 100 GPU minutes, cap 180. Per-review dumps stay in work/ (never committed).
