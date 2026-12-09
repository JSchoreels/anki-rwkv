# SM208 result: Big cool-down without the review type (input 22 zeroed)

## Verdict: NO GO

The question was whether Big two-head with session inputs (SM187) can ignore the review type (input 22) the way Small and Tiny do. The arm is SM187's epoch repeated with input 22 zeroed in training and at scoring (SM208), against the committed SM187.

The pre-registered rule needs every cell on both heads to change by +0.02% or less, with the 95% CI upper bound at most +0.05%. Two cells are decided and both fail: 732 REF (`passes` False) and decisive REF (`passes` False). The instant head is the cause: its CI lies entirely above +0.02% in every cell. The verdict is therefore NO GO whatever the two pending cells say. Big keeps reading the review type.

The launcher ended at 12-09 01:18:53 with `SM208 STOP`, because the near-bar check was "pending". The 732 T24 and 732 F6 cells have 714 rule users against a minimum of 715. Big's longest users do not fit at the 0.8 memory cap (as in SM206, where 7 never fit). By decision of the main session the launcher was not rerun: the pending cells cannot change the verdict, and their numbers fail the same way (report only, one user short of the minimum).

## Results (change of arm vs control LogLoss, 95% CI; positive = arm worse)

| Cell | Head | Change | 95% CI | Users better / worse | Rule users |
|---|---|---|---|---|---|
| 732 REF | instant | +0.054% | +0.043% to +0.066% | 225 / 488 | 715 |
| 732 REF | curve | +0.072% | -0.072% to +0.284% | 323 / 390 | 715 |
| 732 T24 (report only, 1 user short) | instant | +0.057% | +0.046% to +0.069% | 222 / 491 | 714 |
| 732 T24 (report only, 1 user short) | curve | +0.073% | -0.071% to +0.294% | 323 / 390 | 714 |
| 732 F6 (report only, 1 user short) | instant | +0.056% | +0.045% to +0.068% | 233 / 479 | 714 |
| 732 F6 (report only, 1 user short) | curve | +0.078% | -0.066% to +0.305% | 317 / 397 | 714 |
| decisive REF | instant | +0.045% | +0.035% to +0.055% | 262 / 499 | 765 |
| decisive REF | curve | +0.027% | -0.036% to +0.100% | 367 / 397 | 765 |

## G1 (control reproduction)

G1 passed (`gpu/check-ctl-sm208.json`: `ok` true, no problems). The retrained control `sm208-big-ctlcheck` matched SM187's epoch at its 400-user snapshot in all 504 master tensors, 1,467 optimizer tensors and 1,958 updates compared. So the committed SM187 is a matched control and no control arm was trained.

## Reading

Big pays about 0.05% on the instant head for ignoring the review type. The instant CI is clear of +0.02% in every cell, and about two thirds of users get worse (for example 488 worse against 225 better in 732 REF). The curve head is +0.03% to +0.08%, with wide CIs that include zero, so the curve is not the failing head; the instant head is.

SM206's evaluation-only zeroing cost +3.0% instant and +6.9% curve. That overstated the true cost about 60-fold (3.03% against 0.054% on instant), because zero means "ordinary review" and the model had never learned to work without the input. Training without it recovers almost all of the loss, but not all of it. Small and Tiny were trained without the input from the start, so they carry no such cost to compare against.

## Cost

- GPU time: 571 minutes in total (first seed only).
- Training: 405.6 min, 15,216 reviews/s against SM187's 14,855 (1.02x, 415.5 min); 370,292,439 reviews; peak allocated 11,080 MiB (SM187: 11,069 MiB).
- Nothing in the app changes (NO GO).

## Why there was no second seed

A second seed is only worth running near the bar. The instant CIs lie entirely above the bar (lower ends +0.035% to +0.046% against a bar of +0.02%), so another seed cannot rescue the arm.

## Next step

Big keeps reading input 22. The fork's `architecture.json` keeps `zero_features: []` for Big, and Big Instant-Only with session inputs (SM188) is not screened.
