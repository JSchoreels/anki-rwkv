# One extra continued-training pass (SM197), Part 1: result from committed rows

Thu 2026-12-03, CPU only, no new scoring. Script `sm197_part1.py` (reads every row file with `git show` from its branch; commits and sha256 in `part1-result.json`).

## Question

In the write-back test on Small (SM195), the matched control was Small two-head with session inputs (SM185) continued by one pass of SM189's continued-training recipe without writers (5,000 gate users, seed 2025, hard labels, no teacher, at most 40,960 reviews per user, 68 minutes). Does that extra pass beat its own starting checkpoint, and does the same hold for the other models that already got the pass?

## Method

Each continued model against its own starting checkpoint, on the same users: the review-weighted LogLoss change, 100 x (sum of LogLoss x reviews of the continued model / the same of the starting model - 1), with a paired user bootstrap (2,000 draws, `default_rng(0)`, 95% CI), on the users with finite rows for both models and equal benchmark sizes. Negative means the extra pass is better.

## Results

| model | set / format | users | instant | curve |
|---|---|---|---|---|
| Small two-head with session inputs (SM185) + SM195's `th-ctl` pass | 732 set, REF | 723 | **-0.167%** [-0.206, -0.133] | -0.018% [-0.060, +0.030] |
| same | decisive users, REF | 761 | **-0.155%** [-0.197, -0.123] | -0.008% [-0.025, +0.010] |
| same | 732 set, shipped format F6 | 723 | **-0.165%** [-0.204, -0.130] | -0.020% [-0.061, +0.026] |
| six-layer Tiny Instant-Only with session inputs (SM183) + SM189's `b-ctl` pass (81,920 reviews per user) | 732 set, REF | 723 | **-0.151%** [-0.188, -0.118] | not trained (0.000%) |
| same | 732 set, shipped format T24 | 723 | **-0.151%** [-0.188, -0.119] | not trained (0.000%) |
| same | decisive users, REF | - | not available: the starting model was never scored there (SM183's budget gate skipped it) | |
| six-layer Tiny Instant-Only (SM130, the release, no session inputs) + SM189's `a-ctl` pass | 732 set, REF | 723 | -0.001% [-0.007, +0.005] | not trained (0.000%) |
| same | 732 set, shipped format T24 | 723 | +0.001% [-0.005, +0.007] | not trained (0.000%) |

"Not trained": the Instant-Only models' curve head is not trained by the pass, and its LogLoss moves by less than 3e-5 per user.

## Are the comparisons like-for-like?

Yes, all seven:

- **Same users.** Every pair has exactly the same users on both sides (723 on the 732 set; on the decisive users SM185's 761 are exactly SM195's 761, from the same `users-decisive.json`, sha256 `3edad607...`). No user has a different benchmark size or different scorer settings (inputs, deleted cards, prior buckets) between the two sides. No non-finite row. The "7 longest users" exclusion concerns Big only; Small and Tiny score all 723 users of the 732 set.
- **Same scorer.** The starting models' rows come from the run trees `sm179-run` (SM183, SM185 at REF), `sm186-run` (SM186 at T24 and F6) and `sm164` (SM148, the release at T24). The continued models were scored in `sm189-run` and `sm195-run` (`sm189-run` plus one trainer file). The reproduction evidence: SM195's smoke G4 reproduced SM185's committed REF rows exactly (both heads, 3 users, difference 0.0), and its F6 stock rows equal SM186's committed F6 rows exactly on the same 3 users. SM189's smoke reproduced SM183's committed rows of the release Tiny at REF and SM148's at T24 exactly (3 users). SM186's own smoke tied its T24 / F6 path to SM148 / SM152, and SM183's REF rows of the release equal SM148's on all 723 users.
- **Same card-state format** on both sides of every row of the table.

## Gate for Part 2

The brief's gate is at least -0.05% instant with the CI below 0 on both the 732 set and the decisive users at REF, for at least one model. Small two-head with session inputs (SM185) passes it (-0.167% and -0.155%), and holds at F6 (-0.165%) with the curve not worse (CI upper bounds +0.030%, +0.010%, +0.026%). Part 2 is launched (design.md).

## What it means

- The extra pass helps both session-input models by about 0.15% instant, at REF and at the shipped format, but does nothing (0.00%) for the release Tiny without session inputs under the identical recipe. SM183 and SM185 started their cool-down from the release recovery epoch with the session-input weights at zero, so the session inputs were trained by one cool-down only. The likely reading is that the session-input models are under-trained, not that this recipe is better than the release cool-down.
- The gate users are not new data: the 5,000 gate users are a subset of the 8,000 users every cool-down trained on. The 732 set and the decisive users are held out from all of them.
- The extra pass costs nothing in the app (same parameters, state and compute per review); it costs about 45-70 GPU minutes per Small or Tiny model per release.
