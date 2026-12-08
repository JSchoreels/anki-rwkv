# Rolling recalibration for the labels-only Instant-Only models (SM200 recipe): result

**What answer time means.** The answer time is the whole time on the card, front and back together: from the moment the question is shown to the moment a grade button is pressed, capped at the preset's maximum answer seconds. Every "within S s" below means answered within S s, reading the back included.

Scoring only (no training), CPU recalibration of per-review outputs re-dumped on the GPU with fast Good/Easy prediction (SM120)'s code, on the 732 set (723 users, show-time inputs, leak-free, SM117's time-labelled test reviews). Pre-registered in `design.md`. Scheme: per user, Platt scaling per event refitted every 7 days on the user's latest 30,000 earlier reviews (earlier days only); raw model until 1,000 earlier reviews; repair (non-decreasing in S, Easy within Good or Easy within recalled, each timed event at most the raw P(set)). Grade-only P(set) is not recalibrated. Reliable = ECE (20 equal-mass bins) below 0.01 and LogLoss below every baseline of SM120 (not recalibrated), each difference with the 95% CI (2,000 user bootstraps, seed 0, review-weighted) below 0 and at least 0.05%.

## Verdict per model (pre-registered rules)

| model | go | 2-10 s cells reliable raw / recalibrated (of 21) | Good or Easy within 4 s reliable raw / recalibrated | G1 all 21 | G2 4 s better than raw | G3 no cell worse | G4 P(Good or Easy), P(Easy) | rows recalibrated |
|---|---|---|---|---|---|---|---|---|
| the six-layer Tiny Instant-Only model with session inputs cooled down without the teacher (SM204 arm I) | go | 13 / 21 | no / yes | yes | yes | yes | yes | 96.2% |
| the Small Instant-Only model with session inputs cooled down without the teacher (SM205) | go | 14 / 21 | no / yes | yes | yes | yes | yes | 96.2% |

## Good or Easy within 4 s (answered within 4 s, reading the back included)

| model | ECE raw / recalibrated | LogLoss raw / recalibrated | recalibrated vs raw | recalibrated vs (a) | recalibrated vs (b) | raw vs (a) | raw vs (b) |
|---|---|---|---|---|---|---|---|
| the six-layer Tiny Instant-Only model with session inputs cooled down without the teacher (SM204 arm I) | 0.0146 / 0.0016 | 0.3452 / 0.3412 | -0.0040 [-0.0047, -0.0034] (-1.17%) | -0.0928 [-0.0999, -0.0860] (-21.38%) | -0.1446 [-0.1536, -0.1363] (-29.76%) | -0.0888 [-0.0957, -0.0822] (-20.45%) | -0.1406 [-0.1495, -0.1323] (-28.93%) |
| the Small Instant-Only model with session inputs cooled down without the teacher (SM205) | 0.0108 / 0.0011 | 0.3379 / 0.3351 | -0.0028 [-0.0033, -0.0023] (-0.83%) | -0.0982 [-0.1054, -0.0912] (-22.66%) | -0.1507 [-0.1598, -0.1423] (-31.02%) | -0.0954 [-0.1026, -0.0886] (-22.01%) | -0.1479 [-0.1571, -0.1395] (-30.45%) |

## Where each timed event is reliable (values of S), raw -> recalibrated

| model | Good or Easy within S s | recalled within S s | Easy within S s |
|---|---|---|---|
| the six-layer Tiny Instant-Only model with session inputs cooled down without the teacher (SM204 arm I) | 6 s, 8 s, 10 s, 15 s, 20 s, 30 s -> 2 s, 3 s, 4 s, 5 s, 6 s, 8 s, 10 s, 15 s, 20 s, 30 s | 6 s, 8 s, 10 s, 15 s, 20 s, 30 s -> 2 s, 3 s, 4 s, 5 s, 6 s, 8 s, 10 s, 15 s, 20 s, 30 s | 2 s, 3 s, 4 s, 5 s, 6 s, 8 s, 10 s, 15 s, 20 s, 30 s -> 2 s, 3 s, 4 s, 5 s, 6 s, 8 s, 10 s, 15 s, 20 s, 30 s |
| the Small Instant-Only model with session inputs cooled down without the teacher (SM205) | 5 s, 6 s, 8 s, 10 s, 15 s, 20 s, 30 s -> 2 s, 3 s, 4 s, 5 s, 6 s, 8 s, 10 s, 15 s, 20 s, 30 s | 6 s, 8 s, 10 s, 15 s, 20 s, 30 s -> 2 s, 3 s, 4 s, 5 s, 6 s, 8 s, 10 s, 15 s, 20 s, 30 s | 2 s, 3 s, 4 s, 5 s, 6 s, 8 s, 10 s, 15 s, 20 s, 30 s -> 2 s, 3 s, 4 s, 5 s, 6 s, 8 s, 10 s, 15 s, 20 s, 30 s |

## ECE per S, raw -> recalibrated (Good or Easy within S s)

| model | 2 s | 3 s | 4 s | 5 s | 6 s | 8 s | 10 s | 15 s | 20 s | 30 s |
|---|---|---|---|---|---|---|---|---|---|---|
| the six-layer Tiny Instant-Only model with session inputs cooled down without the teacher (SM204 arm I) | 0.0150 -> 0.0015 | 0.0160 -> 0.0021 | 0.0146 -> 0.0016 | 0.0101 -> 0.0018 | 0.0075 -> 0.0014 | 0.0032 -> 0.0010 | 0.0035 -> 0.0011 | 0.0052 -> 0.0017 | 0.0037 -> 0.0020 | 0.0022 -> 0.0019 |
| the Small Instant-Only model with session inputs cooled down without the teacher (SM205) | 0.0129 -> 0.0011 | 0.0118 -> 0.0012 | 0.0108 -> 0.0011 | 0.0082 -> 0.0013 | 0.0070 -> 0.0017 | 0.0038 -> 0.0014 | 0.0039 -> 0.0014 | 0.0021 -> 0.0007 | 0.0016 -> 0.0013 | 0.0016 -> 0.0018 |

## Grade only: P(Good or Easy) and P(Easy) (shipped raw; diagnostic: recalibrated too)

| model | event | ECE raw | raw vs (b) | reliable raw | ECE recalibrated (diagnostic) | recalibrated vs raw (diagnostic) |
|---|---|---|---|---|---|---|
| the six-layer Tiny Instant-Only model with session inputs cooled down without the teacher (SM204 arm I) | Good or Easy | 0.0022 | -0.1810 [-0.1955, -0.1670] (-33.18%) | yes | 0.0004 | +0.0000 [-0.0000, +0.0000] (+0.00%) |
| the six-layer Tiny Instant-Only model with session inputs cooled down without the teacher (SM204 arm I) | Easy | 0.0003 | -0.0994 [-0.1117, -0.0876] (-49.74%) | yes | 0.0002 | +0.0000 [+0.0000, +0.0000] (+0.02%) |
| the Small Instant-Only model with session inputs cooled down without the teacher (SM205) | Good or Easy | 0.0009 | -0.1835 [-0.1980, -0.1694] (-33.64%) | yes | 0.0002 | +0.0000 [+0.0000, +0.0001] (+0.01%) |
| the Small Instant-Only model with session inputs cooled down without the teacher (SM205) | Easy | 0.0002 | -0.1005 [-0.1129, -0.0886] (-50.28%) | yes | 0.0002 | +0.0000 [+0.0000, +0.0001] (+0.04%) |

## Coverage and fits

| model | users | rows | recalibrated rows | users with recalibration | refits | identity fits | clamped fits | repair changed | dump equals SM120 |
|---|---|---|---|---|---|---|---|---|---|
| the six-layer Tiny Instant-Only model with session inputs cooled down without the teacher (SM204 arm I) | 722 | 30,093,623 | 28,949,746 (96.2%) | 722 | 49,203 | 185,862 | 61 | 20.00% | yes |
| the Small Instant-Only model with session inputs cooled down without the teacher (SM205) | 722 | 30,093,623 | 28,949,746 (96.2%) | 722 | 49,203 | 185,862 | 79 | 19.35% | yes |

Every per-S number, the sensitivity arm (5,000-review minimum), the arm before the repair and the recalibrated-rows-only comparison are in `sm125-result.json`.
