# Rolling recalibration for the SM209 arm X2 Tiny two-head (SM214, SM200 recipe): result

**What answer time means.** The answer time is the whole time on the card, front and back together: from the moment the question is shown to the moment a grade button is pressed, capped at the preset's maximum answer seconds. Every "within S s" below means answered within S s, reading the back included.

Scoring only (no training), CPU recalibration of per-review outputs re-dumped on the GPU with fast Good/Easy prediction (SM120)'s code, on the 732 set (723 users, show-time inputs, leak-free, SM117's time-labelled test reviews). Pre-registered in `design.md`. Scheme: per user, Platt scaling per event refitted every 7 days on the user's latest 30,000 earlier reviews (earlier days only); raw model until 1,000 earlier reviews; repair (non-decreasing in S, Easy within Good or Easy within recalled, each timed event at most the raw P(set)). Grade-only P(set) is not recalibrated. Reliable = ECE (20 equal-mass bins) below 0.01 and LogLoss below every baseline of SM120 (not recalibrated), each difference with the 95% CI (2,000 user bootstraps, seed 0, review-weighted) below 0 and at least 0.05%.

## Verdict per model (pre-registered rules)

| model | go | 2-10 s cells reliable raw / recalibrated (of 21) | Good or Easy within 4 s reliable raw / recalibrated | G1 all 21 | G2 4 s better than raw | G3 no cell worse | G4 P(Good or Easy), P(Easy) | rows recalibrated |
|---|---|---|---|---|---|---|---|---|
| the six-layer Tiny two-head model with session inputs, session-aware teacher and a curve-weighted extra pass (SM207 arm T, SM209 arm X2) | go | 12 / 21 | no / yes | yes | yes | yes | yes | 96.2% |

## Good or Easy within 4 s (answered within 4 s, reading the back included)

| model | ECE raw / recalibrated | LogLoss raw / recalibrated | recalibrated vs raw | recalibrated vs (a) | recalibrated vs (b) | raw vs (a) | raw vs (b) |
|---|---|---|---|---|---|---|---|
| the six-layer Tiny two-head model with session inputs, session-aware teacher and a curve-weighted extra pass (SM207 arm T, SM209 arm X2) | 0.0158 / 0.0012 | 0.3469 / 0.3424 | -0.0045 [-0.0052, -0.0038] (-1.29%) | -0.0918 [-0.0988, -0.0851] (-21.14%) | -0.1434 [-0.1524, -0.1351] (-29.52%) | -0.0873 [-0.0943, -0.0808] (-20.11%) | -0.1389 [-0.1479, -0.1308] (-28.59%) |

## Where each timed event is reliable (values of S), raw -> recalibrated

| model | Good or Easy within S s | recalled within S s | Easy within S s |
|---|---|---|---|
| the six-layer Tiny two-head model with session inputs, session-aware teacher and a curve-weighted extra pass (SM207 arm T, SM209 arm X2) | 6 s, 8 s, 10 s, 15 s, 20 s, 30 s -> 2 s, 3 s, 4 s, 5 s, 6 s, 8 s, 10 s, 15 s, 20 s, 30 s | 8 s, 10 s, 15 s, 20 s, 30 s -> 2 s, 3 s, 4 s, 5 s, 6 s, 8 s, 10 s, 15 s, 20 s, 30 s | 2 s, 3 s, 4 s, 5 s, 6 s, 8 s, 10 s, 15 s, 20 s, 30 s -> 2 s, 3 s, 4 s, 5 s, 6 s, 8 s, 10 s, 15 s, 20 s, 30 s |

## ECE per S, raw -> recalibrated (Good or Easy within S s)

| model | 2 s | 3 s | 4 s | 5 s | 6 s | 8 s | 10 s | 15 s | 20 s | 30 s |
|---|---|---|---|---|---|---|---|---|---|---|
| the six-layer Tiny two-head model with session inputs, session-aware teacher and a curve-weighted extra pass (SM207 arm T, SM209 arm X2) | 0.0155 -> 0.0011 | 0.0171 -> 0.0015 | 0.0158 -> 0.0012 | 0.0115 -> 0.0011 | 0.0093 -> 0.0014 | 0.0050 -> 0.0014 | 0.0049 -> 0.0013 | 0.0033 -> 0.0011 | 0.0020 -> 0.0015 | 0.0015 -> 0.0019 |

## Grade only: P(Good or Easy) and P(Easy) (shipped raw; diagnostic: recalibrated too)

| model | event | ECE raw | raw vs (b) | reliable raw | ECE recalibrated (diagnostic) | recalibrated vs raw (diagnostic) |
|---|---|---|---|---|---|---|
| the six-layer Tiny two-head model with session inputs, session-aware teacher and a curve-weighted extra pass (SM207 arm T, SM209 arm X2) | Good or Easy | 0.0011 | -0.1798 [-0.1943, -0.1658] (-32.97%) | yes | 0.0004 | -0.0000 [-0.0000, +0.0000] (-0.00%) |
| the six-layer Tiny two-head model with session inputs, session-aware teacher and a curve-weighted extra pass (SM207 arm T, SM209 arm X2) | Easy | 0.0004 | -0.0989 [-0.1113, -0.0872] (-49.51%) | yes | 0.0003 | +0.0000 [-0.0000, +0.0000] (+0.01%) |

## Coverage and fits

| model | users | rows | recalibrated rows | users with recalibration | refits | identity fits | clamped fits | repair changed | dump equals SM120 |
|---|---|---|---|---|---|---|---|---|---|
| the six-layer Tiny two-head model with session inputs, session-aware teacher and a curve-weighted extra pass (SM207 arm T, SM209 arm X2) | 722 | 30,093,623 | 28,949,746 (96.2%) | 722 | 49,203 | 185,862 | 104 | 19.95% | yes |

Every per-S number, the sensitivity arm (5,000-review minimum), the arm before the repair and the recalibrated-rows-only comparison are in `sm125-result.json`.
