# Rolling recalibration for the SM217 recall-weighted Tiny pair (SM219, SM200 recipe): result

**What answer time means.** The answer time is the whole time on the card, front and back together: from the moment the question is shown to the moment a grade button is pressed, capped at the preset's maximum answer seconds. Every "within S s" below means answered within S s, reading the back included.

Scoring only (no training), CPU recalibration of per-review outputs re-dumped on the GPU with fast Good/Easy prediction (SM120)'s code, on the 732 set (723 users, show-time inputs, leak-free, SM117's time-labelled test reviews). Pre-registered in `design.md`. Scheme: per user, Platt scaling per event refitted every 7 days on the user's latest 30,000 earlier reviews (earlier days only); raw model until 1,000 earlier reviews; repair (non-decreasing in S, Easy within Good or Easy within recalled, each timed event at most the raw P(set)). Grade-only P(set) is not recalibrated. Reliable = ECE (20 equal-mass bins) below 0.01 and LogLoss below every baseline of SM120 (not recalibrated), each difference with the 95% CI (2,000 user bootstraps, seed 0, review-weighted) below 0 and at least 0.05%.

## Verdict per model (pre-registered rules)

| model | go | 2-10 s cells reliable raw / recalibrated (of 21) | Good or Easy within 4 s reliable raw / recalibrated | G1 all 21 | G2 4 s better than raw | G3 no cell worse | G4 P(Good or Easy), P(Easy) | rows recalibrated |
|---|---|---|---|---|---|---|---|---|
| the six-layer Tiny two-head model with session inputs, session-aware teacher, a curve-weighted extra pass and a recall-weighted extra pass at K 0.2 (SM209 arm X2, SM217 thk2 seed 2026) | go | 12 / 21 | no / yes | yes | yes | yes | yes | 96.2% |
| the six-layer Tiny Instant-Only model with session inputs cooled down without the teacher and a binary-recall-loss extra pass, K 0 (SM204 arm I, SM217 tk0 seed 2026) | go | 12 / 21 | no / yes | yes | yes | yes | yes | 96.2% |

## Good or Easy within 4 s (answered within 4 s, reading the back included)

| model | ECE raw / recalibrated | LogLoss raw / recalibrated | recalibrated vs raw | recalibrated vs (a) | recalibrated vs (b) | raw vs (a) | raw vs (b) |
|---|---|---|---|---|---|---|---|
| the six-layer Tiny two-head model with session inputs, session-aware teacher, a curve-weighted extra pass and a recall-weighted extra pass at K 0.2 (SM209 arm X2, SM217 thk2 seed 2026) | 0.0157 / 0.0011 | 0.3468 / 0.3424 | -0.0044 [-0.0051, -0.0038] (-1.28%) | -0.0918 [-0.0989, -0.0851] (-21.15%) | -0.1434 [-0.1524, -0.1352] (-29.52%) | -0.0874 [-0.0942, -0.0808] (-20.13%) | -0.1390 [-0.1479, -0.1308] (-28.61%) |
| the six-layer Tiny Instant-Only model with session inputs cooled down without the teacher and a binary-recall-loss extra pass, K 0 (SM204 arm I, SM217 tk0 seed 2026) | 0.0141 / 0.0009 | 0.3452 / 0.3411 | -0.0040 [-0.0046, -0.0035] (-1.17%) | -0.0934 [-0.1004, -0.0866] (-21.49%) | -0.1447 [-0.1537, -0.1363] (-29.78%) | -0.0893 [-0.0963, -0.0828] (-20.55%) | -0.1406 [-0.1496, -0.1324] (-28.95%) |

## Where each timed event is reliable (values of S), raw -> recalibrated

| model | Good or Easy within S s | recalled within S s | Easy within S s |
|---|---|---|---|
| the six-layer Tiny two-head model with session inputs, session-aware teacher, a curve-weighted extra pass and a recall-weighted extra pass at K 0.2 (SM209 arm X2, SM217 thk2 seed 2026) | 6 s, 8 s, 10 s, 15 s, 20 s, 30 s -> 2 s, 3 s, 4 s, 5 s, 6 s, 8 s, 10 s, 15 s, 20 s, 30 s | 8 s, 10 s, 15 s, 20 s, 30 s -> 2 s, 3 s, 4 s, 5 s, 6 s, 8 s, 10 s, 15 s, 20 s, 30 s | 2 s, 3 s, 4 s, 5 s, 6 s, 8 s, 10 s, 15 s, 20 s, 30 s -> 2 s, 3 s, 4 s, 5 s, 6 s, 8 s, 10 s, 15 s, 20 s, 30 s |
| the six-layer Tiny Instant-Only model with session inputs cooled down without the teacher and a binary-recall-loss extra pass, K 0 (SM204 arm I, SM217 tk0 seed 2026) | 6 s, 8 s, 10 s, 15 s, 20 s, 30 s -> 2 s, 3 s, 4 s, 5 s, 6 s, 8 s, 10 s, 15 s, 20 s, 30 s | 8 s, 10 s, 15 s, 20 s, 30 s -> 2 s, 3 s, 4 s, 5 s, 6 s, 8 s, 10 s, 15 s, 20 s, 30 s | 2 s, 3 s, 4 s, 5 s, 6 s, 8 s, 10 s, 15 s, 20 s, 30 s -> 2 s, 3 s, 4 s, 5 s, 6 s, 8 s, 10 s, 15 s, 20 s, 30 s |

## ECE per S, raw -> recalibrated (Good or Easy within S s)

| model | 2 s | 3 s | 4 s | 5 s | 6 s | 8 s | 10 s | 15 s | 20 s | 30 s |
|---|---|---|---|---|---|---|---|---|---|---|
| the six-layer Tiny two-head model with session inputs, session-aware teacher, a curve-weighted extra pass and a recall-weighted extra pass at K 0.2 (SM209 arm X2, SM217 thk2 seed 2026) | 0.0148 -> 0.0010 | 0.0166 -> 0.0015 | 0.0157 -> 0.0011 | 0.0112 -> 0.0013 | 0.0089 -> 0.0009 | 0.0045 -> 0.0009 | 0.0042 -> 0.0010 | 0.0023 -> 0.0010 | 0.0021 -> 0.0014 | 0.0015 -> 0.0019 |
| the six-layer Tiny Instant-Only model with session inputs cooled down without the teacher and a binary-recall-loss extra pass, K 0 (SM204 arm I, SM217 tk0 seed 2026) | 0.0149 -> 0.0013 | 0.0160 -> 0.0017 | 0.0141 -> 0.0009 | 0.0105 -> 0.0008 | 0.0084 -> 0.0013 | 0.0047 -> 0.0014 | 0.0056 -> 0.0016 | 0.0068 -> 0.0017 | 0.0054 -> 0.0017 | 0.0043 -> 0.0020 |

## Grade only: P(Good or Easy) and P(Easy) (shipped raw; diagnostic: recalibrated too)

| model | event | ECE raw | raw vs (b) | reliable raw | ECE recalibrated (diagnostic) | recalibrated vs raw (diagnostic) |
|---|---|---|---|---|---|---|
| the six-layer Tiny two-head model with session inputs, session-aware teacher, a curve-weighted extra pass and a recall-weighted extra pass at K 0.2 (SM209 arm X2, SM217 thk2 seed 2026) | Good or Easy | 0.0010 | -0.1798 [-0.1942, -0.1658] (-32.96%) | yes | 0.0004 | -0.0000 [-0.0000, +0.0000] (-0.00%) |
| the six-layer Tiny two-head model with session inputs, session-aware teacher, a curve-weighted extra pass and a recall-weighted extra pass at K 0.2 (SM209 arm X2, SM217 thk2 seed 2026) | Easy | 0.0002 | -0.0989 [-0.1112, -0.0871] (-49.49%) | yes | 0.0003 | +0.0000 [-0.0000, +0.0000] (+0.01%) |
| the six-layer Tiny Instant-Only model with session inputs cooled down without the teacher and a binary-recall-loss extra pass, K 0 (SM204 arm I, SM217 tk0 seed 2026) | Good or Easy | 0.0054 | -0.1805 [-0.1950, -0.1665] (-33.10%) | yes | 0.0005 | -0.0003 [-0.0003, -0.0002] (-0.07%) |
| the six-layer Tiny Instant-Only model with session inputs cooled down without the teacher and a binary-recall-loss extra pass, K 0 (SM204 arm I, SM217 tk0 seed 2026) | Easy | 0.0024 | -0.0991 [-0.1114, -0.0873] (-49.59%) | yes | 0.0004 | -0.0001 [-0.0001, -0.0001] (-0.09%) |

## Coverage and fits

| model | users | rows | recalibrated rows | users with recalibration | refits | identity fits | clamped fits | repair changed | dump equals SM120 |
|---|---|---|---|---|---|---|---|---|---|
| the six-layer Tiny two-head model with session inputs, session-aware teacher, a curve-weighted extra pass and a recall-weighted extra pass at K 0.2 (SM209 arm X2, SM217 thk2 seed 2026) | 722 | 30,093,623 | 28,949,746 (96.2%) | 722 | 49,203 | 185,862 | 104 | 20.09% | yes |
| the six-layer Tiny Instant-Only model with session inputs cooled down without the teacher and a binary-recall-loss extra pass, K 0 (SM204 arm I, SM217 tk0 seed 2026) | 722 | 30,093,623 | 28,949,746 (96.2%) | 722 | 49,203 | 185,862 | 53 | 20.40% | yes |

Every per-S number, the sensitivity arm (5,000-review minimum), the arm before the repair and the recalibrated-rows-only comparison are in `sm125-result.json`.
