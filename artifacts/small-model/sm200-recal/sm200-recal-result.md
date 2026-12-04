# Rolling recalibration for the next family (SM200): result

**What answer time means.** The answer time is the whole time on the card, front and back together: from the moment the question is shown to the moment a grade button is pressed, capped at the preset's maximum answer seconds. Every "within S s" below means answered within S s, reading the back included.

Scoring only (no training), CPU recalibration of per-review outputs re-dumped on the GPU with fast Good/Easy prediction (SM120)'s code, on the 732 set (723 users, show-time inputs, leak-free, SM117's time-labelled test reviews). Pre-registered in `design.md`. Scheme: per user, Platt scaling per event refitted every 7 days on the user's latest 30,000 earlier reviews (earlier days only); raw model until 1,000 earlier reviews; repair (non-decreasing in S, Easy within Good or Easy within recalled, each timed event at most the raw P(set)). Grade-only P(set) is not recalibrated. Reliable = ECE (20 equal-mass bins) below 0.01 and LogLoss below every baseline of SM120 (not recalibrated), each difference with the 95% CI (2,000 user bootstraps, seed 0, review-weighted) below 0 and at least 0.05%.

## Verdict per model (pre-registered rules)

| model | go | 2-10 s cells reliable raw / recalibrated (of 21) | Good or Easy within 4 s reliable raw / recalibrated | G1 all 21 | G2 4 s better than raw | G3 no cell worse | G4 P(Good or Easy), P(Easy) | rows recalibrated |
|---|---|---|---|---|---|---|---|---|
| the six-layer Tiny two-head model with session inputs and one extra pass (SM183, SM197) | go | 12 / 21 | no / yes | yes | yes | yes | yes | 96.2% |
| the six-layer Tiny Instant-Only model with session inputs and one extra pass (SM183, SM189) | go | 14 / 21 | no / yes | yes | yes | yes | yes | 96.2% |
| the Small two-head model with session inputs and one extra pass (SM185, SM195) | go | 14 / 21 | no / yes | yes | yes | yes | yes | 96.2% |
| the Small Instant-Only model with session inputs and one extra pass (SM185, SM197) | go | 14 / 21 | no / yes | yes | yes | yes | yes | 96.2% |
| the Big two-head model with session inputs (SM187) | go | 19 / 21 | yes / yes | yes | yes | yes | yes | 95.8% |
| the Big Instant-Only model with session inputs (SM188) | go | 21 / 21 | yes / yes | yes | yes | yes | yes | 95.8% |

## Good or Easy within 4 s (answered within 4 s, reading the back included)

| model | ECE raw / recalibrated | LogLoss raw / recalibrated | recalibrated vs raw | recalibrated vs (a) | recalibrated vs (b) | raw vs (a) | raw vs (b) |
|---|---|---|---|---|---|---|---|
| the six-layer Tiny two-head model with session inputs and one extra pass (SM183, SM197) | 0.0156 / 0.0011 | 0.3472 / 0.3430 | -0.0042 [-0.0048, -0.0037] (-1.22%) | -0.0913 [-0.0984, -0.0845] (-21.02%) | -0.1428 [-0.1518, -0.1345] (-29.40%) | -0.0871 [-0.0940, -0.0805] (-20.04%) | -0.1386 [-0.1474, -0.1304] (-28.52%) |
| the six-layer Tiny Instant-Only model with session inputs and one extra pass (SM183, SM189) | 0.0141 / 0.0021 | 0.3454 / 0.3415 | -0.0039 [-0.0045, -0.0033] (-1.13%) | -0.0926 [-0.0996, -0.0858] (-21.32%) | -0.1443 [-0.1534, -0.1359] (-29.71%) | -0.0887 [-0.0957, -0.0821] (-20.42%) | -0.1404 [-0.1495, -0.1322] (-28.90%) |
| the Small two-head model with session inputs and one extra pass (SM185, SM195) | 0.0137 / 0.0008 | 0.3404 / 0.3373 | -0.0031 [-0.0036, -0.0027] (-0.92%) | -0.0963 [-0.1035, -0.0895] (-22.21%) | -0.1485 [-0.1576, -0.1400] (-30.57%) | -0.0932 [-0.1003, -0.0864] (-21.49%) | -0.1454 [-0.1544, -0.1369] (-29.92%) |
| the Small Instant-Only model with session inputs and one extra pass (SM185, SM197) | 0.0125 / 0.0013 | 0.3387 / 0.3356 | -0.0030 [-0.0036, -0.0025] (-0.90%) | -0.0976 [-0.1049, -0.0907] (-22.54%) | -0.1502 [-0.1593, -0.1417] (-30.91%) | -0.0946 [-0.1018, -0.0878] (-21.84%) | -0.1471 [-0.1563, -0.1388] (-30.29%) |
| the Big two-head model with session inputs (SM187) | 0.0060 / 0.0010 | 0.3326 / 0.3306 | -0.0021 [-0.0024, -0.0018] (-0.63%) | -0.0980 [-0.1054, -0.0907] (-22.86%) | -0.1480 [-0.1573, -0.1386] (-30.93%) | -0.0959 [-0.1033, -0.0887] (-22.38%) | -0.1460 [-0.1551, -0.1365] (-30.50%) |
| the Big Instant-Only model with session inputs (SM188) | 0.0057 / 0.0008 | 0.3311 / 0.3291 | -0.0020 [-0.0023, -0.0017] (-0.60%) | -0.0992 [-0.1066, -0.0919] (-23.15%) | -0.1495 [-0.1588, -0.1400] (-31.23%) | -0.0972 [-0.1045, -0.0899] (-22.69%) | -0.1475 [-0.1567, -0.1379] (-30.81%) |

## Where each timed event is reliable (values of S), raw -> recalibrated

| model | Good or Easy within S s | recalled within S s | Easy within S s |
|---|---|---|---|
| the six-layer Tiny two-head model with session inputs and one extra pass (SM183, SM197) | 6 s, 8 s, 10 s, 15 s, 20 s, 30 s -> 2 s, 3 s, 4 s, 5 s, 6 s, 8 s, 10 s, 15 s, 20 s, 30 s | 8 s, 10 s, 15 s, 20 s, 30 s -> 2 s, 3 s, 4 s, 5 s, 6 s, 8 s, 10 s, 15 s, 20 s, 30 s | 2 s, 3 s, 4 s, 5 s, 6 s, 8 s, 10 s, 15 s, 20 s, 30 s -> 2 s, 3 s, 4 s, 5 s, 6 s, 8 s, 10 s, 15 s, 20 s, 30 s |
| the six-layer Tiny Instant-Only model with session inputs and one extra pass (SM183, SM189) | 5 s, 6 s, 8 s, 10 s, 15 s, 20 s, 30 s -> 2 s, 3 s, 4 s, 5 s, 6 s, 8 s, 10 s, 15 s, 20 s, 30 s | 6 s, 8 s, 10 s, 15 s, 20 s, 30 s -> 2 s, 3 s, 4 s, 5 s, 6 s, 8 s, 10 s, 15 s, 20 s, 30 s | 2 s, 3 s, 4 s, 5 s, 6 s, 8 s, 10 s, 15 s, 20 s, 30 s -> 2 s, 3 s, 4 s, 5 s, 6 s, 8 s, 10 s, 15 s, 20 s, 30 s |
| the Small two-head model with session inputs and one extra pass (SM185, SM195) | 5 s, 6 s, 8 s, 10 s, 15 s, 20 s, 30 s -> 2 s, 3 s, 4 s, 5 s, 6 s, 8 s, 10 s, 15 s, 20 s, 30 s | 6 s, 8 s, 10 s, 15 s, 20 s, 30 s -> 2 s, 3 s, 4 s, 5 s, 6 s, 8 s, 10 s, 15 s, 20 s, 30 s | 2 s, 3 s, 4 s, 5 s, 6 s, 8 s, 10 s, 15 s, 20 s, 30 s -> 2 s, 3 s, 4 s, 5 s, 6 s, 8 s, 10 s, 15 s, 20 s, 30 s |
| the Small Instant-Only model with session inputs and one extra pass (SM185, SM197) | 5 s, 6 s, 8 s, 10 s, 15 s, 20 s, 30 s -> 2 s, 3 s, 4 s, 5 s, 6 s, 8 s, 10 s, 15 s, 20 s, 30 s | 6 s, 8 s, 10 s, 15 s, 20 s, 30 s -> 2 s, 3 s, 4 s, 5 s, 6 s, 8 s, 10 s, 15 s, 20 s, 30 s | 2 s, 3 s, 4 s, 5 s, 6 s, 8 s, 10 s, 15 s, 20 s, 30 s -> 2 s, 3 s, 4 s, 5 s, 6 s, 8 s, 10 s, 15 s, 20 s, 30 s |
| the Big two-head model with session inputs (SM187) | 2 s, 3 s, 4 s, 5 s, 6 s, 8 s, 15 s, 20 s, 30 s -> 2 s, 3 s, 4 s, 5 s, 6 s, 8 s, 10 s, 15 s, 20 s, 30 s | 2 s, 3 s, 4 s, 5 s, 6 s, 8 s, 15 s, 20 s, 30 s -> 2 s, 3 s, 4 s, 5 s, 6 s, 8 s, 10 s, 15 s, 20 s, 30 s | 2 s, 3 s, 4 s, 5 s, 6 s, 8 s, 10 s, 15 s, 20 s, 30 s -> 2 s, 3 s, 4 s, 5 s, 6 s, 8 s, 10 s, 15 s, 20 s, 30 s |
| the Big Instant-Only model with session inputs (SM188) | 2 s, 3 s, 4 s, 5 s, 6 s, 8 s, 10 s, 15 s, 20 s, 30 s -> 2 s, 3 s, 4 s, 5 s, 6 s, 8 s, 10 s, 15 s, 20 s, 30 s | 2 s, 3 s, 4 s, 5 s, 6 s, 8 s, 10 s, 15 s, 20 s, 30 s -> 2 s, 3 s, 4 s, 5 s, 6 s, 8 s, 10 s, 15 s, 20 s, 30 s | 2 s, 3 s, 4 s, 5 s, 6 s, 8 s, 10 s, 15 s, 20 s, 30 s -> 2 s, 3 s, 4 s, 5 s, 6 s, 8 s, 10 s, 15 s, 20 s, 30 s |

## ECE per S, raw -> recalibrated (Good or Easy within S s)

| model | 2 s | 3 s | 4 s | 5 s | 6 s | 8 s | 10 s | 15 s | 20 s | 30 s |
|---|---|---|---|---|---|---|---|---|---|---|
| the six-layer Tiny two-head model with session inputs and one extra pass (SM183, SM197) | 0.0148 -> 0.0012 | 0.0164 -> 0.0017 | 0.0156 -> 0.0011 | 0.0107 -> 0.0013 | 0.0087 -> 0.0010 | 0.0046 -> 0.0009 | 0.0045 -> 0.0010 | 0.0021 -> 0.0011 | 0.0025 -> 0.0017 | 0.0019 -> 0.0019 |
| the six-layer Tiny Instant-Only model with session inputs and one extra pass (SM183, SM189) | 0.0143 -> 0.0013 | 0.0155 -> 0.0019 | 0.0141 -> 0.0021 | 0.0098 -> 0.0021 | 0.0072 -> 0.0016 | 0.0028 -> 0.0012 | 0.0032 -> 0.0015 | 0.0055 -> 0.0016 | 0.0042 -> 0.0020 | 0.0021 -> 0.0020 |
| the Small two-head model with session inputs and one extra pass (SM185, SM195) | 0.0145 -> 0.0012 | 0.0146 -> 0.0012 | 0.0137 -> 0.0008 | 0.0088 -> 0.0011 | 0.0069 -> 0.0012 | 0.0031 -> 0.0011 | 0.0031 -> 0.0014 | 0.0022 -> 0.0008 | 0.0011 -> 0.0012 | 0.0010 -> 0.0016 |
| the Small Instant-Only model with session inputs and one extra pass (SM185, SM197) | 0.0136 -> 0.0012 | 0.0137 -> 0.0013 | 0.0125 -> 0.0013 | 0.0093 -> 0.0016 | 0.0075 -> 0.0018 | 0.0040 -> 0.0013 | 0.0042 -> 0.0015 | 0.0030 -> 0.0009 | 0.0016 -> 0.0013 | 0.0015 -> 0.0018 |
| the Big two-head model with session inputs (SM187) | 0.0053 -> 0.0006 | 0.0073 -> 0.0009 | 0.0060 -> 0.0010 | 0.0066 -> 0.0011 | 0.0068 -> 0.0013 | 0.0086 -> 0.0012 | 0.0103 -> 0.0012 | 0.0075 -> 0.0012 | 0.0070 -> 0.0013 | 0.0071 -> 0.0024 |
| the Big Instant-Only model with session inputs (SM188) | 0.0051 -> 0.0009 | 0.0070 -> 0.0012 | 0.0057 -> 0.0008 | 0.0063 -> 0.0016 | 0.0052 -> 0.0008 | 0.0067 -> 0.0005 | 0.0086 -> 0.0010 | 0.0058 -> 0.0013 | 0.0053 -> 0.0010 | 0.0054 -> 0.0021 |

## Grade only: P(Good or Easy) and P(Easy) (shipped raw; diagnostic: recalibrated too)

| model | event | ECE raw | raw vs (b) | reliable raw | ECE recalibrated (diagnostic) | recalibrated vs raw (diagnostic) |
|---|---|---|---|---|---|---|
| the six-layer Tiny two-head model with session inputs and one extra pass (SM183, SM197) | Good or Easy | 0.0012 | -0.1795 [-0.1940, -0.1655] (-32.91%) | yes | 0.0004 | -0.0000 [-0.0000, +0.0000] (-0.00%) |
| the six-layer Tiny two-head model with session inputs and one extra pass (SM183, SM197) | Easy | 0.0004 | -0.0989 [-0.1112, -0.0871] (-49.47%) | yes | 0.0003 | +0.0000 [-0.0000, +0.0000] (+0.01%) |
| the six-layer Tiny Instant-Only model with session inputs and one extra pass (SM183, SM189) | Good or Easy | 0.0022 | -0.1808 [-0.1953, -0.1668] (-33.15%) | yes | 0.0004 | -0.0000 [-0.0000, +0.0000] (-0.00%) |
| the six-layer Tiny Instant-Only model with session inputs and one extra pass (SM183, SM189) | Easy | 0.0003 | -0.0993 [-0.1117, -0.0876] (-49.72%) | yes | 0.0003 | +0.0000 [+0.0000, +0.0000] (+0.02%) |
| the Small two-head model with session inputs and one extra pass (SM185, SM195) | Good or Easy | 0.0006 | -0.1820 [-0.1965, -0.1679] (-33.36%) | yes | 0.0003 | +0.0000 [+0.0000, +0.0000] (+0.01%) |
| the Small two-head model with session inputs and one extra pass (SM185, SM195) | Easy | 0.0002 | -0.0999 [-0.1123, -0.0880] (-49.97%) | yes | 0.0002 | +0.0000 [+0.0000, +0.0000] (+0.03%) |
| the Small Instant-Only model with session inputs and one extra pass (SM185, SM197) | Good or Easy | 0.0012 | -0.1833 [-0.1978, -0.1691] (-33.59%) | yes | 0.0002 | +0.0000 [+0.0000, +0.0000] (+0.01%) |
| the Small Instant-Only model with session inputs and one extra pass (SM185, SM197) | Easy | 0.0002 | -0.1004 [-0.1129, -0.0885] (-50.25%) | yes | 0.0002 | +0.0000 [+0.0000, +0.0001] (+0.04%) |
| the Big two-head model with session inputs (SM187) | Good or Easy | 0.0010 | -0.1803 [-0.1914, -0.1686] (-32.92%) | yes | 0.0004 | +0.0000 [+0.0000, +0.0000] (+0.01%) |
| the Big two-head model with session inputs (SM187) | Easy | 0.0003 | -0.1020 [-0.1142, -0.0912] (-50.02%) | yes | 0.0003 | +0.0000 [+0.0000, +0.0001] (+0.04%) |
| the Big Instant-Only model with session inputs (SM188) | Good or Easy | 0.0011 | -0.1813 [-0.1924, -0.1696] (-33.11%) | yes | 0.0004 | +0.0001 [+0.0000, +0.0001] (+0.01%) |
| the Big Instant-Only model with session inputs (SM188) | Easy | 0.0003 | -0.1023 [-0.1145, -0.0915] (-50.19%) | yes | 0.0003 | +0.0000 [+0.0000, +0.0001] (+0.04%) |

## Coverage and fits

| model | users | rows | recalibrated rows | users with recalibration | refits | identity fits | clamped fits | repair changed | dump equals SM120 |
|---|---|---|---|---|---|---|---|---|---|
| the six-layer Tiny two-head model with session inputs and one extra pass (SM183, SM197) | 722 | 30,093,623 | 28,949,746 (96.2%) | 722 | 49,203 | 185,862 | 93 | 20.34% | yes |
| the six-layer Tiny Instant-Only model with session inputs and one extra pass (SM183, SM189) | 722 | 30,093,623 | 28,949,746 (96.2%) | 722 | 49,203 | 185,862 | 80 | 20.20% | yes |
| the Small two-head model with session inputs and one extra pass (SM185, SM195) | 722 | 30,093,623 | 28,949,746 (96.2%) | 722 | 49,203 | 185,862 | 54 | 19.41% | yes |
| the Small Instant-Only model with session inputs and one extra pass (SM185, SM197) | 722 | 30,093,623 | 28,949,746 (96.2%) | 722 | 49,203 | 185,862 | 47 | 19.32% | yes |
| the Big two-head model with session inputs (SM187) | 710 | 26,348,231 | 25,240,539 (95.8%) | 710 | 46,940 | 180,226 | 49 | 20.70% | yes |
| the Big Instant-Only model with session inputs (SM188) | 710 | 26,348,231 | 25,240,539 (95.8%) | 710 | 46,940 | 180,226 | 66 | 20.67% | yes |

Every per-S number, the sensitivity arm (5,000-review minimum), the arm before the repair and the recalibrated-rows-only comparison are in `sm125-result.json`.
