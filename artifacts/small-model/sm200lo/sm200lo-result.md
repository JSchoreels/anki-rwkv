# Answer-time heads for the labels-only Instant-Only models (SM200 recipe): result

An answer-time head (the answer-time head on richer frozen features (SM82c) recipe) trained alone on each frozen family model, on show-time inputs with same-day reviews included, then scored on the 732 set (722 users), show-time inputs, leak-free. Pre-registered rules: `design.md`. Answer time = front + back together, from the moment the question is shown to the moment a grade button is pressed, capped at the maximum answer seconds; recall within S s = recalled (Hard, Good or Easy) and answered within S s, reading the back included.

## Gate per head (grade unchanged bitwise on 5 users; the head beats both answer-time baselines, CI clear of zero)

| model | users | grade unchanged | time LogLoss (head / ablation / card's last / user median) | head vs user median | mean abs ln error (head / user median) | gate |
|---|---|---|---|---|---|---|
| the six-layer Tiny Instant-Only model with session inputs cooled down without the teacher (SM204 arm I) | 722 | True | 1.9039 / 2.0413 / 2.4751 / 2.3849 | -0.4810 [-0.5088, -0.4571] (-20.2%) | 0.4825 / 0.6533 | pass |
| the Small Instant-Only model with session inputs cooled down without the teacher (SM205) | 722 | True | 1.8739 / 2.0420 / 2.4751 / 2.3849 | -0.5111 [-0.5395, -0.4863] (-21.4%) | 0.4738 / 0.6533 | pass |

Same numbers on the later-day subset (the rows of the earlier answer-time heads, SM82 rule), for comparison with the shipped head of the show-time retrain (SM92) (gated at 1.9580 on normal inputs):

| model | rows | head | card's last | user median | shipped head |
|---|---|---|---|---|---|
| the six-layer Tiny Instant-Only model with session inputs cooled down without the teacher (SM204 arm I) | 21,585,938 | 1.8893 | 2.4691 | 2.3652 |  |
| the Small Instant-Only model with session inputs cooled down without the teacher (SM205) | 21,585,938 | 1.8584 | 2.4691 | 2.3652 |  |

## P(recall within S seconds)

p = sum over Hard, Good, Easy of P(grade) x P(t <= S | grade); label: grade >= Hard and recorded time <= S. Baseline (a): the model's own P(grade) x the user's running share of earlier answers of that grade under S; baseline (b): the user's running rate of the event. LogLoss deltas are head minus baseline, review-weighted, 95% CI from 2,000 user bootstraps (seed 0).

### the six-layer Tiny Instant-Only model with session inputs cooled down without the teacher (SM204 arm I)

| S | rows | event rate | LogLoss head | (a) | (b) | head vs (a) | head vs (b) | Brier head | ECE head | ECE (a) | AUC head | AUC (a) | AUC (b) | reliable |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 s | 30,093,623 | 0.199 | 0.3016 | 0.4022 | 0.4268 | -0.1006 [-0.1095, -0.0924] (-25.0%) | -0.1252 [-0.1358, -0.1156] (-29.3%) | 0.0942 | 0.0180 | 0.0303 | 0.8996 | 0.8027 | 0.7664 | no |
| 5 s | 30,093,623 | 0.366 | 0.4271 | 0.5413 | 0.5789 | -0.1142 [-0.1217, -0.1068] (-21.1%) | -0.1518 [-0.1598, -0.1439] (-26.2%) | 0.1394 | 0.0123 | 0.0297 | 0.8714 | 0.7756 | 0.7273 | no |
| 8 s | 30,093,623 | 0.518 | 0.4663 | 0.5692 | 0.6182 | -0.1029 [-0.1100, -0.0959] (-18.1%) | -0.1519 [-0.1587, -0.1448] (-24.6%) | 0.1535 | 0.0041 | 0.0227 | 0.8576 | 0.7726 | 0.7115 | yes |
| 10 s | 30,093,623 | 0.580 | 0.4641 | 0.5564 | 0.6103 | -0.0923 [-0.0992, -0.0859] (-16.6%) | -0.1462 [-0.1529, -0.1393] (-24.0%) | 0.1522 | 0.0044 | 0.0187 | 0.8534 | 0.7754 | 0.7069 | yes |
| 15 s | 30,093,623 | 0.670 | 0.4412 | 0.5125 | 0.5749 | -0.0713 [-0.0774, -0.0653] (-13.9%) | -0.1337 [-0.1402, -0.1269] (-23.2%) | 0.1431 | 0.0064 | 0.0134 | 0.8485 | 0.7833 | 0.6993 | yes |
| 20 s | 30,093,623 | 0.717 | 0.4169 | 0.4762 | 0.5439 | -0.0593 [-0.0652, -0.0538] (-12.4%) | -0.1270 [-0.1337, -0.1203] (-23.4%) | 0.1337 | 0.0053 | 0.0109 | 0.8483 | 0.7911 | 0.6952 | yes |
| 30 s | 30,093,623 | 0.769 | 0.3773 | 0.4190 | 0.4949 | -0.0416 [-0.0474, -0.0358] (-9.9%) | -0.1175 [-0.1250, -0.1099] (-23.8%) | 0.1191 | 0.0027 | 0.0097 | 0.8518 | 0.8092 | 0.6954 | yes |

Reliable at every S (ECE < 0.01 and LogLoss below both baselines, CI clear of zero): **no**.

### the Small Instant-Only model with session inputs cooled down without the teacher (SM205)

| S | rows | event rate | LogLoss head | (a) | (b) | head vs (a) | head vs (b) | Brier head | ECE head | ECE (a) | AUC head | AUC (a) | AUC (b) | reliable |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 s | 30,093,623 | 0.199 | 0.2930 | 0.4019 | 0.4268 | -0.1089 [-0.1180, -0.1004] (-27.1%) | -0.1338 [-0.1446, -0.1239] (-31.4%) | 0.0916 | 0.0140 | 0.0304 | 0.9059 | 0.8032 | 0.7664 | no |
| 5 s | 30,093,623 | 0.366 | 0.4185 | 0.5407 | 0.5789 | -0.1222 [-0.1302, -0.1145] (-22.6%) | -0.1604 [-0.1687, -0.1523] (-27.7%) | 0.1365 | 0.0100 | 0.0299 | 0.8769 | 0.7763 | 0.7273 | no |
| 8 s | 30,093,623 | 0.518 | 0.4589 | 0.5684 | 0.6182 | -0.1095 [-0.1168, -0.1021] (-19.3%) | -0.1593 [-0.1663, -0.1519] (-25.8%) | 0.1508 | 0.0047 | 0.0228 | 0.8621 | 0.7734 | 0.7115 | yes |
| 10 s | 30,093,623 | 0.580 | 0.4574 | 0.5555 | 0.6103 | -0.0981 [-0.1053, -0.0913] (-17.6%) | -0.1529 [-0.1599, -0.1455] (-25.1%) | 0.1498 | 0.0049 | 0.0187 | 0.8577 | 0.7763 | 0.7069 | yes |
| 15 s | 30,093,623 | 0.670 | 0.4354 | 0.5115 | 0.5749 | -0.0761 [-0.0827, -0.0699] (-14.9%) | -0.1395 [-0.1462, -0.1325] (-24.3%) | 0.1410 | 0.0032 | 0.0131 | 0.8524 | 0.7843 | 0.6993 | yes |
| 20 s | 30,093,623 | 0.717 | 0.4116 | 0.4750 | 0.5439 | -0.0634 [-0.0697, -0.0578] (-13.4%) | -0.1323 [-0.1392, -0.1254] (-24.3%) | 0.1318 | 0.0021 | 0.0105 | 0.8521 | 0.7922 | 0.6952 | yes |
| 30 s | 30,093,623 | 0.769 | 0.3736 | 0.4177 | 0.4949 | -0.0441 [-0.0505, -0.0377] (-10.6%) | -0.1213 [-0.1292, -0.1130] (-24.5%) | 0.1178 | 0.0013 | 0.0091 | 0.8549 | 0.8103 | 0.6954 | yes |

Reliable at every S (ECE < 0.01 and LogLoss below both baselines, CI clear of zero): **no**.

## Reliability tables (head, 20 equal-mass bins: rows, mean predicted, observed)

In `sm117-result.json` (`<model>.rus.<S>.predictors.model.reliability`); the largest bin gap per S is below.

| model | 3 s | 5 s | 8 s | 10 s | 15 s | 20 s | 30 s |
|---|---|---|---|---|---|---|---|
| the six-layer Tiny Instant-Only model with session inputs cooled down without the teacher (SM204 arm I) | 0.075 | 0.035 | 0.008 | 0.012 | 0.016 | 0.022 | 0.012 |
| the Small Instant-Only model with session inputs cooled down without the teacher (SM205) | 0.054 | 0.025 | 0.009 | 0.011 | 0.007 | 0.013 | 0.007 |
