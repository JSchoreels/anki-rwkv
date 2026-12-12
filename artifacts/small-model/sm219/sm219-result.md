# Answer-time heads for the SM217 recall-weighted Tiny pair (SM219, SM200 recipe): result

An answer-time head (the answer-time head on richer frozen features (SM82c) recipe) trained alone on each frozen family model, on show-time inputs with same-day reviews included, then scored on the 732 set (722 users), show-time inputs, leak-free. Pre-registered rules: `design.md`. Answer time = front + back together, from the moment the question is shown to the moment a grade button is pressed, capped at the maximum answer seconds; recall within S s = recalled (Hard, Good or Easy) and answered within S s, reading the back included.

## Gate per head (grade unchanged bitwise on 5 users; the head beats both answer-time baselines, CI clear of zero)

| model | users | grade unchanged | time LogLoss (head / ablation / card's last / user median) | head vs user median | mean abs ln error (head / user median) | gate |
|---|---|---|---|---|---|---|
| the six-layer Tiny two-head model with session inputs, session-aware teacher, a curve-weighted extra pass and a recall-weighted extra pass at K 0.2 (SM209 arm X2, SM217 thk2 seed 2026) | 722 | True | 1.9094 / 2.0413 / 2.4751 / 2.3849 | -0.4756 [-0.5030, -0.4516] (-19.9%) | 0.4853 / 0.6533 | pass |
| the six-layer Tiny Instant-Only model with session inputs cooled down without the teacher and a binary-recall-loss extra pass, K 0 (SM204 arm I, SM217 tk0 seed 2026) | 722 | True | 1.9025 / 2.0413 / 2.4751 / 2.3849 | -0.4824 [-0.5102, -0.4585] (-20.2%) | 0.4823 / 0.6533 | pass |

Same numbers on the later-day subset (the rows of the earlier answer-time heads, SM82 rule), for comparison with the shipped head of the show-time retrain (SM92) (gated at 1.9580 on normal inputs):

| model | rows | head | card's last | user median | shipped head |
|---|---|---|---|---|---|
| the six-layer Tiny two-head model with session inputs, session-aware teacher, a curve-weighted extra pass and a recall-weighted extra pass at K 0.2 (SM209 arm X2, SM217 thk2 seed 2026) | 21,585,938 | 1.8948 | 2.4691 | 2.3652 |  |
| the six-layer Tiny Instant-Only model with session inputs cooled down without the teacher and a binary-recall-loss extra pass, K 0 (SM204 arm I, SM217 tk0 seed 2026) | 21,585,938 | 1.8884 | 2.4691 | 2.3652 |  |

## P(recall within S seconds)

p = sum over Hard, Good, Easy of P(grade) x P(t <= S | grade); label: grade >= Hard and recorded time <= S. Baseline (a): the model's own P(grade) x the user's running share of earlier answers of that grade under S; baseline (b): the user's running rate of the event. LogLoss deltas are head minus baseline, review-weighted, 95% CI from 2,000 user bootstraps (seed 0).

### the six-layer Tiny two-head model with session inputs, session-aware teacher, a curve-weighted extra pass and a recall-weighted extra pass at K 0.2 (SM209 arm X2, SM217 thk2 seed 2026)

| S | rows | event rate | LogLoss head | (a) | (b) | head vs (a) | head vs (b) | Brier head | ECE head | ECE (a) | AUC head | AUC (a) | AUC (b) | reliable |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 s | 30,093,623 | 0.199 | 0.3032 | 0.4023 | 0.4268 | -0.0991 [-0.1079, -0.0909] (-24.6%) | -0.1236 [-0.1340, -0.1140] (-28.9%) | 0.0947 | 0.0198 | 0.0305 | 0.8986 | 0.8027 | 0.7664 | no |
| 5 s | 30,093,623 | 0.366 | 0.4295 | 0.5415 | 0.5789 | -0.1119 [-0.1194, -0.1046] (-20.7%) | -0.1494 [-0.1573, -0.1415] (-25.8%) | 0.1402 | 0.0140 | 0.0300 | 0.8700 | 0.7755 | 0.7273 | no |
| 8 s | 30,093,623 | 0.518 | 0.4687 | 0.5694 | 0.6182 | -0.1007 [-0.1077, -0.0938] (-17.7%) | -0.1495 [-0.1562, -0.1425] (-24.2%) | 0.1543 | 0.0058 | 0.0228 | 0.8561 | 0.7725 | 0.7115 | yes |
| 10 s | 30,093,623 | 0.580 | 0.4662 | 0.5566 | 0.6103 | -0.0904 [-0.0973, -0.0841] (-16.2%) | -0.1442 [-0.1508, -0.1372] (-23.6%) | 0.1530 | 0.0052 | 0.0188 | 0.8521 | 0.7752 | 0.7069 | yes |
| 15 s | 30,093,623 | 0.670 | 0.4424 | 0.5128 | 0.5749 | -0.0704 [-0.0765, -0.0645] (-13.7%) | -0.1325 [-0.1389, -0.1258] (-23.1%) | 0.1435 | 0.0035 | 0.0130 | 0.8476 | 0.7831 | 0.6993 | yes |
| 20 s | 30,093,623 | 0.717 | 0.4177 | 0.4764 | 0.5439 | -0.0587 [-0.0646, -0.0533] (-12.3%) | -0.1263 [-0.1329, -0.1195] (-23.2%) | 0.1340 | 0.0023 | 0.0106 | 0.8476 | 0.7909 | 0.6952 | yes |
| 30 s | 30,093,623 | 0.769 | 0.3782 | 0.4192 | 0.4949 | -0.0410 [-0.0469, -0.0350] (-9.8%) | -0.1167 [-0.1243, -0.1088] (-23.6%) | 0.1194 | 0.0012 | 0.0092 | 0.8511 | 0.8089 | 0.6954 | yes |

Reliable at every S (ECE < 0.01 and LogLoss below both baselines, CI clear of zero): **no**.

### the six-layer Tiny Instant-Only model with session inputs cooled down without the teacher and a binary-recall-loss extra pass, K 0 (SM204 arm I, SM217 tk0 seed 2026)

| S | rows | event rate | LogLoss head | (a) | (b) | head vs (a) | head vs (b) | Brier head | ECE head | ECE (a) | AUC head | AUC (a) | AUC (b) | reliable |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 s | 30,093,623 | 0.199 | 0.3015 | 0.4024 | 0.4268 | -0.1009 [-0.1096, -0.0926] (-25.1%) | -0.1252 [-0.1358, -0.1156] (-29.4%) | 0.0942 | 0.0185 | 0.0304 | 0.8998 | 0.8025 | 0.7664 | no |
| 5 s | 30,093,623 | 0.366 | 0.4269 | 0.5415 | 0.5789 | -0.1146 [-0.1222, -0.1073] (-21.2%) | -0.1521 [-0.1601, -0.1441] (-26.3%) | 0.1393 | 0.0124 | 0.0298 | 0.8716 | 0.7754 | 0.7273 | no |
| 8 s | 30,093,623 | 0.518 | 0.4661 | 0.5694 | 0.6182 | -0.1033 [-0.1104, -0.0963] (-18.1%) | -0.1521 [-0.1589, -0.1450] (-24.6%) | 0.1534 | 0.0051 | 0.0230 | 0.8577 | 0.7724 | 0.7115 | yes |
| 10 s | 30,093,623 | 0.580 | 0.4640 | 0.5565 | 0.6103 | -0.0926 [-0.0995, -0.0862] (-16.6%) | -0.1463 [-0.1531, -0.1393] (-24.0%) | 0.1522 | 0.0054 | 0.0189 | 0.8535 | 0.7753 | 0.7069 | yes |
| 15 s | 30,093,623 | 0.670 | 0.4410 | 0.5127 | 0.5749 | -0.0716 [-0.0777, -0.0656] (-14.0%) | -0.1338 [-0.1404, -0.1271] (-23.3%) | 0.1430 | 0.0070 | 0.0136 | 0.8486 | 0.7832 | 0.6993 | yes |
| 20 s | 30,093,623 | 0.717 | 0.4167 | 0.4762 | 0.5439 | -0.0595 [-0.0655, -0.0541] (-12.5%) | -0.1272 [-0.1338, -0.1205] (-23.4%) | 0.1337 | 0.0058 | 0.0111 | 0.8485 | 0.7910 | 0.6952 | yes |
| 30 s | 30,093,623 | 0.769 | 0.3771 | 0.4190 | 0.4949 | -0.0418 [-0.0475, -0.0361] (-10.0%) | -0.1177 [-0.1252, -0.1101] (-23.8%) | 0.1190 | 0.0026 | 0.0098 | 0.8519 | 0.8092 | 0.6954 | yes |

Reliable at every S (ECE < 0.01 and LogLoss below both baselines, CI clear of zero): **no**.

## Reliability tables (head, 20 equal-mass bins: rows, mean predicted, observed)

In `sm117-result.json` (`<model>.rus.<S>.predictors.model.reliability`); the largest bin gap per S is below.

| model | 3 s | 5 s | 8 s | 10 s | 15 s | 20 s | 30 s |
|---|---|---|---|---|---|---|---|
| the six-layer Tiny two-head model with session inputs, session-aware teacher, a curve-weighted extra pass and a recall-weighted extra pass at K 0.2 (SM209 arm X2, SM217 thk2 seed 2026) | 0.078 | 0.039 | 0.010 | 0.010 | 0.010 | 0.013 | 0.008 |
| the six-layer Tiny Instant-Only model with session inputs cooled down without the teacher and a binary-recall-loss extra pass, K 0 (SM204 arm I, SM217 tk0 seed 2026) | 0.077 | 0.033 | 0.012 | 0.018 | 0.021 | 0.022 | 0.013 |
