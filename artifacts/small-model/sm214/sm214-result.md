# Answer-time head for the SM209 arm X2 Tiny two-head (SM214, SM200 recipe): result

An answer-time head (the answer-time head on richer frozen features (SM82c) recipe) trained alone on each frozen family model, on show-time inputs with same-day reviews included, then scored on the 732 set (722 users), show-time inputs, leak-free. Pre-registered rules: `design.md`. Answer time = front + back together, from the moment the question is shown to the moment a grade button is pressed, capped at the maximum answer seconds; recall within S s = recalled (Hard, Good or Easy) and answered within S s, reading the back included.

## Gate per head (grade unchanged bitwise on 5 users; the head beats both answer-time baselines, CI clear of zero)

| model | users | grade unchanged | time LogLoss (head / ablation / card's last / user median) | head vs user median | mean abs ln error (head / user median) | gate |
|---|---|---|---|---|---|---|
| the six-layer Tiny two-head model with session inputs, session-aware teacher and a curve-weighted extra pass (SM207 arm T, SM209 arm X2) | 722 | True | 1.9096 / 2.0413 / 2.4751 / 2.3849 | -0.4753 [-0.5032, -0.4513] (-19.9%) | 0.4852 / 0.6533 | pass |

Same numbers on the later-day subset (the rows of the earlier answer-time heads, SM82 rule), for comparison with the shipped head of the show-time retrain (SM92) (gated at 1.9580 on normal inputs):

| model | rows | head | card's last | user median | shipped head |
|---|---|---|---|---|---|
| the six-layer Tiny two-head model with session inputs, session-aware teacher and a curve-weighted extra pass (SM207 arm T, SM209 arm X2) | 21,585,938 | 1.8948 | 2.4691 | 2.3652 |  |

## P(recall within S seconds)

p = sum over Hard, Good, Easy of P(grade) x P(t <= S | grade); label: grade >= Hard and recorded time <= S. Baseline (a): the model's own P(grade) x the user's running share of earlier answers of that grade under S; baseline (b): the user's running rate of the event. LogLoss deltas are head minus baseline, review-weighted, 95% CI from 2,000 user bootstraps (seed 0).

### the six-layer Tiny two-head model with session inputs, session-aware teacher and a curve-weighted extra pass (SM207 arm T, SM209 arm X2)

| S | rows | event rate | LogLoss head | (a) | (b) | head vs (a) | head vs (b) | Brier head | ECE head | ECE (a) | AUC head | AUC (a) | AUC (b) | reliable |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 s | 30,093,623 | 0.199 | 0.3033 | 0.4023 | 0.4268 | -0.0990 [-0.1078, -0.0908] (-24.6%) | -0.1235 [-0.1339, -0.1139] (-28.9%) | 0.0947 | 0.0205 | 0.0305 | 0.8986 | 0.8027 | 0.7664 | no |
| 5 s | 30,093,623 | 0.366 | 0.4297 | 0.5414 | 0.5789 | -0.1117 [-0.1193, -0.1046] (-20.6%) | -0.1492 [-0.1571, -0.1414] (-25.8%) | 0.1403 | 0.0145 | 0.0300 | 0.8699 | 0.7755 | 0.7273 | no |
| 8 s | 30,093,623 | 0.518 | 0.4689 | 0.5694 | 0.6182 | -0.1005 [-0.1075, -0.0936] (-17.6%) | -0.1493 [-0.1560, -0.1423] (-24.1%) | 0.1544 | 0.0063 | 0.0228 | 0.8559 | 0.7725 | 0.7115 | yes |
| 10 s | 30,093,623 | 0.580 | 0.4664 | 0.5566 | 0.6103 | -0.0902 [-0.0969, -0.0839] (-16.2%) | -0.1439 [-0.1506, -0.1370] (-23.6%) | 0.1530 | 0.0059 | 0.0189 | 0.8520 | 0.7752 | 0.7069 | yes |
| 15 s | 30,093,623 | 0.670 | 0.4427 | 0.5128 | 0.5749 | -0.0701 [-0.0762, -0.0641] (-13.7%) | -0.1322 [-0.1386, -0.1255] (-23.0%) | 0.1436 | 0.0045 | 0.0131 | 0.8473 | 0.7831 | 0.6993 | yes |
| 20 s | 30,093,623 | 0.717 | 0.4179 | 0.4764 | 0.5439 | -0.0585 [-0.0643, -0.0530] (-12.3%) | -0.1260 [-0.1326, -0.1192] (-23.2%) | 0.1341 | 0.0030 | 0.0106 | 0.8474 | 0.7909 | 0.6952 | yes |
| 30 s | 30,093,623 | 0.769 | 0.3782 | 0.4192 | 0.4949 | -0.0411 [-0.0468, -0.0352] (-9.8%) | -0.1167 [-0.1242, -0.1090] (-23.6%) | 0.1194 | 0.0014 | 0.0092 | 0.8511 | 0.8089 | 0.6954 | yes |

Reliable at every S (ECE < 0.01 and LogLoss below both baselines, CI clear of zero): **no**.

## Reliability tables (head, 20 equal-mass bins: rows, mean predicted, observed)

In `sm117-result.json` (`<model>.rus.<S>.predictors.model.reliability`); the largest bin gap per S is below.

| model | 3 s | 5 s | 8 s | 10 s | 15 s | 20 s | 30 s |
|---|---|---|---|---|---|---|---|
| the six-layer Tiny two-head model with session inputs, session-aware teacher and a curve-weighted extra pass (SM207 arm T, SM209 arm X2) | 0.079 | 0.039 | 0.010 | 0.014 | 0.013 | 0.014 | 0.008 |
