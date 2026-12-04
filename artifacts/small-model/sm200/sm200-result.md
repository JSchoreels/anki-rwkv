# Answer-time heads for the next family (SM200): result

An answer-time head (the answer-time head on richer frozen features (SM82c) recipe) trained alone on each frozen family model, on show-time inputs with same-day reviews included, then scored on the 732 set (722 users), show-time inputs, leak-free. Pre-registered rules: `design.md`. Answer time = front + back together, from the moment the question is shown to the moment a grade button is pressed, capped at the maximum answer seconds; recall within S s = recalled (Hard, Good or Easy) and answered within S s, reading the back included.

## Gate per head (grade unchanged bitwise on 5 users; the head beats both answer-time baselines, CI clear of zero)

| model | users | grade unchanged | time LogLoss (head / ablation / card's last / user median) | head vs user median | mean abs ln error (head / user median) | gate |
|---|---|---|---|---|---|---|
| the six-layer Tiny two-head model with session inputs and one extra pass (SM183, SM197) | 722 | True | 1.9123 / 2.0413 / 2.4751 / 2.3849 | -0.4726 [-0.5008, -0.4484] (-19.8%) | 0.4863 / 0.6533 | pass |
| the six-layer Tiny Instant-Only model with session inputs and one extra pass (SM183, SM189) | 722 | True | 1.9056 / 2.0413 / 2.4751 / 2.3849 | -0.4793 [-0.5076, -0.4553] (-20.1%) | 0.4829 / 0.6533 | pass |
| the Small two-head model with session inputs and one extra pass (SM185, SM195) | 722 | True | 1.8845 / 2.0420 / 2.4751 / 2.3849 | -0.5004 [-0.5290, -0.4758] (-21.0%) | 0.4772 / 0.6533 | pass |
| the Small Instant-Only model with session inputs and one extra pass (SM185, SM197) | 722 | True | 1.8770 / 2.0420 / 2.4751 / 2.3849 | -0.5080 [-0.5362, -0.4833] (-21.3%) | 0.4747 / 0.6533 | pass |
| the Big two-head model with session inputs (SM187) | 710 | True | 1.8837 / 2.0550 / 2.4812 / 2.3999 | -0.5162 [-0.5412, -0.4915] (-21.5%) | 0.4869 / 0.6603 | pass |
| the Big Instant-Only model with session inputs (SM188) | 710 | True | 1.8742 / 2.0550 / 2.4812 / 2.3999 | -0.5256 [-0.5514, -0.5004] (-21.9%) | 0.4837 / 0.6603 | pass |

Same numbers on the later-day subset (the rows of the earlier answer-time heads, SM82 rule), for comparison with the shipped head of the show-time retrain (SM92) (gated at 1.9580 on normal inputs):

| model | rows | head | card's last | user median | shipped head |
|---|---|---|---|---|---|
| the six-layer Tiny two-head model with session inputs and one extra pass (SM183, SM197) | 21,585,938 | 1.8981 | 2.4691 | 2.3652 |  |
| the six-layer Tiny Instant-Only model with session inputs and one extra pass (SM183, SM189) | 21,585,938 | 1.8913 | 2.4691 | 2.3652 |  |
| the Small two-head model with session inputs and one extra pass (SM185, SM195) | 21,585,938 | 1.8694 | 2.4691 | 2.3652 |  |
| the Small Instant-Only model with session inputs and one extra pass (SM185, SM197) | 21,585,938 | 1.8614 | 2.4691 | 2.3652 |  |
| the Big two-head model with session inputs (SM187) | 18,560,759 | 1.8664 | 2.4781 | 2.3790 |  |
| the Big Instant-Only model with session inputs (SM188) | 18,560,759 | 1.8566 | 2.4781 | 2.3790 |  |

## P(recall within S seconds)

p = sum over Hard, Good, Easy of P(grade) x P(t <= S | grade); label: grade >= Hard and recorded time <= S. Baseline (a): the model's own P(grade) x the user's running share of earlier answers of that grade under S; baseline (b): the user's running rate of the event. LogLoss deltas are head minus baseline, review-weighted, 95% CI from 2,000 user bootstraps (seed 0).

### the six-layer Tiny two-head model with session inputs and one extra pass (SM183, SM197)

| S | rows | event rate | LogLoss head | (a) | (b) | head vs (a) | head vs (b) | Brier head | ECE head | ECE (a) | AUC head | AUC (a) | AUC (b) | reliable |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 s | 30,093,623 | 0.199 | 0.3037 | 0.4023 | 0.4268 | -0.0986 [-0.1075, -0.0902] (-24.5%) | -0.1230 [-0.1335, -0.1133] (-28.8%) | 0.0948 | 0.0196 | 0.0305 | 0.8980 | 0.8027 | 0.7664 | no |
| 5 s | 30,093,623 | 0.366 | 0.4300 | 0.5415 | 0.5789 | -0.1115 [-0.1189, -0.1042] (-20.6%) | -0.1489 [-0.1568, -0.1410] (-25.7%) | 0.1403 | 0.0132 | 0.0300 | 0.8695 | 0.7754 | 0.7273 | no |
| 8 s | 30,093,623 | 0.518 | 0.4694 | 0.5696 | 0.6182 | -0.1002 [-0.1072, -0.0933] (-17.6%) | -0.1488 [-0.1555, -0.1418] (-24.1%) | 0.1546 | 0.0054 | 0.0228 | 0.8556 | 0.7723 | 0.7115 | yes |
| 10 s | 30,093,623 | 0.580 | 0.4670 | 0.5568 | 0.6103 | -0.0898 [-0.0966, -0.0835] (-16.1%) | -0.1433 [-0.1500, -0.1365] (-23.5%) | 0.1533 | 0.0049 | 0.0189 | 0.8515 | 0.7750 | 0.7069 | yes |
| 15 s | 30,093,623 | 0.670 | 0.4433 | 0.5131 | 0.5749 | -0.0697 [-0.0757, -0.0639] (-13.6%) | -0.1316 [-0.1380, -0.1249] (-22.9%) | 0.1439 | 0.0034 | 0.0130 | 0.8469 | 0.7828 | 0.6993 | yes |
| 20 s | 30,093,623 | 0.717 | 0.4186 | 0.4767 | 0.5439 | -0.0582 [-0.0640, -0.0528] (-12.2%) | -0.1254 [-0.1320, -0.1187] (-23.1%) | 0.1344 | 0.0027 | 0.0106 | 0.8470 | 0.7905 | 0.6952 | yes |
| 30 s | 30,093,623 | 0.769 | 0.3787 | 0.4196 | 0.4949 | -0.0408 [-0.0465, -0.0352] (-9.7%) | -0.1162 [-0.1236, -0.1085] (-23.5%) | 0.1196 | 0.0017 | 0.0091 | 0.8507 | 0.8086 | 0.6954 | yes |

Reliable at every S (ECE < 0.01 and LogLoss below both baselines, CI clear of zero): **no**.

### the six-layer Tiny Instant-Only model with session inputs and one extra pass (SM183, SM189)

| S | rows | event rate | LogLoss head | (a) | (b) | head vs (a) | head vs (b) | Brier head | ECE head | ECE (a) | AUC head | AUC (a) | AUC (b) | reliable |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 s | 30,093,623 | 0.199 | 0.3020 | 0.4023 | 0.4268 | -0.1003 [-0.1092, -0.0920] (-24.9%) | -0.1248 [-0.1355, -0.1151] (-29.2%) | 0.0942 | 0.0179 | 0.0303 | 0.8992 | 0.8027 | 0.7664 | no |
| 5 s | 30,093,623 | 0.366 | 0.4276 | 0.5414 | 0.5789 | -0.1138 [-0.1214, -0.1064] (-21.0%) | -0.1513 [-0.1594, -0.1434] (-26.1%) | 0.1395 | 0.0119 | 0.0296 | 0.8710 | 0.7755 | 0.7273 | no |
| 8 s | 30,093,623 | 0.518 | 0.4671 | 0.5693 | 0.6182 | -0.1022 [-0.1093, -0.0951] (-18.0%) | -0.1511 [-0.1579, -0.1440] (-24.4%) | 0.1537 | 0.0032 | 0.0227 | 0.8571 | 0.7725 | 0.7115 | yes |
| 10 s | 30,093,623 | 0.580 | 0.4649 | 0.5565 | 0.6103 | -0.0915 [-0.0985, -0.0851] (-16.4%) | -0.1454 [-0.1521, -0.1384] (-23.8%) | 0.1525 | 0.0035 | 0.0186 | 0.8529 | 0.7753 | 0.7069 | yes |
| 15 s | 30,093,623 | 0.670 | 0.4418 | 0.5126 | 0.5749 | -0.0708 [-0.0769, -0.0649] (-13.8%) | -0.1331 [-0.1396, -0.1263] (-23.1%) | 0.1432 | 0.0073 | 0.0134 | 0.8481 | 0.7833 | 0.6993 | yes |
| 20 s | 30,093,623 | 0.717 | 0.4172 | 0.4762 | 0.5439 | -0.0590 [-0.0649, -0.0536] (-12.4%) | -0.1267 [-0.1334, -0.1200] (-23.3%) | 0.1338 | 0.0061 | 0.0110 | 0.8481 | 0.7911 | 0.6952 | yes |
| 30 s | 30,093,623 | 0.769 | 0.3775 | 0.4190 | 0.4949 | -0.0415 [-0.0473, -0.0356] (-9.9%) | -0.1173 [-0.1248, -0.1095] (-23.7%) | 0.1192 | 0.0032 | 0.0098 | 0.8517 | 0.8092 | 0.6954 | yes |

Reliable at every S (ECE < 0.01 and LogLoss below both baselines, CI clear of zero): **no**.

### the Small two-head model with session inputs and one extra pass (SM185, SM195)

| S | rows | event rate | LogLoss head | (a) | (b) | head vs (a) | head vs (b) | Brier head | ECE head | ECE (a) | AUC head | AUC (a) | AUC (b) | reliable |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 s | 30,093,623 | 0.199 | 0.2968 | 0.4020 | 0.4268 | -0.1052 [-0.1143, -0.0969] (-26.2%) | -0.1300 [-0.1405, -0.1202] (-30.4%) | 0.0928 | 0.0177 | 0.0304 | 0.9033 | 0.8031 | 0.7664 | no |
| 5 s | 30,093,623 | 0.366 | 0.4215 | 0.5410 | 0.5789 | -0.1195 [-0.1272, -0.1119] (-22.1%) | -0.1574 [-0.1656, -0.1494] (-27.2%) | 0.1375 | 0.0116 | 0.0299 | 0.8750 | 0.7760 | 0.7273 | no |
| 8 s | 30,093,623 | 0.518 | 0.4612 | 0.5688 | 0.6182 | -0.1076 [-0.1149, -0.1003] (-18.9%) | -0.1569 [-0.1640, -0.1497] (-25.4%) | 0.1517 | 0.0050 | 0.0227 | 0.8608 | 0.7730 | 0.7115 | yes |
| 10 s | 30,093,623 | 0.580 | 0.4595 | 0.5560 | 0.6103 | -0.0965 [-0.1037, -0.0897] (-17.4%) | -0.1508 [-0.1578, -0.1436] (-24.7%) | 0.1506 | 0.0047 | 0.0187 | 0.8564 | 0.7758 | 0.7069 | yes |
| 15 s | 30,093,623 | 0.670 | 0.4371 | 0.5121 | 0.5749 | -0.0750 [-0.0814, -0.0688] (-14.6%) | -0.1378 [-0.1444, -0.1308] (-24.0%) | 0.1416 | 0.0026 | 0.0129 | 0.8512 | 0.7837 | 0.6993 | yes |
| 20 s | 30,093,623 | 0.717 | 0.4132 | 0.4757 | 0.5439 | -0.0625 [-0.0687, -0.0568] (-13.1%) | -0.1308 [-0.1376, -0.1238] (-24.0%) | 0.1324 | 0.0016 | 0.0104 | 0.8509 | 0.7916 | 0.6952 | yes |
| 30 s | 30,093,623 | 0.769 | 0.3750 | 0.4184 | 0.4949 | -0.0434 [-0.0495, -0.0372] (-10.4%) | -0.1199 [-0.1277, -0.1118] (-24.2%) | 0.1183 | 0.0010 | 0.0089 | 0.8538 | 0.8098 | 0.6954 | yes |

Reliable at every S (ECE < 0.01 and LogLoss below both baselines, CI clear of zero): **no**.

### the Small Instant-Only model with session inputs and one extra pass (SM185, SM197)

| S | rows | event rate | LogLoss head | (a) | (b) | head vs (a) | head vs (b) | Brier head | ECE head | ECE (a) | AUC head | AUC (a) | AUC (b) | reliable |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 s | 30,093,623 | 0.199 | 0.2944 | 0.4019 | 0.4268 | -0.1075 [-0.1166, -0.0990] (-26.8%) | -0.1324 [-0.1434, -0.1226] (-31.0%) | 0.0920 | 0.0162 | 0.0304 | 0.9051 | 0.8032 | 0.7664 | no |
| 5 s | 30,093,623 | 0.366 | 0.4195 | 0.5407 | 0.5789 | -0.1213 [-0.1291, -0.1136] (-22.4%) | -0.1595 [-0.1677, -0.1514] (-27.6%) | 0.1368 | 0.0115 | 0.0299 | 0.8764 | 0.7763 | 0.7273 | no |
| 8 s | 30,093,623 | 0.518 | 0.4593 | 0.5685 | 0.6182 | -0.1092 [-0.1164, -0.1018] (-19.2%) | -0.1589 [-0.1659, -0.1515] (-25.7%) | 0.1510 | 0.0049 | 0.0229 | 0.8620 | 0.7734 | 0.7115 | yes |
| 10 s | 30,093,623 | 0.580 | 0.4577 | 0.5556 | 0.6103 | -0.0978 [-0.1051, -0.0910] (-17.6%) | -0.1526 [-0.1595, -0.1452] (-25.0%) | 0.1500 | 0.0053 | 0.0188 | 0.8576 | 0.7762 | 0.7069 | yes |
| 15 s | 30,093,623 | 0.670 | 0.4357 | 0.5116 | 0.5749 | -0.0759 [-0.0823, -0.0696] (-14.8%) | -0.1391 [-0.1458, -0.1322] (-24.2%) | 0.1411 | 0.0037 | 0.0132 | 0.8522 | 0.7843 | 0.6993 | yes |
| 20 s | 30,093,623 | 0.717 | 0.4120 | 0.4751 | 0.5439 | -0.0631 [-0.0693, -0.0575] (-13.3%) | -0.1319 [-0.1387, -0.1250] (-24.2%) | 0.1320 | 0.0022 | 0.0107 | 0.8518 | 0.7921 | 0.6952 | yes |
| 30 s | 30,093,623 | 0.769 | 0.3741 | 0.4178 | 0.4949 | -0.0437 [-0.0501, -0.0373] (-10.5%) | -0.1208 [-0.1288, -0.1126] (-24.4%) | 0.1180 | 0.0017 | 0.0093 | 0.8545 | 0.8104 | 0.6954 | yes |

Reliable at every S (ECE < 0.01 and LogLoss below both baselines, CI clear of zero): **no**.

### the Big two-head model with session inputs (SM187)

| S | rows | event rate | LogLoss head | (a) | (b) | head vs (a) | head vs (b) | Brier head | ECE head | ECE (a) | AUC head | AUC (a) | AUC (b) | reliable |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 s | 26,348,231 | 0.186 | 0.2821 | 0.3880 | 0.4130 | -0.1059 [-0.1146, -0.0970] (-27.3%) | -0.1309 [-0.1413, -0.1202] (-31.7%) | 0.0876 | 0.0076 | 0.0282 | 0.9061 | 0.8034 | 0.7644 | yes |
| 5 s | 26,348,231 | 0.349 | 0.4137 | 0.5343 | 0.5723 | -0.1206 [-0.1283, -0.1130] (-22.6%) | -0.1586 [-0.1671, -0.1501] (-27.7%) | 0.1346 | 0.0062 | 0.0292 | 0.8762 | 0.7751 | 0.7247 | yes |
| 8 s | 26,348,231 | 0.500 | 0.4609 | 0.5707 | 0.6203 | -0.1098 [-0.1169, -0.1029] (-19.2%) | -0.1593 [-0.1666, -0.1520] (-25.7%) | 0.1516 | 0.0084 | 0.0232 | 0.8614 | 0.7719 | 0.7095 | yes |
| 10 s | 26,348,231 | 0.563 | 0.4619 | 0.5608 | 0.6156 | -0.0988 [-0.1058, -0.0926] (-17.6%) | -0.1537 [-0.1607, -0.1467] (-25.0%) | 0.1516 | 0.0107 | 0.0197 | 0.8571 | 0.7748 | 0.7055 | no |
| 15 s | 26,348,231 | 0.656 | 0.4426 | 0.5197 | 0.5835 | -0.0771 [-0.0833, -0.0719] (-14.8%) | -0.1410 [-0.1477, -0.1343] (-24.2%) | 0.1437 | 0.0083 | 0.0143 | 0.8518 | 0.7833 | 0.6988 | yes |
| 20 s | 26,348,231 | 0.705 | 0.4196 | 0.4836 | 0.5533 | -0.0640 [-0.0694, -0.0592] (-13.2%) | -0.1337 [-0.1404, -0.1270] (-24.2%) | 0.1349 | 0.0078 | 0.0117 | 0.8515 | 0.7916 | 0.6955 | yes |
| 30 s | 26,348,231 | 0.759 | 0.3821 | 0.4284 | 0.5068 | -0.0463 [-0.0517, -0.0415] (-10.8%) | -0.1247 [-0.1320, -0.1179] (-24.6%) | 0.1210 | 0.0081 | 0.0096 | 0.8546 | 0.8081 | 0.6937 | yes |

Reliable at every S (ECE < 0.01 and LogLoss below both baselines, CI clear of zero): **no**.

### the Big Instant-Only model with session inputs (SM188)

| S | rows | event rate | LogLoss head | (a) | (b) | head vs (a) | head vs (b) | Brier head | ECE head | ECE (a) | AUC head | AUC (a) | AUC (b) | reliable |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 s | 26,348,231 | 0.186 | 0.2803 | 0.3880 | 0.4130 | -0.1077 [-0.1165, -0.0987] (-27.8%) | -0.1327 [-0.1433, -0.1219] (-32.1%) | 0.0870 | 0.0075 | 0.0281 | 0.9076 | 0.8035 | 0.7644 | yes |
| 5 s | 26,348,231 | 0.349 | 0.4116 | 0.5341 | 0.5723 | -0.1225 [-0.1302, -0.1149] (-22.9%) | -0.1608 [-0.1692, -0.1522] (-28.1%) | 0.1340 | 0.0066 | 0.0291 | 0.8776 | 0.7754 | 0.7247 | yes |
| 8 s | 26,348,231 | 0.500 | 0.4585 | 0.5703 | 0.6203 | -0.1118 [-0.1189, -0.1050] (-19.6%) | -0.1617 [-0.1690, -0.1545] (-26.1%) | 0.1508 | 0.0067 | 0.0231 | 0.8628 | 0.7723 | 0.7095 | yes |
| 10 s | 26,348,231 | 0.563 | 0.4595 | 0.5603 | 0.6156 | -0.1008 [-0.1078, -0.0945] (-18.0%) | -0.1561 [-0.1631, -0.1491] (-25.4%) | 0.1507 | 0.0090 | 0.0195 | 0.8585 | 0.7753 | 0.7055 | yes |
| 15 s | 26,348,231 | 0.656 | 0.4401 | 0.5191 | 0.5835 | -0.0790 [-0.0853, -0.0738] (-15.2%) | -0.1435 [-0.1503, -0.1368] (-24.6%) | 0.1428 | 0.0064 | 0.0143 | 0.8534 | 0.7838 | 0.6988 | yes |
| 20 s | 26,348,231 | 0.705 | 0.4170 | 0.4830 | 0.5533 | -0.0659 [-0.0714, -0.0610] (-13.7%) | -0.1363 [-0.1432, -0.1294] (-24.6%) | 0.1339 | 0.0058 | 0.0116 | 0.8532 | 0.7922 | 0.6955 | yes |
| 30 s | 26,348,231 | 0.759 | 0.3794 | 0.4277 | 0.5068 | -0.0483 [-0.0537, -0.0434] (-11.3%) | -0.1274 [-0.1346, -0.1205] (-25.1%) | 0.1200 | 0.0058 | 0.0096 | 0.8565 | 0.8088 | 0.6937 | yes |

Reliable at every S (ECE < 0.01 and LogLoss below both baselines, CI clear of zero): **yes**.

## Reliability tables (head, 20 equal-mass bins: rows, mean predicted, observed)

In `sm117-result.json` (`<model>.rus.<S>.predictors.model.reliability`); the largest bin gap per S is below.

| model | 3 s | 5 s | 8 s | 10 s | 15 s | 20 s | 30 s |
|---|---|---|---|---|---|---|---|
| the six-layer Tiny two-head model with session inputs and one extra pass (SM183, SM197) | 0.078 | 0.037 | 0.010 | 0.008 | 0.012 | 0.015 | 0.007 |
| the six-layer Tiny Instant-Only model with session inputs and one extra pass (SM183, SM189) | 0.071 | 0.033 | 0.009 | 0.013 | 0.015 | 0.023 | 0.013 |
| the Small two-head model with session inputs and one extra pass (SM185, SM195) | 0.066 | 0.031 | 0.010 | 0.009 | 0.005 | 0.009 | 0.008 |
| the Small Instant-Only model with session inputs and one extra pass (SM185, SM197) | 0.064 | 0.030 | 0.010 | 0.012 | 0.009 | 0.013 | 0.010 |
| the Big two-head model with session inputs (SM187) | 0.034 | 0.015 | 0.019 | 0.022 | 0.016 | 0.014 | 0.025 |
| the Big Instant-Only model with session inputs (SM188) | 0.034 | 0.017 | 0.013 | 0.018 | 0.011 | 0.012 | 0.024 |
