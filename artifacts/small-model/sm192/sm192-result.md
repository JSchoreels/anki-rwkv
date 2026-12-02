# ID-leak audit (SM192): result

**Verdict (pre-registered, ID codes redrawn): NO MEMORISATION**

**Report only (ID codes and day baselines redrawn): NO MEMORISATION**

Model: six-layer Tiny Instant-Only with session inputs (SM183), retrained by the write-back screen's control recipe (SM189 b-ctl). Instant LogLoss change in % (review-weighted, paired user bootstrap 95% CI, 2,000 draws). D = change on training users minus change on held-out users; rule: no memorisation if the CI upper bound of D is at most +0.05%.

| set | comparison | users | control LogLoss | arm LogLoss | change | 95% CI |
|---|---|---|---|---|---|---|
| held-out 732 set | I-vs-T | 723 | 0.277448 | 0.277445 | -0.001% | [-0.0025, 0.0003] |
| held-out 732 set | A-vs-T | 723 | 0.277448 | 0.277446 | -0.001% | [-0.0026, 0.001] |
| held-out 732 set | N-vs-T | 723 | 0.277448 | 0.277447 | -0.000% | [-0.0025, 0.0017] |
| training users (765) | I-vs-T | 765 | 0.280691 | 0.280694 | +0.001% | [-0.0005, 0.0026] |
| training users (765) | A-vs-T | 765 | 0.280691 | 0.280695 | +0.002% | [-0.0002, 0.0035] |
| training users (765) | N-vs-T | 765 | 0.280691 | 0.280701 | +0.004% | [0.002, 0.0052] |

| D (training minus held-out) | point | 95% CI |
|---|---|---|
| I vs T | +0.002% | [0.0, 0.0041] |
| A vs T | +0.002% | [-0.0001, 0.005] |
| N vs T | +0.004% | [0.0014, 0.0065] |

Generalisation gap (report only; different users): {"T": {"train_logloss": 0.280691, "heldout_logloss": 0.277448, "pct": 1.1687, "ci": [-6.1138, 9.7218], "users": [765, 723]}, "N": {"train_logloss": 0.280701, "heldout_logloss": 0.277447, "pct": 1.1727, "ci": [-6.1105, 9.7237], "users": [765, 723]}}

| prior answers | training answers | training change | held-out answers | held-out change | D | D 95% CI |
|---|---|---|---|---|---|---|
| 0-0 | 0 | - | 0 | - | - | - |
| 1-2 | 8429134 | -0.000% | 7946630 | -0.000% | +0.000% | [-0.0032, 0.0032] |
| 3-4 | 6220959 | +0.001% | 5783901 | +0.000% | +0.001% | [-0.0026, 0.0045] |
| 5-8 | 7121024 | +0.002% | 6682751 | -0.002% | +0.003% | [-0.0004, 0.0065] |
| 9-15 | 4698271 | +0.003% | 4674303 | -0.001% | +0.003% | [-0.0003, 0.0071] |
| 16-31 | 3199889 | -0.001% | 3395875 | -0.003% | +0.002% | [-0.0018, 0.0068] |
| 32-127 | 1702728 | +0.002% | 1995850 | -0.002% | +0.004% | [-0.0038, 0.0121] |
| 128-299 | 0 | - | 0 | - | - | - |
| 300-999 | 0 | - | 0 | - | - | - |
| 1000+ | 0 | - | 0 | - | - | - |

Conditions: T = the training codes (the ID codes and day baselines the base lineage fed for this user in all 27 epochs); I = the ID codes redrawn (another user seed), training day baselines; A = the ID codes and day baselines both redrawn; N = the scorer's normal codes (what every published number uses).
