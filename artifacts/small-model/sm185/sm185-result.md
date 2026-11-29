# Small cool-down with session inputs (SM185): result tables

Status: decided; label REF w8+s8hx8@e2s-query; control reproduction checks (G0): th: PASS (the release model is the control); io: not run.

**Small two-head (SM118): GO**

| model | set | control | rule users | curve vs control | instant vs control | passes | integrity |
|---|---|---|---|---|---|---|---|
| Small two-head (SM118) | 732 | sm118-th-release | 723 | -0.034% [-0.060, -0.014] | -0.549% [-0.650, -0.453] | yes | OK |
| Small two-head (SM118) | decisive | sm118-th-release | 761 | -0.037% [-0.051, -0.025] | -0.535% [-0.678, -0.430] | yes | OK |

Secondary metric, report only (not part of the rule): AUC, arm minus control, paired user bootstrap.

| model | set | head | users | overall AUC control -> arm | overall change | within-user AUC control -> arm | within-user change |
|---|---|---|---|---|---|---|---|
| Small two-head (SM118) | 732 | curve | 723 (within-user 722) | 0.8467 -> 0.8469 | +0.0002 [+0.0001, +0.0003] (+0.019%) | 0.7979 -> 0.7979 | +0.0000 [-0.0001, +0.0001] (+0.003%) |
| Small two-head (SM118) | 732 | instant | 723 (within-user 722) | 0.8736 -> 0.8755 | +0.0019 [+0.0015, +0.0023] (+0.217%) | 0.8437 -> 0.8459 | +0.0023 [+0.0019, +0.0026] (+0.267%) |
| Small two-head (SM118) | decisive | curve | 761 (within-user 755) | 0.8420 -> 0.8422 | +0.0002 [+0.0001, +0.0002] (+0.019%) | 0.7905 -> 0.7907 | +0.0002 [-0.0000, +0.0005] (+0.030%) |
| Small two-head (SM118) | decisive | instant | 761 (within-user 755) | 0.8686 -> 0.8706 | +0.0020 [+0.0015, +0.0025] (+0.225%) | 0.8413 -> 0.8438 | +0.0025 [+0.0022, +0.0029] (+0.299%) |

| training folder | reviews | reviews/s | minutes | peak allocated / reserved MiB | update offset end | resumed |
|---|---|---|---|---|---|---|
| sm185-th-ses-p1 | 581,942,724 | 28,777 | 337.0 | 7,442 / 12,894 | 596106 | no |
| sm118-e26-dec2ep32k-t91s2-p1 (release) | 581,942,724 | 28,915 | 335.4 | 7,428 / 12,840 | 596106 | no |
| sm185-th-ses-p2 | 581,942,724 | 28,684 | 338.1 | 7,454 / 12,954 | 618184 | no |
| sm118-e26-dec2ep32k-t91s2-p2 (release) | 199,956,451 | 28,690 | 116.2 | 7,267 / 10,844 | 618184 | yes |
