# Small cool-down with session inputs (SM185): result tables

Status: decided; label REF w8+s8hx8@e2s-query; control reproduction checks (G0): th: PASS (the release model is the control); io: FAIL.

**Small two-head (SM118): GO**
**Small Instant-Only (SM113): GO**

| model | set | control | rule users | curve vs control | instant vs control | passes | integrity |
|---|---|---|---|---|---|---|---|
| Small two-head (SM118) | 732 | sm118-th-release | 723 | -0.034% [-0.060, -0.014] | -0.549% [-0.650, -0.453] | yes | OK |
| Small two-head (SM118) | decisive | sm118-th-release | 761 | -0.037% [-0.051, -0.025] | -0.535% [-0.678, -0.430] | yes | OK |
| Small Instant-Only (SM113) | 732 | sm185-io-ctl | 723 | +0.018% [+0.015, +0.021] | -0.619% [-0.743, -0.505] | yes | OK |
| Small Instant-Only (SM113) | decisive | sm185-io-ctl | 761 | +0.018% [+0.015, +0.020] | -0.595% [-0.758, -0.476] | yes | OK |

Secondary metric, report only (not part of the rule): AUC, arm minus control, paired user bootstrap.

| model | set | head | users | overall AUC control -> arm | overall change | within-user AUC control -> arm | within-user change |
|---|---|---|---|---|---|---|---|
| Small two-head (SM118) | 732 | curve | 723 (within-user 722) | 0.8467 -> 0.8469 | +0.0002 [+0.0001, +0.0003] (+0.019%) | 0.7979 -> 0.7979 | +0.0000 [-0.0001, +0.0001] (+0.003%) |
| Small two-head (SM118) | 732 | instant | 723 (within-user 722) | 0.8736 -> 0.8755 | +0.0019 [+0.0015, +0.0023] (+0.217%) | 0.8437 -> 0.8459 | +0.0023 [+0.0019, +0.0026] (+0.267%) |
| Small two-head (SM118) | decisive | curve | 761 (within-user 755) | 0.8420 -> 0.8422 | +0.0002 [+0.0001, +0.0002] (+0.019%) | 0.7905 -> 0.7907 | +0.0002 [-0.0000, +0.0005] (+0.030%) |
| Small two-head (SM118) | decisive | instant | 761 (within-user 755) | 0.8686 -> 0.8706 | +0.0020 [+0.0015, +0.0025] (+0.225%) | 0.8413 -> 0.8438 | +0.0025 [+0.0022, +0.0029] (+0.299%) |
| Small Instant-Only (SM113) | 732 | curve | 723 (within-user 722) | 0.4602 -> 0.4601 | -0.0001 [-0.0001, -0.0001] (-0.018%) | 0.5437 -> 0.5437 | -0.0001 [-0.0001, -0.0001] (-0.011%) |
| Small Instant-Only (SM113) | 732 | instant | 723 (within-user 722) | 0.8743 -> 0.8764 | +0.0021 [+0.0017, +0.0026] (+0.241%) | 0.8447 -> 0.8472 | +0.0024 [+0.0020, +0.0028] (+0.286%) |
| Small Instant-Only (SM113) | decisive | curve | 761 (within-user 755) | 0.4682 -> 0.4681 | -0.0001 [-0.0001, -0.0001] (-0.016%) | 0.5343 -> 0.5342 | -0.0001 [-0.0001, -0.0000] (-0.009%) |
| Small Instant-Only (SM113) | decisive | instant | 761 (within-user 755) | 0.8694 -> 0.8715 | +0.0022 [+0.0017, +0.0028] (+0.248%) | 0.8425 -> 0.8452 | +0.0028 [+0.0024, +0.0031] (+0.328%) |

| training folder | reviews | reviews/s | minutes | peak allocated / reserved MiB | update offset end | resumed |
|---|---|---|---|---|---|---|
| sm185-th-ses-p1 | 581,942,724 | 28,777 | 337.0 | 7,442 / 12,894 | 596106 | no |
| sm118-e26-dec2ep32k-t91s2-p1 (release) | 581,942,724 | 28,915 | 335.4 | 7,428 / 12,840 | 596106 | no |
| sm185-th-ses-p2 | 581,942,724 | 28,684 | 338.1 | 7,454 / 12,954 | 618184 | no |
| sm118-e26-dec2ep32k-t91s2-p2 (release) | 199,956,451 | 28,690 | 116.2 | 7,267 / 10,844 | 618184 | yes |
| sm185-io-ses-p1 | 581,942,724 | 28,719 | 337.7 | 7,442 / 12,894 | 794808 | no |
| sm185-io-ctl-p1 | 581,942,724 | 28,825 | 336.5 | 7,428 / 12,840 | 794808 | no |
| sm113-inst-e35st-st-dec2ep32k-t99-p1 (release) | 317,532,265 | 20,300 | 260.7 | 7,424 / 12,964 | 794808 | yes |
| sm185-io-ses-p2 | 581,942,724 | 28,780 | 337.0 | 7,454 / 12,954 | 816886 | no |
| sm185-io-ctl-p2 | 581,942,724 | 28,859 | 336.1 | 7,438 / 12,902 | 816886 | no |
| sm113-inst-e35st-st-dec2ep32k-t99-p2 (release) | 581,942,724 | 20,211 | 479.9 | 7,438 / 12,902 | 816886 | no |
