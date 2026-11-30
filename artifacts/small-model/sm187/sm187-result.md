# Big cool-down with session inputs (SM187): result tables

Status: decided; label REF w8+s8hx8@e2s-query; control reproduction checks (G0): big: PASS (the show-time big model (SM91s2) is the control).

**Big two-head (SM91s2): GO**

| model | set | control | rule users | curve vs control | instant vs control | passes | integrity |
|---|---|---|---|---|---|---|---|
| Big two-head (SM91s2) | 732 | sm91s2-big-release | 716 | -0.018% [-0.066, +0.029] | -0.610% [-0.739, -0.496] | yes | OK |
| Big two-head (SM91s2) | decisive | sm91s2-big-release | 765 | -0.032% [-0.075, +0.003] | -0.449% [-0.517, -0.383] | yes | OK |

Secondary metric, report only (not part of the rule): AUC, arm minus control, paired user bootstrap.

| model | set | head | users | overall AUC control -> arm | overall change | within-user AUC control -> arm | within-user change |
|---|---|---|---|---|---|---|---|
| Big two-head (SM91s2) | 732 | curve | 716 (within-user 715) | 0.8501 -> 0.8503 | +0.0001 [-0.0000, +0.0003] (+0.013%) | 0.7991 -> 0.7992 | +0.0001 [-0.0001, +0.0004] (+0.017%) |
| Big two-head (SM91s2) | 732 | instant | 716 (within-user 715) | 0.8774 -> 0.8794 | +0.0020 [+0.0016, +0.0024] (+0.225%) | 0.8447 -> 0.8472 | +0.0024 [+0.0020, +0.0028] (+0.285%) |
| Big two-head (SM91s2) | decisive | curve | 765 (within-user 759) | 0.8511 -> 0.8513 | +0.0001 [-0.0000, +0.0003] (+0.014%) | 0.7957 -> 0.7960 | +0.0002 [-0.0001, +0.0006] (+0.030%) |
| Big two-head (SM91s2) | decisive | instant | 765 (within-user 759) | 0.8800 -> 0.8814 | +0.0014 [+0.0012, +0.0017] (+0.158%) | 0.8464 -> 0.8487 | +0.0022 [+0.0019, +0.0025] (+0.262%) |

| training folder | reviews | reviews/s | minutes | peak allocated / reserved MiB | update offset end | resumed |
|---|---|---|---|---|---|---|
| sm187-big-ses | 370,292,439 | 14,855 | 415.5 | 11,069 / 13,020 | 25038 | no |
| sm91s2-big-showtime (release) | 370,292,439 | 11,387 | 542.0 | 11,063 / 13,020 | 25038 | no |
