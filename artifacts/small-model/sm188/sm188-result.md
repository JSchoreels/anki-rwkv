# Big Instant-Only cool-down with session inputs (SM188): result tables

Status: decided; label REF w8+s8hx8@e2s-query; control reproduction checks (G0): big: PASS (the show-time instant-only big model (SM99) is the control).

**Big Instant-Only (SM99): GO**

| model | set | control | rule users | curve vs control (reported only) | instant vs control | passes | integrity |
|---|---|---|---|---|---|---|---|
| Big Instant-Only (SM99) | 732 | sm99-big-inst-release | 716 | +0.175% [+0.104, +0.256] | -0.785% [-0.951, -0.639] | yes | OK |
| Big Instant-Only (SM99) | decisive | sm99-big-inst-release | 765 | +0.159% [+0.074, +0.239] | -0.606% [-0.689, -0.525] | yes | OK |

Secondary metric, report only (not part of the rule): AUC, arm minus control, paired user bootstrap.

| model | set | head | users | overall AUC control -> arm | overall change | within-user AUC control -> arm | within-user change |
|---|---|---|---|---|---|---|---|
| Big Instant-Only (SM99) | 732 | curve | 716 (within-user 715) | 0.8464 -> 0.8459 | -0.0004 [-0.0008, -0.0001] (-0.052%) | 0.7959 -> 0.7955 | -0.0004 [-0.0006, -0.0002] (-0.054%) |
| Big Instant-Only (SM99) | 732 | instant | 716 (within-user 715) | 0.8777 -> 0.8802 | +0.0025 [+0.0020, +0.0030] (+0.279%) | 0.8454 -> 0.8482 | +0.0027 [+0.0021, +0.0033] (+0.323%) |
| Big Instant-Only (SM99) | decisive | curve | 765 (within-user 759) | 0.8477 -> 0.8473 | -0.0004 [-0.0008, -0.0001] (-0.050%) | 0.7937 -> 0.7935 | -0.0002 [-0.0006, +0.0002] (-0.023%) |
| Big Instant-Only (SM99) | decisive | instant | 765 (within-user 759) | 0.8804 -> 0.8822 | +0.0018 [+0.0015, +0.0021] (+0.207%) | 0.8469 -> 0.8497 | +0.0028 [+0.0024, +0.0032] (+0.330%) |

| training folder | reviews | reviews/s | minutes | peak allocated / reserved MiB | update offset end | resumed |
|---|---|---|---|---|---|---|
| sm188-big-ses-e1 | 249,341,378 | 14,812 | 280.6 | 11,067 / 13,020 | 25038 | yes |
| sm188-big-ses-e2 | 370,292,439 | 15,135 | 407.8 | 11,069 / 13,020 | 25038 | no |
| sm99-big-inst-e1 (release epoch 1) | 370,292,439 | 11,334 | 544.5 | 11,060 / 13,020 | 25038 | no |
| sm99-big-inst-e2 (release epoch 2) | 227,371,580 | 11,737 | 322.9 | 10,961 / 13,020 | 25038 | yes |
