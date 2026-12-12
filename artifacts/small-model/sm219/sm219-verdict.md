# SM219 verdict (pre-registered, design.md)

**READY** (fork ensemble weight for sm217tth + sm217tio: 0.68; near: []; fail: [])

| criterion | result | detail |
|---|---|---|
| H1 SM200 gate, sm217tth | pass | {'grade_unchanged': True, 'beats_both_time_baselines': True, 'pass': True} |
| H2 sm217tth head vs the sm209tth head, given the true grade | pass | time LogLoss 1.90939 vs 1.90964: -0.013% [-0.061, +0.040], 722 users; mean abs ln error 0.48532 vs 0.48518 (+0.029%) |
| H3 sm217tth head vs the sm209tth head, grade-weighted (the app's button-probability mix) | pass | time LogLoss 1.93264 vs 1.93292: -0.014% [-0.061, +0.037], 722 users; mean abs ln error 0.49755 vs 0.49746 (+0.019%) |
| R1 recalibration go, sm217tth | go | cells reliable raw / recalibrated 12 / 21 (sm209tth 12 / 21) |
| H1 SM200 gate, sm217tio | pass | {'grade_unchanged': True, 'beats_both_time_baselines': True, 'pass': True} |
| H2 sm217tio head vs the sm204tio head, given the true grade | pass | time LogLoss 1.90250 vs 1.90392: -0.074% [-0.120, -0.029], 722 users; mean abs ln error 0.48234 vs 0.48248 (-0.028%) |
| H3 sm217tio head vs the sm204tio head, grade-weighted (the app's button-probability mix) | pass | time LogLoss 1.92608 vs 1.92739: -0.068% [-0.112, -0.022], 722 users; mean abs ln error 0.49463 vs 0.49475 (-0.023%) |
| R1 recalibration go, sm217tio | go | cells reliable raw / recalibrated 12 / 21 (sm204tio 13 / 21) |
| M1 fresh rows = SM217's committed rows | True | thk2b_732_ref 723 users max 0.0; thk2b_732_t24 723 users max 0.0; thk2b_decisive_ref 761 users max 0.0; tk0b_732_t24 723 users max 0.0 |
| C1 sm217tth curve vs sm209tth (<= +0.02%, CI upper <= +0.05%) | pass | 732_ref -0.0226% [-0.0413, -0.0056]; 732_t24 -0.0239% [-0.043, -0.0065]; decisive_ref 0.0014% [-0.0097, 0.0125] |
| Q1 grade guards (4-class CE <= +0.5%, grade given pass <= +1.0%) | pass | sm217tth: CE4 0.0209%, grade given pass 0.055%; sm217tio: CE4 0.1737%, grade given pass 0.4155% |
| E1 ensemble result valid | True | repro {'thk2b': {'users_compared': 723, 'max_abs_diff': 0.0, 'ok': True, 'source': 'd58f58a0:artifacts/small-model/sm217/gpu/sm217-rows-732.jsonl thk2b/w8+lr2.16.4q8x8@e2s-query'}, 'tk0b': {'users_compared': 723, 'max_abs_diff': 0.0, 'ok': True, 'source': 'd58f58a0:artifacts/small-model/sm217/gpu/sm217-rows-732.jsonl tk0b/w8+lr2.16.4q8x8@e2s-query'}} |
| E2 ensemble go vs sm217tio alone (weight shipped) | True | w_fit 0.68 (oracle 0.68), -0.0790% [-0.0871, -0.0710], 723 users; at 0.66 -0.0785% [-0.0872, -0.0702] |
| E3 new pair at w_fit vs the shipped ensemble (sm204tio + sm209tth at 0.66) | True | -0.0360% [-0.0430, -0.0294]; at 0.66 -0.0356% [-0.0424, -0.0290]; two-head alone vs sm209tth alone -0.0077% [-0.0129, -0.0026] |
