# SM214 verdict (pre-registered, design.md)

**READY** (fork ensemble weight for sm209tth + sm204tio: 0.66)

| criterion | result | detail |
|---|---|---|
| H1 SM200 gate of the new head | pass | {'grade_unchanged': True, 'beats_both_time_baselines': True, 'pass': True} |
| H2 head at least as good as the replaced sm197tth head | pass | time LogLoss 1.90964 vs 1.91235: -0.142% [-0.224, -0.073], 722 users; mean abs ln error 0.48518 vs 0.48625 (-0.220%) |
| R1 recalibration go | go | cells reliable raw / recalibrated 12 / 21 (sm197tth 12 / 21); Good or Easy within 4 s reliable raw / recalibrated False / True |
| E1 ensemble result valid | True | repro {'x2': {'users_compared': 723, 'max_abs_diff': 0.0, 'ok': True}, 'io-lo': {'users_compared': 723, 'max_abs_diff': 0.0, 'ok': True}} |
| E2 ensemble go (weight shipped) | True | w_fit 0.66 (oracle 0.66), -0.0909% [-0.1004, -0.0813] vs sm204tio alone, 723 users; current 0.70 on the new pair -0.0895% [-0.0981, -0.0809] |
| report only | | new ensemble vs current next-family Tiny ensemble (sm197tth + sm204tio at 0.70): -0.0116% [-0.0156, -0.0078] |
