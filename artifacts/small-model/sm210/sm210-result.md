# SM210 read-out (sm210_report.py)

Rule control: next-family Small two-head: Small two-head with session inputs (SM185) + SM197's extra pass (SM195 th-ctl, SM197 key sth)
G1: near

**x2: Small two-head cooled down with the session-aware teacher Big with session inputs (SM187) + SM197's extra pass with curve weight 2 (SM210 arm X2, one seed) vs next-family Small two-head: Small two-head with session inputs (SM185) + SM197's extra pass (SM195 th-ctl, SM197 key sth): NO GO (instant gains, curve worse than the limit)**

| set / format | users | head | control LogLoss | arm LogLoss | change | 95% CI | better / worse | 128+ answers |
|---|---|---|---|---|---|---|---|---|
| 732_ref | 723 | instant | 0.276632 | 0.276528 | -0.0374% | [-0.0550, -0.0212] | 361 / 361 | - |
| 732_ref | 723 | curve | 0.301824 | 0.301895 | +0.0235% | [-0.0062, +0.0646] | 351 / 369 | - |
| 732_f6 | 723 | instant | 0.276792 | 0.276684 | -0.0388% | [-0.0567, -0.0225] | 376 / 346 | - |
| 732_f6 | 723 | curve | 0.301926 | 0.301994 | +0.0224% | [-0.0099, +0.0670] | 357 / 362 | - |
| decisive_ref | 761 | instant | 0.277803 | 0.277702 | -0.0366% | [-0.0706, -0.0130] | 376 / 385 | - |
| decisive_ref | 761 | curve | 0.302056 | 0.301995 | -0.0200% | [-0.0378, -0.0050] | 364 / 396 | - |

## Report only

- Small two-head cooled down with the session-aware teacher Big with session inputs (SM187) + SM197's extra pass with curve weight 2 (SM210 arm X2, one seed) vs Small two-head with session inputs (SM185), teacher the show-time big model (SM91s2): 732_ref instant -0.2044% [-0.2596, -0.1563], curve +0.0053% [-0.0460, +0.0870]; 732_f6 instant -0.2032% [-0.2581, -0.1558], curve +0.0027% [-0.0503, +0.0851]; decisive_ref instant -0.1921% [-0.2658, -0.1397], curve -0.0275% [-0.0536, -0.0047]
- next-family Small two-head: Small two-head with session inputs (SM185) + SM197's extra pass (SM195 th-ctl, SM197 key sth) vs Small two-head with session inputs (SM185), teacher the show-time big model (SM91s2): 732_ref instant -0.1671% [-0.2064, -0.1329], curve -0.0183% [-0.0597, +0.0299]; 732_f6 instant -0.1645% [-0.2037, -0.1299], curve -0.0197% [-0.0609, +0.0263]; decisive_ref instant -0.1555% [-0.1971, -0.1232], curve -0.0076% [-0.0250, +0.0098]
- format cost F6 vs REF (732 set): x2 instant +0.0565% [+0.0511, +0.0620], curve +0.0327% [+0.0241, +0.0404]; sth instant +0.0579% [+0.0524, +0.0635], curve +0.0338% [+0.0253, +0.0414]; sm185th instant +0.0552% [+0.0500, +0.0605], curve +0.0353% [+0.0273, +0.0427]

Training: {"cool-down p1": {"status": "complete", "reviews": 581942724, "minutes": 339.3, "reviews_per_second": 28583, "peak_allocated_mib": 7442, "teacher_sha256": "88d288300a873cfd0efdcbdf780615e1a55d15abeece4d112c99a7e530ea828e", "replay": "C:\\Users\\jonat\\workspace\\anki-rwkv\\artifacts\\cache\\kd-replay\\sm187-big-ses-showtime-final8k-neighbour-e2s", "speed_ratio_vs_sm185": 0.9933}, "cool-down p2": {"status": "complete", "reviews": 581942724, "minutes": 338.8, "reviews_per_second": 28631, "peak_allocated_mib": 7454, "teacher_sha256": "88d288300a873cfd0efdcbdf780615e1a55d15abeece4d112c99a7e530ea828e", "replay": "C:\\Users\\jonat\\workspace\\anki-rwkv\\artifacts\\cache\\kd-replay\\sm187-big-ses-showtime-final8k-neighbour-e2s", "speed_ratio_vs_sm185": 0.9982}, "extra pass x2": {"status": "complete", "users": 5500, "steps": 2750, "reviews": 150546886, "training_seconds": 3900.6, "reviews_per_second": 38596, "peak_allocated_mib": 8119, "master_sha256": "1fc63ac4cecda5bd9584b4a169ab82e4381cfc9ff4f2077513af591354473b43", "base_sha256": "07ff1335aa9c690494d1829fef5e55ffdf1f5989cfc205375074f209aca554d3", "curve_loss_weight": 2.0, "speed_ratio_vs_sm195_th_ctl": 1.0461}, "sm195_th_ctl_reference": {"training_seconds": 4080.5, "reviews_per_second": 36894, "peak_allocated_mib": 8119}, "sm185_reference": {"p1": {"minutes": 337.0, "reviews_per_second": 28777, "peak_allocated_mib": 7442}, "p2": {"minutes": 338.1, "reviews_per_second": 28684, "peak_allocated_mib": 7454}}}

GPU minutes: 800.2
