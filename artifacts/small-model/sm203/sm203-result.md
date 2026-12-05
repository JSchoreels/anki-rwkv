# SM203 read-out (sm203_report.py)

**A: six-layer Tiny two-head with session inputs, labels-only cool-down (SM203) vs six-layer Tiny two-head with session inputs (SM183), teacher cool-down: NO GO (instant passes, curve worse than the limit)**

| set / format | users | seeds | head | control LogLoss | arm LogLoss | change | 95% CI | better / worse | 128+ answers |
|---|---|---|---|---|---|---|---|---|---|
| 732_ref | 723 | 1 | instant | 0.278674 | 0.277977 | -0.2501% | [-0.3227, -0.1858] | 476 / 246 | - |
| 732_ref | 723 | 1 | curve | 0.303303 | 0.303481 | +0.0588% | [+0.0327, +0.0884] | 263 / 460 | - |
| 732_t24 | 723 | 1 | instant | 0.278888 | 0.278178 | -0.2548% | [-0.3274, -0.1902] | 490 / 233 | - |
| 732_t24 | 723 | 1 | curve | 0.303426 | 0.303606 | +0.0592% | [+0.0334, +0.0870] | 265 / 458 | - |
| decisive_ref | 761 | 1 | instant | 0.279820 | 0.279130 | -0.2466% | [-0.3625, -0.1638] | 499 / 262 | - |
| decisive_ref | 761 | 1 | curve | 0.303466 | 0.303758 | +0.0960% | [+0.0749, +0.1169] | 226 / 534 | - |

**D: six-layer Tiny two-head with session inputs, labels-only cool-down + one extra pass (SM203) vs six-layer Tiny two-head with session inputs + one extra pass (SM183, SM197), teacher cool-down + pass: NO GO (instant passes, curve worse than the limit)**

| set / format | users | seeds | head | control LogLoss | arm LogLoss | change | 95% CI | better / worse | 128+ answers |
|---|---|---|---|---|---|---|---|---|---|
| 732_ref | 723 | 1 | instant | 0.278298 | 0.277988 | -0.1114% | [-0.1533, -0.0755] | 432 / 290 | - |
| 732_ref | 723 | 1 | curve | 0.303272 | 0.303467 | +0.0645% | [+0.0382, +0.0926] | 267 / 454 | - |
| 732_t24 | 723 | 1 | instant | 0.278519 | 0.278196 | -0.1157% | [-0.1572, -0.0799] | 444 / 277 | - |
| 732_t24 | 723 | 1 | curve | 0.303406 | 0.303594 | +0.0621% | [+0.0357, +0.0887] | 270 / 453 | - |
| decisive_ref | 761 | 1 | instant | 0.279481 | 0.279149 | -0.1188% | [-0.1955, -0.0657] | 456 / 305 | - |
| decisive_ref | 761 | 1 | curve | 0.303463 | 0.303754 | +0.0961% | [+0.0781, +0.1140] | 223 / 537 | - |

## Report only

- six-layer Tiny two-head with session inputs, labels-only cool-down (SM203) vs six-layer Tiny two-head with session inputs + one extra pass (SM183, SM197), teacher cool-down + pass: 732_ref instant -0.1153% [-0.1556, -0.0806], curve +0.0689% [+0.0343, +0.1126]; 732_t24 instant -0.1224% [-0.1626, -0.0879], curve +0.0658% [+0.0320, +0.1089]; decisive_ref instant -0.1257% [-0.2043, -0.0709], curve +0.0971% [+0.0712, +0.1253]
- six-layer Tiny two-head with session inputs, labels-only cool-down + one extra pass (SM203) vs six-layer Tiny two-head with session inputs, labels-only cool-down (SM203): 732_ref instant +0.0039% [-0.0018, +0.0096], curve -0.0044% [-0.0333, +0.0218]; 732_t24 instant +0.0067% [+0.0012, +0.0123], curve -0.0037% [-0.0327, +0.0222]; decisive_ref instant +0.0069% [+0.0021, +0.0116], curve -0.0010% [-0.0189, +0.0152]
- six-layer Tiny two-head with session inputs, labels-only cool-down + one extra pass (SM203) vs six-layer Tiny two-head with session inputs (SM183), teacher cool-down: 732_ref instant -0.2462% [-0.3202, -0.1810], curve +0.0544% [+0.0185, +0.0943]; 732_t24 instant -0.2481% [-0.3217, -0.1834], curve +0.0556% [+0.0196, +0.0951]; decisive_ref instant -0.2398% [-0.3549, -0.1582], curve +0.0950% [+0.0709, +0.1173]
- format cost T24 vs REF (732 set): lo instant +0.0721% [+0.0651, +0.0796]; lo1 instant +0.0749% [+0.0677, +0.0824]; sm183 instant +0.0768% [+0.0702, +0.0838]; sm197 instant +0.0792% [+0.0724, +0.0865]

Training: {"sm203-th-lo-p1": {"status": "complete", "review_presentations": 581942724, "training_seconds": 8892.3503852, "reviews_per_second": 65443.07171797431, "peak_allocated_mib": 4222.8642578125, "updates": 22078, "update_offset_end": 728574, "teacher_in_result": false, "teacher_run": {"training_seconds": 8971.4576941001, "reviews_per_second": 64866.01663213583, "peak_allocated_mib": 4224.099609375}, "speed_ratio_vs_teacher": 1.0089}, "sm203-th-lo-p2": {"status": "complete", "review_presentations": 581942724, "training_seconds": 8911.080992199946, "reviews_per_second": 65305.51394487229, "peak_allocated_mib": 4224.53857421875, "updates": 22078, "update_offset_end": 750652, "teacher_in_result": false, "teacher_run": {"training_seconds": 9025.366560199996, "reviews_per_second": 64478.56938755787, "peak_allocated_mib": 4225.77392578125}, "speed_ratio_vs_teacher": 1.0128}, "sm203-lo1": {"status": "complete", "users": 5500, "steps": 2750, "reviews": 222527100, "training_seconds": 2724.7, "reviews_per_second": 81670, "peak_allocated_mib": 8066, "commit": "7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090"}, "sm197-tth-ctl (teacher cool-down + pass, SM197)": {"reviews": 222527100, "training_seconds": 2727.4, "reviews_per_second": 81589, "peak_allocated_mib": 8066}}

Update stream vs SM183: {"p1": {"updates": [22078, 22078], "same_stream_updates": 22078, "same_stream_all": true, "loss_differs_updates": 22078, "mean_loss": [0.8344712921837956, 0.8378915788136966]}, "p2": {"updates": [22078, 22078], "same_stream_updates": 22078, "same_stream_all": true, "loss_differs_updates": 22078, "mean_loss": [0.8272376814750662, 0.8323766241558064]}}

GPU minutes: 429.4
