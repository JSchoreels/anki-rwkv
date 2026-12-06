# SM205 read-out (sm205_report.py)

**S: Small Instant-Only with session inputs, labels-only cool-down (SM205) vs Small Instant-Only with session inputs (SM185), teacher cool-down: GO**

| set / format | users | seeds | head | control LogLoss | arm LogLoss | change | 95% CI | better / worse | 128+ answers |
|---|---|---|---|---|---|---|---|---|---|
| 732_ref | 723 | 1 | instant | 0.276232 | 0.275533 | -0.2529% | [-0.3041, -0.2083] | 565 / 157 | - |
| 732_f6 | 723 | 1 | instant | 0.276410 | 0.275712 | -0.2528% | [-0.3037, -0.2071] | 572 / 149 | - |
| decisive_ref | 761 | 1 | instant | 0.277407 | 0.276751 | -0.2364% | [-0.3052, -0.1865] | 595 / 165 | - |

## Report only

- Small Instant-Only with session inputs, labels-only cool-down (SM205) vs Small Instant-Only with session inputs + one extra pass (SM185, SM197; next family, sm197sio): 732_ref instant -0.0674% [-0.0855, -0.0492]; 732_f6 instant -0.0676% [-0.0852, -0.0500]; decisive_ref instant -0.0682% [-0.1027, -0.0431]
- format cost F6 vs REF (732 set): io-lo instant +0.0647% [+0.0590, +0.0704]; sm185io instant +0.0646% [+0.0592, +0.0695]; sm197sio instant +0.0648% [+0.0595, +0.0701]

Training: {"sm205-io-lo-p1": {"status": "complete", "review_presentations": 581942724, "training_seconds": 20141.735939899983, "reviews_per_second": 28892.381755794664, "peak_allocated_mib": 7441.16259765625, "updates": 22078, "update_offset_end": 794808, "teacher_in_result": null, "sm185_run": {"training_seconds": 20263.251194100012, "reviews_per_second": 28719.119080428834, "peak_allocated_mib": 7442.39794921875}, "speed_ratio_vs_sm185": 1.006}, "sm205-io-lo-p2": {"status": "complete", "review_presentations": 581942724, "training_seconds": 20169.349567900004, "reviews_per_second": 28852.825523247193, "peak_allocated_mib": 7452.494140625, "updates": 22078, "update_offset_end": 816886, "teacher_in_result": null, "sm185_run": {"training_seconds": 20220.48219250003, "reviews_per_second": 28779.863826187495, "peak_allocated_mib": 7453.7294921875}, "speed_ratio_vs_sm185": 1.0025}}

Update stream vs SM185: {"io-lo-p1": {"updates": [22078, 22078], "same_stream_updates": 22078, "same_stream_all": true, "loss_differs_updates": 22078, "mean_loss_arm_vs_sm185": [0.5203919950510241, 0.5233178310787224]}, "io-lo-p2": {"updates": [22078, 22078], "same_stream_updates": 22078, "same_stream_all": true, "loss_differs_updates": 22078, "mean_loss_arm_vs_sm185": [0.5162805753622657, 0.5206082921592993]}}

GPU minutes: 739.7
