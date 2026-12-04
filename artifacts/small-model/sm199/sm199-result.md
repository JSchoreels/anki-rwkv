**SM199 verdict (five-layer Tiny + shared-bottleneck writer vs the matched six-layer control, from scratch, Option B screen): PENDING**
**Seed-pair spread of the effect (2025 - 2026): 732_ref -0.111% / -0.165% (difference +0.054%); decisive_ref -0.151% / -0.141% (difference -0.011%)**

| comparison | set / format | users | control LogLoss | arm LogLoss | instant change | 95% CI | users better | 128+ answers |
|---|---|---|---|---|---|---|---|---|
| primary seed 2025: a25 vs b25 | 732_ref | 717 | 0.27967 | 0.27936 | -0.111% | [-0.146, -0.073] | 448 | +0.137% |
| primary seed 2025: a25 vs b25 | decisive_ref | 754 | 0.281524 | 0.281097 | -0.151% | [-0.197, -0.112] | 483 | -0.041% |
| primary seed 2025: a25 vs b25 | 732_t24 | 717 | 0.279788 | 0.279752 | -0.013% | [-0.049, +0.025] | 380 | +0.088% |
| primary seed 2026: a26 vs b26 | 732_ref | 717 | 0.279819 | 0.279358 | -0.165% | [-0.206, -0.126] | 493 | -0.100% |
| primary seed 2026: a26 vs b26 | decisive_ref | 754 | 0.281565 | 0.281169 | -0.141% | [-0.170, -0.112] | 507 | -0.237% |
| report only: c25 vs b25 (writer on six layers) | 732_ref | 717 | 0.27967 | 0.278952 | -0.257% | [-0.296, -0.219] | 531 | -0.253% |
| report only: c25 vs b25 (writer on six layers) | decisive_ref | 752 | 0.28259 | 0.281783 | -0.286% | [-0.369, -0.230] | 547 | -0.359% |
| report only: c25 vs b25 (writer on six layers) | 732_t24 | 717 | 0.279788 | 0.279338 | -0.161% | [-0.199, -0.125] | 463 | -0.204% |
| report only: a25 vs c25 (removing deck:1 with the writer in) | 732_ref | 717 | 0.278952 | 0.27936 | +0.146% | [+0.108, +0.183] | 231 | +0.390% |
| report only: a25 vs c25 (removing deck:1 with the writer in) | decisive_ref | 752 | 0.281783 | 0.282159 | +0.133% | [+0.097, +0.181] | 262 | +0.320% |
| report only: a25 vs c25 (removing deck:1 with the writer in) | 732_t24 | 717 | 0.279338 | 0.279752 | +0.148% | [+0.108, +0.189] | 257 | +0.292% |
| seed spread: b26 vs b25 (control) | 732_ref | 723 | 0.283279 | 0.283425 | +0.051% | [+0.016, +0.090] | 326 | -0.002% |
| seed spread: b26 vs b25 (control) | decisive_ref | 761 | 0.284498 | 0.284573 | +0.026% | [-0.022, +0.070] | 358 | +0.157% |
| seed spread: a26 vs a25 (writer arm) | 732_ref | 717 | 0.27936 | 0.279358 | -0.001% | [-0.037, +0.033] | 352 | -0.319% |
| seed spread: a26 vs a25 (writer arm) | decisive_ref | 754 | 0.281097 | 0.281169 | +0.025% | [-0.007, +0.055] | 367 | -0.032% |

Models: a25 = five-layer Tiny + shared-bottleneck writer, seed 2025; b25 = six-layer Tiny control, seed 2025; c25 = six-layer Tiny + shared-bottleneck writer, seed 2025; a26 = five-layer Tiny + shared-bottleneck writer, seed 2026; b26 = six-layer Tiny control, seed 2026

GPU minutes (SM199): 728

```
{
 "a25_vs_b25_732": {
  "users": 717,
  "gap": {
   "gap 1-15": {
    "pct": -0.0587,
    "ci": [
     -0.1019,
     -0.0119
    ]
   },
   "gap 16-63": {
    "pct": -0.0803,
    "ci": [
     -0.1267,
     -0.0319
    ]
   },
   "gap 64-511": {
    "pct": -0.1133,
    "ci": [
     -0.1559,
     -0.0704
    ]
   },
   "gap 512-4095": {
    "pct": -0.1188,
    "ci": [
     -0.1599,
     -0.072
    ]
   },
   "gap 4096+": {
    "pct": -0.1674,
    "ci": [
     -0.2543,
     -0.0798
    ]
   }
  },
  "within_user_auc": {
   "arm": 0.84108,
   "control": 0.84058,
   "pct": 0.052
  }
 },
 "a25_vs_b25_decisive": {
  "users": 754,
  "gap": {
   "gap 1-15": {
    "pct": -0.2129,
    "ci": [
     -0.4807,
     -0.0572
    ]
   },
   "gap 16-63": {
    "pct": -0.1097,
    "ci": [
     -0.1863,
     -0.0446
    ]
   },
   "gap 64-511": {
    "pct": -0.0979,
    "ci": [
     -0.1413,
     -0.0473
    ]
   },
   "gap 512-4095": {
    "pct": -0.144,
    "ci": [
     -0.1813,
     -0.1071
    ]
   },
   "gap 4096+": {
    "pct": -0.2027,
    "ci": [
     -0.2684,
     -0.1331
    ]
   }
  },
  "within_user_auc": {
   "arm": 0.84188,
   "control": 0.84127,
   "pct": 0.0799
  }
 },
 "a26_vs_b26_732": {
  "users": 717,
  "gap": {
   "gap 1-15": {
    "pct": -0.1081,
    "ci": [
     -0.1641,
     -0.0509
    ]
   },
   "gap 16-63": {
    "pct": -0.111,
    "ci": [
     -0.1524,
     -0.0675
    ]
   },
   "gap 64-511": {
    "pct": -0.1769,
    "ci": [
     -0.2335,
     -0.1265
    ]
   },
   "gap 512-4095": {
    "pct": -0.1883,
    "ci": [
     -0.2472,
     -0.1374
    ]
   },
   "gap 4096+": {
    "pct": -0.2071,
    "ci": [
     -0.295,
     -0.1153
    ]
   }
  },
  "within_user_auc": {
   "arm": 0.84097,
   "control": 0.84019,
   "pct": 0.0934
  }
 },
 "c25_vs_b25_732": {
  "users": 717,
  "gap": {
   "gap 1-15": {
    "pct": -0.1907,
    "ci": [
     -0.2367,
     -0.143
    ]
   },
   "gap 16-63": {
    "pct": -0.2233,
    "ci": [
     -0.2847,
     -0.1738
    ]
   },
   "gap 64-511": {
    "pct": -0.227,
    "ci": [
     -0.2666,
     -0.1893
    ]
   },
   "gap 512-4095": {
    "pct": -0.2521,
    "ci": [
     -0.298,
     -0.2117
    ]
   },
   "gap 4096+": {
    "pct": -0.3684,
    "ci": [
     -0.4675,
     -0.275
    ]
   }
  },
  "within_user_auc": {
   "arm": 0.84152,
   "control": 0.84058,
   "pct": 0.1155
  }
 }
}
{
 "sm199-a25": {
  "status": "complete",
  "arch": "w64-c1-d1p1u1",
  "writer": "shared24",
  "seed": 2025,
  "users": 5000,
  "steps": 5000,
  "reviews": 202522883,
  "training_seconds": 5646.3,
  "reviews_per_second": 35868,
  "peak_allocated_mib": 9634,
  "trunk_parameters": 166100,
  "writer_parameters": 18424,
  "writer_gate_means_last_window": {
   "a_mean_card": 0.073184,
   "a_mean_deck": 0.026794,
   "a_mean_note": 0.025954
  },
  "nonfinite_users": 0,
  "commit": "bef15a0417c7d271d46c8b5365d64b6290ae3967",
  "training_minutes": 94.1
 },
 "sm199-a26": {
  "status": "complete",
  "arch": "w64-c1-d1p1u1",
  "writer": "shared24",
  "seed": 2026,
  "users": 5000,
  "steps": 5000,
  "reviews": 202522883,
  "training_seconds": 6196.4,
  "reviews_per_second": 32684,
  "peak_allocated_mib": 9636,
  "trunk_parameters": 166100,
  "writer_parameters": 18424,
  "writer_gate_means_last_window": {
   "a_mean_card": 0.064277,
   "a_mean_deck": 0.035908,
   "a_mean_note": 0.024397
  },
  "nonfinite_users": 0,
  "commit": "bef15a0417c7d271d46c8b5365d64b6290ae3967",
  "training_minutes": 103.3
 },
 "sm199-b25": {
  "status": "complete",
  "arch": "w64-c1-d2p1u1",
  "writer": "none",
  "seed": 2025,
  "users": 5000,
  "steps": 5000,
  "reviews": 202522883,
  "training_seconds": 2605.0,
  "reviews_per_second": 77745,
  "peak_allocated_mib": 7744,
  "trunk_parameters": 185825,
  "writer_parameters": 0,
  "writer_gate_means_last_window": {},
  "nonfinite_users": 0,
  "commit": "bef15a0417c7d271d46c8b5365d64b6290ae3967",
  "training_minutes": 43.4
 },
 "sm199-b26": {
  "status": "complete",
  "arch": "w64-c1-d2p1u1",
  "writer": "none",
  "seed": 2026,
  "users": 5000,
  "steps": 5000,
  "reviews": 202522883,
  "training_seconds": 2835.6,
  "reviews_per_second": 71421,
  "peak_allocated_mib": 7733,
  "trunk_parameters": 185825,
  "writer_parameters": 0,
  "writer_gate_means_last_window": {},
  "nonfinite_users": 0,
  "commit": "bef15a0417c7d271d46c8b5365d64b6290ae3967",
  "training_minutes": 47.3
 },
 "sm199-c25": {
  "status": "complete",
  "arch": "w64-c1-d2p1u1",
  "writer": "shared24",
  "seed": 2025,
  "users": 5000,
  "steps": 5000,
  "reviews": 202522883,
  "training_seconds": 5998.6,
  "reviews_per_second": 33762,
  "peak_allocated_mib": 10813,
  "trunk_parameters": 185825,
  "writer_parameters": 18424,
  "writer_gate_means_last_window": {
   "a_mean_card": 0.056516,
   "a_mean_deck": 0.028325,
   "a_mean_note": 0.027445
  },
  "nonfinite_users": 0,
  "commit": "bef15a0417c7d271d46c8b5365d64b6290ae3967",
  "training_minutes": 100.0
 }
}
{
 "ok": true,
 "problems": [],
 "facts": {
  "run_tree_head": "bef15a0417c7d271d46c8b5365d64b6290ae3967",
  "max_reviews": "81920",
  "trainings": {
   "a25": {
    "ok": true,
    "status": "complete"
   },
   "b25": {
    "ok": true,
    "status": "complete"
   },
   "c25": {
    "ok": true,
    "status": "complete"
   },
   "a26": {
    "ok": true,
    "status": "complete"
   },
   "b26": {
    "ok": true,
    "status": "complete"
   }
  },
  "recipe": {
   "streams": "card,deck,note",
   "source": "user_id:0",
   "users": 5000,
   "max_reviews": 81920,
   "accum_users": 1,
   "muon_lr": 0.0025,
   "adamw_lr": 0.0007,
   "warmup": 20,
   "decay_start": 0.7,
   "clip": 1.0,
   "picard": 3,
   "unroll": 2,
   "workers": 6,
   "memory_fraction": 0.8,
   "smoke": 0,
   "user_list": "",
   "log_every": 100
  },
  "rows_732_b25/w8+s8hx8": 723,
  "rows_732_b25/w8+lr2.16.4q8x8": 723,
  "rows_732_a25/w8+s8hx8": 717,
  "rows_732_a25/w8+lr2.16.4q8x8": 717,
  "rows_732_b26/w8+s8hx8": 723,
  "rows_732_a26/w8+s8hx8": 717,
  "rows_732_c25/w8+s8hx8": 717,
  "rows_732_c25/w8+lr2.16.4q8x8": 717,
  "rows_decisive_b25/w8+s8hx8": 761,
  "rows_decisive_a25/w8+s8hx8": 754,
  "rows_decisive_b26/w8+s8hx8": 761,
  "rows_decisive_a26/w8+s8hx8": 754,
  "rows_decisive_c25/w8+s8hx8": 752
 }
}
```
