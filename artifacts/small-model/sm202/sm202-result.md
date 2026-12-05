**SM202 verdict (wider card and note adapters, rank 16, on six-layer Tiny Instant-Only with session inputs + one extra pass (SM183, SM189)): NO GO**

| set / format | seeds | users | control LogLoss | rank-16 LogLoss | instant change | 95% CI | passes | 128+ answers |
|---|---|---|---|---|---|---|---|---|
| 732_ref | 1 | 723 | 0.277456 | 0.277447 | -0.003% | [-0.005, -0.002] | no | -0.008% |
| 732_t24 | 1 | 723 | 0.277697 | 0.277688 | -0.004% | [-0.005, -0.002] | no | -0.004% |
| decisive_ref | 1 | 761 | 0.278609 | 0.278602 | -0.003% | [-0.004, -0.002] | no | +0.004% |

Training speed rank-16 / control: 0.959 (budget >= 0.8)
GPU minutes: 153

```
{
 "format_cost": {
  "ctl": {
   "seeds": 1,
   "rule_users": 723,
   "nonfinite_users": [],
   "pending": false,
   "pct": 0.0871,
   "ci": [
    0.0796,
    0.0955
   ],
   "arm_logloss": 0.277697,
   "control_logloss": 0.277456,
   "users_better": 125,
   "answers_128_plus": {
    "pct": 0.0505,
    "ci": [
     0.0142,
     0.0814
    ]
   }
  },
  "r16": {
   "seeds": 1,
   "rule_users": 723,
   "nonfinite_users": [],
   "pending": false,
   "pct": 0.0866,
   "ci": [
    0.0792,
    0.0948
   ],
   "arm_logloss": 0.277688,
   "control_logloss": 0.277447,
   "users_better": 130,
   "answers_128_plus": {
    "pct": 0.0543,
    "ci": [
     0.0149,
     0.084
    ]
   }
  }
 },
 "control_vs_sm189_bctl": {
  "732_ref": {
   "seeds": 1,
   "rule_users": 723,
   "nonfinite_users": [],
   "pending": false,
   "pct": 0.0031,
   "ci": [
    0.002,
    0.0041
   ],
   "arm_logloss": 0.277456,
   "control_logloss": 0.277447,
   "users_better": 303,
   "answers_128_plus": {
    "pct": 0.0058,
    "ci": [
     -0.0086,
     0.0306
    ]
   }
  },
  "732_t24": {
   "seeds": 1,
   "rule_users": 723,
   "nonfinite_users": [],
   "pending": false,
   "pct": 0.0036,
   "ci": [
    0.0025,
    0.0049
   ],
   "arm_logloss": 0.277697,
   "control_logloss": 0.277687,
   "users_better": 312,
   "answers_128_plus": {
    "pct": 0.0059,
    "ci": [
     -0.0093,
     0.0171
    ]
   }
  },
  "decisive_ref": {
   "seeds": 1,
   "rule_users": 761,
   "nonfinite_users": [],
   "pending": false,
   "pct": 0.0019,
   "ci": [
    0.001,
    0.0029
   ],
   "arm_logloss": 0.278609,
   "control_logloss": 0.278604,
   "users_better": 324,
   "answers_128_plus": {
    "pct": 0.0011,
    "ci": [
     -0.0166,
     0.01
    ]
   }
  }
 },
 "cost": {
  "parameters": {
   "base": 185825,
   "r16": 195041,
   "added": 9216,
   "added_pct": 4.96
  },
  "int8_model_bytes": {
   "base": 226959,
   "r16": 236463,
   "added": 9504
  },
  "weight_macs_per_row": {
   "base": 164880,
   "r16": 174096,
   "added": 9216,
   "added_pct": 5.59
  },
  "state_bytes_per_card_and_note": 0
 },
 "first_seed_only": null,
 "second_seed_only": null
}
{
 "sm202-ctl": {
  "status": "complete",
  "users": 5500,
  "steps": 2750,
  "reviews": 222527100,
  "training_seconds": 2662.2,
  "reviews_per_second": 83588,
  "peak_allocated_mib": 7715,
  "commit": "b538cad0d2119e9fd3fa81eec955d88e76083b75",
  "trunk_parameters": 185825,
  "master_sha256": "f0e9d58e234c63e386e6d996cbad0693a32f0402dd58280eb543ba6513166f6c",
  "lora": null
 },
 "sm202-r16": {
  "status": "complete",
  "users": 5500,
  "steps": 2750,
  "reviews": 222527100,
  "training_seconds": 2777.2,
  "reviews_per_second": 80127,
  "peak_allocated_mib": 7757,
  "commit": "b538cad0d2119e9fd3fa81eec955d88e76083b75",
  "trunk_parameters": 195041,
  "master_sha256": "766542be5193822d2218a67555d6fe0b48980aded4fa18322b1c964aa4dc266e",
  "lora": {
   "rank": 16,
   "lr_group": "new",
   "scorer_arch": "w64-c1-d2p1u1-r16cn",
   "norms": {
    "card.a_in": [
     1.61038,
     11.37157
    ],
    "card.a_out": [
     1.17495,
     15.61248
    ],
    "card.d_in": [
     1.02196,
     12.08208
    ],
    "card.d_out": [
     1.02722,
     28.24152
    ],
    "card.g_in": [
     2.09373,
     8.24665
    ],
    "card.g_out": [
     0.3597,
     13.9258
    ],
    "note.a_in": [
     0.85312,
     3.39305
    ],
    "note.a_out": [
     0.7782,
     6.58197
    ],
    "note.d_in": [
     0.93974,
     12.29552
    ],
    "note.d_out": [
     0.8337,
     22.79117
    ],
    "note.g_in": [
     1.28421,
     4.16513
    ],
    "note.g_out": [
     0.64974,
     12.25302
    ]
   },
   "new_parameters": 9216
  }
 }
}
```
