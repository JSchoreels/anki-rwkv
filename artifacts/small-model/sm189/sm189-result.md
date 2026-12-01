**SM189 verdict (decision arm, six-layer Tiny Instant-Only with session inputs (SM183)): GO**
**Reproduction on the release (six-layer Tiny Instant-Only (SM130)): reproduced**

| arm | set / format | users | control LogLoss | arm LogLoss | instant change | 95% CI | 128+ answers |
|---|---|---|---|---|---|---|---|
| b | 732_ref | 720 | 0.275332 | 0.275083 | -0.090% | [-0.103, -0.080] | +0.058% |
| b | decisive_ref | 757 | 0.277413 | 0.277195 | -0.079% | [-0.090, -0.069] | -0.085% |
| b | 732_t24 | 720 | 0.275564 | 0.275404 | -0.058% | [-0.066, -0.052] | +0.068% |
| b | format_cost_wb | 720 | 0.275083 | 0.275404 | +0.117% | [+0.105, +0.129] | +0.054% |
| b | format_cost_ctl | 723 | 0.277447 | 0.277687 | +0.086% | [+0.079, +0.095] | +0.050% |
| a | 732_ref | 720 | 0.277334 | 0.277058 | -0.100% | [-0.113, -0.087] | +0.041% |
| a | 732_t24 | 720 | 0.277583 | 0.277398 | -0.067% | [-0.075, -0.060] | +0.036% |

GPU minutes: 525

```
{
 "b_732": {
  "users": 720,
  "gap": {
   "gap 1-15": {
    "pct": -0.0284,
    "ci": [
     -0.0347,
     -0.0219
    ]
   },
   "gap 16-63": {
    "pct": -0.0556,
    "ci": [
     -0.0649,
     -0.0472
    ]
   },
   "gap 64-511": {
    "pct": -0.0852,
    "ci": [
     -0.0976,
     -0.0731
    ]
   },
   "gap 512-4095": {
    "pct": -0.1078,
    "ci": [
     -0.1235,
     -0.0935
    ]
   },
   "gap 4096+": {
    "pct": -0.154,
    "ci": [
     -0.1868,
     -0.1248
    ]
   }
  },
  "within_user_auc": {
   "arm": 0.84875,
   "control": 0.84831,
   "pct": 0.0555
  }
 },
 "b_decisive": {
  "users": 757,
  "gap": {
   "gap 1-15": {
    "pct": -0.017,
    "ci": [
     -0.0246,
     -0.0096
    ]
   },
   "gap 16-63": {
    "pct": -0.0463,
    "ci": [
     -0.0551,
     -0.0381
    ]
   },
   "gap 64-511": {
    "pct": -0.069,
    "ci": [
     -0.0793,
     -0.0589
    ]
   },
   "gap 512-4095": {
    "pct": -0.097,
    "ci": [
     -0.1103,
     -0.0852
    ]
   },
   "gap 4096+": {
    "pct": -0.133,
    "ci": [
     -0.1652,
     -0.1076
    ]
   }
  },
  "within_user_auc": {
   "arm": 0.84912,
   "control": 0.84881,
   "pct": 0.0382
  }
 },
 "a_732": {
  "users": 720,
  "gap": {
   "gap 1-15": {
    "pct": -0.0242,
    "ci": [
     -0.0302,
     -0.0184
    ]
   },
   "gap 16-63": {
    "pct": -0.0507,
    "ci": [
     -0.0595,
     -0.0426
    ]
   },
   "gap 64-511": {
    "pct": -0.0943,
    "ci": [
     -0.1074,
     -0.0823
    ]
   },
   "gap 512-4095": {
    "pct": -0.1286,
    "ci": [
     -0.1463,
     -0.1126
    ]
   },
   "gap 4096+": {
    "pct": -0.1727,
    "ci": [
     -0.211,
     -0.1392
    ]
   }
  },
  "within_user_auc": {
   "arm": 0.84605,
   "control": 0.8456,
   "pct": 0.0556
  }
 }
}
{
 "sm189-a-ctl": {
  "status": "complete",
  "users": 5500,
  "steps": 2750,
  "reviews": 222527100,
  "training_seconds": 2810.1,
  "reviews_per_second": 79187,
  "peak_allocated_mib": 7710,
  "commit": "37b5561bce242e1eecec0bb0b1b01263a087b2db",
  "writer_parameters": 0,
  "trunk_parameters": 185057
 },
 "sm189-a-wb": {
  "status": "complete",
  "users": 5500,
  "steps": 2750,
  "reviews": 222527100,
  "training_seconds": 5493.9,
  "reviews_per_second": 40505,
  "peak_allocated_mib": 9976,
  "commit": "37b5561bce242e1eecec0bb0b1b01263a087b2db",
  "writer_parameters": 85136,
  "trunk_parameters": 185057
 },
 "sm189-b-ctl": {
  "status": "complete",
  "users": 5500,
  "steps": 2750,
  "reviews": 222527100,
  "training_seconds": 2668.0,
  "reviews_per_second": 83407,
  "peak_allocated_mib": 7715,
  "commit": "37b5561bce242e1eecec0bb0b1b01263a087b2db",
  "writer_parameters": 0,
  "trunk_parameters": 185825
 },
 "sm189-b-wb": {
  "status": "complete",
  "users": 5500,
  "steps": 2750,
  "reviews": 222527100,
  "training_seconds": 5467.9,
  "reviews_per_second": 40697,
  "peak_allocated_mib": 9977,
  "commit": "37b5561bce242e1eecec0bb0b1b01263a087b2db",
  "writer_parameters": 85136,
  "trunk_parameters": 185825
 }
}
{
 "users": 60,
 "max_abs_logloss": 4.499999999996174e-05
}
```
