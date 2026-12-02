**SM191 verdict (seed-noise check for the free-change bar): the 0.02% free-change bar stands**
**Seed noise N (largest absolute instant difference over 9 comparisons): 0.0075%; largest absolute CI bound: 0.0120%**

| comparison | set / format | users | control LogLoss | arm LogLoss | instant difference | 95% CI | 128+ answers |
|---|---|---|---|---|---|---|---|
| b-ctl-s1 vs b-ctl | 732_ref | 723 | 0.277447 | 0.277463 | +0.0056% | [+0.0019, +0.0091] | +0.023% |
| b-ctl-s1 vs b-ctl | decisive_ref | 761 | 0.278604 | 0.278614 | +0.0035% | [+0.0005, +0.0066] | -0.002% |
| b-ctl-s1 vs b-ctl | 732_t24 | 723 | 0.277687 | 0.277708 | +0.0075% | [+0.0035, +0.0114] | +0.021% |
| b-ctl-s2 vs b-ctl | 732_ref | 723 | 0.277447 | 0.277457 | +0.0034% | [-0.0000, +0.0072] | -0.014% |
| b-ctl-s2 vs b-ctl | decisive_ref | 761 | 0.278604 | 0.278611 | +0.0025% | [+0.0000, +0.0050] | -0.009% |
| b-ctl-s2 vs b-ctl | 732_t24 | 723 | 0.277687 | 0.277688 | +0.0002% | [-0.0033, +0.0042] | -0.017% |
| b-ctl-s2 vs b-ctl-s1 | 732_ref | 723 | 0.277463 | 0.277457 | -0.0022% | [-0.0064, +0.0022] | -0.037% |
| b-ctl-s2 vs b-ctl-s1 | decisive_ref | 761 | 0.278614 | 0.278611 | -0.0010% | [-0.0043, +0.0024] | -0.007% |
| b-ctl-s2 vs b-ctl-s1 | 732_t24 | 723 | 0.277708 | 0.277688 | -0.0073% | [-0.0120, -0.0023] | -0.038% |

| model | T24 vs REF, 732 set | 95% CI |
|---|---|---|
| b-ctl | +0.0865% | [+0.0790, +0.0948] |
| b-ctl-s1 | +0.0885% | [+0.0806, +0.0970] |
| b-ctl-s2 | +0.0834% | [+0.0758, +0.0917] |

Models: b-ctl = six-layer Tiny Instant-Only with session inputs (SM183), SM189 control retrained, seed 2025 (SM189); b-ctl-s1 = the same, seed 100000 (SM191); b-ctl-s2 = the same, seed 200000 (SM191)

GPU minutes (SM191): 171

```
{
 "b-ctl-s1 vs b-ctl 732 REF": {
  "users": 723,
  "gap": {
   "gap 1-15": {
    "pct": -0.0029,
    "ci": [
     -0.0108,
     0.0042
    ]
   },
   "gap 16-63": {
    "pct": -0.0014,
    "ci": [
     -0.0066,
     0.0043
    ]
   },
   "gap 64-511": {
    "pct": 0.0009,
    "ci": [
     -0.0033,
     0.0048
    ]
   },
   "gap 512-4095": {
    "pct": 0.0114,
    "ci": [
     0.0066,
     0.0159
    ]
   },
   "gap 4096+": {
    "pct": 0.0124,
    "ci": [
     0.0031,
     0.0216
    ]
   }
  },
  "within_user_auc": {
   "arm": 0.84817,
   "control": 0.84816,
   "pct": 0.0015
  }
 },
 "b-ctl-s1 vs b-ctl decisive REF": {
  "users": 761,
  "gap": {
   "gap 1-15": {
    "pct": -0.0071,
    "ci": [
     -0.014,
     -0.0007
    ]
   },
   "gap 16-63": {
    "pct": -0.002,
    "ci": [
     -0.0069,
     0.0025
    ]
   },
   "gap 64-511": {
    "pct": 0.002,
    "ci": [
     -0.0017,
     0.0057
    ]
   },
   "gap 512-4095": {
    "pct": 0.0054,
    "ci": [
     0.002,
     0.0092
    ]
   },
   "gap 4096+": {
    "pct": 0.0102,
    "ci": [
     0.0038,
     0.0174
    ]
   }
  },
  "within_user_auc": {
   "arm": 0.84854,
   "control": 0.84854,
   "pct": -0.0008
  }
 },
 "b-ctl-s2 vs b-ctl 732 REF": {
  "users": 723,
  "gap": {
   "gap 1-15": {
    "pct": 0.004,
    "ci": [
     -0.0072,
     0.0185
    ]
   },
   "gap 16-63": {
    "pct": -0.0022,
    "ci": [
     -0.0077,
     0.0028
    ]
   },
   "gap 64-511": {
    "pct": 0.002,
    "ci": [
     -0.002,
     0.0061
    ]
   },
   "gap 512-4095": {
    "pct": 0.0039,
    "ci": [
     -0.0002,
     0.0081
    ]
   },
   "gap 4096+": {
    "pct": 0.0086,
    "ci": [
     -0.0016,
     0.0215
    ]
   }
  },
  "within_user_auc": {
   "arm": 0.84815,
   "control": 0.84816,
   "pct": -0.0019
  }
 },
 "b-ctl-s2 vs b-ctl decisive REF": {
  "users": 761,
  "gap": {
   "gap 1-15": {
    "pct": -0.0031,
    "ci": [
     -0.0081,
     0.0022
    ]
   },
   "gap 16-63": {
    "pct": -0.0001,
    "ci": [
     -0.0046,
     0.0044
    ]
   },
   "gap 64-511": {
    "pct": 0.0035,
    "ci": [
     -0.0006,
     0.0073
    ]
   },
   "gap 512-4095": {
    "pct": 0.0037,
    "ci": [
     0.0008,
     0.0068
    ]
   },
   "gap 4096+": {
    "pct": 0.0026,
    "ci": [
     -0.0018,
     0.007
    ]
   }
  },
  "within_user_auc": {
   "arm": 0.84852,
   "control": 0.84854,
   "pct": -0.003
  }
 },
 "b-ctl-s2 vs b-ctl-s1 732 REF": {
  "users": 723,
  "gap": {
   "gap 1-15": {
    "pct": 0.0069,
    "ci": [
     -0.0052,
     0.0205
    ]
   },
   "gap 16-63": {
    "pct": -0.0008,
    "ci": [
     -0.0064,
     0.0044
    ]
   },
   "gap 64-511": {
    "pct": 0.0012,
    "ci": [
     -0.0032,
     0.0057
    ]
   },
   "gap 512-4095": {
    "pct": -0.0075,
    "ci": [
     -0.013,
     -0.0019
    ]
   },
   "gap 4096+": {
    "pct": -0.0038,
    "ci": [
     -0.0147,
     0.0082
    ]
   }
  },
  "within_user_auc": {
   "arm": 0.84815,
   "control": 0.84817,
   "pct": -0.0034
  }
 },
 "b-ctl-s2 vs b-ctl-s1 decisive REF": {
  "users": 761,
  "gap": {
   "gap 1-15": {
    "pct": 0.0041,
    "ci": [
     -0.0023,
     0.0103
    ]
   },
   "gap 16-63": {
    "pct": 0.0019,
    "ci": [
     -0.0029,
     0.0068
    ]
   },
   "gap 64-511": {
    "pct": 0.0015,
    "ci": [
     -0.0033,
     0.006
    ]
   },
   "gap 512-4095": {
    "pct": -0.0018,
    "ci": [
     -0.0056,
     0.0019
    ]
   },
   "gap 4096+": {
    "pct": -0.0076,
    "ci": [
     -0.0155,
     -0.0
    ]
   }
  },
  "within_user_auc": {
   "arm": 0.84852,
   "control": 0.84854,
   "pct": -0.0022
  }
 }
}
{
 "b-ctl": {
  "status": "complete",
  "users": 5500,
  "steps": 2750,
  "reviews": 222527100,
  "training_seconds": 2668.0,
  "reviews_per_second": 83407,
  "peak_allocated_mib": 7715,
  "commit": "37b5561bce242e1eecec0bb0b1b01263a087b2db",
  "seed": 2025
 },
 "b-ctl-s1": {
  "status": "complete",
  "users": 5500,
  "steps": 2750,
  "reviews": 222380854,
  "training_seconds": 2737.0,
  "reviews_per_second": 81250,
  "peak_allocated_mib": 7723,
  "commit": "37b5561bce242e1eecec0bb0b1b01263a087b2db",
  "seed": 100000
 },
 "b-ctl-s2": {
  "status": "complete",
  "users": 5500,
  "steps": 2750,
  "reviews": 222497576,
  "training_seconds": 2747.0,
  "reviews_per_second": 80998,
  "peak_allocated_mib": 7753,
  "commit": "37b5561bce242e1eecec0bb0b1b01263a087b2db",
  "seed": 200000
 }
}
{
 "ok": true,
 "problems": [],
 "facts": {
  "run_tree_head": "37b5561bce242e1eecec0bb0b1b01263a087b2db",
  "run_tree_dirty": false,
  "trainings": {
   "b-ctl": {
    "status": "complete",
    "commit": "37b5561bce242e1eecec0bb0b1b01263a087b2db",
    "dirty": false,
    "seed": 2025,
    "args_ok": true,
    "base_ok": true,
    "inputs": "session",
    "master_sha256_ok": true,
    "reviews": 222527100,
    "users": 5500,
    "users_as_predicted": true,
    "master_sha256": "e0816e5a752c880193ad2e3aa46c6022d3862fefaec387838f7caa45a9bf80b0"
   },
   "b-ctl-s1": {
    "status": "complete",
    "commit": "37b5561bce242e1eecec0bb0b1b01263a087b2db",
    "dirty": false,
    "seed": 100000,
    "args_ok": true,
    "base_ok": true,
    "inputs": "session",
    "master_sha256_ok": true,
    "reviews": 222380854,
    "users": 5500,
    "users_as_predicted": true,
    "master_sha256": "676ae59448b18439ac0a658caeb763bc3801bc348c6fca89da6205a2560e6b25"
   },
   "b-ctl-s2": {
    "status": "complete",
    "commit": "37b5561bce242e1eecec0bb0b1b01263a087b2db",
    "dirty": false,
    "seed": 200000,
    "args_ok": true,
    "base_ok": true,
    "inputs": "session",
    "master_sha256_ok": true,
    "reviews": 222497576,
    "users": 5500,
    "users_as_predicted": true,
    "master_sha256": "b227f532e603d1172846c92f6e0e3e10e964eb7e4feb34adead87dbe79653042"
   }
  },
  "rows_732_b-ctl/w8+s8hx8": 723,
  "rows_732_b-ctl/w8+lr2.16.4q8x8": 723,
  "rows_732_b-ctl-s1/w8+s8hx8": 723,
  "rows_732_b-ctl-s1/w8+lr2.16.4q8x8": 723,
  "rows_732_b-ctl-s2/w8+s8hx8": 723,
  "rows_732_b-ctl-s2/w8+lr2.16.4q8x8": 723,
  "rows_decisive_b-ctl/w8+s8hx8": 761,
  "rows_decisive_b-ctl-s1/w8+s8hx8": 761,
  "rows_decisive_b-ctl-s2/w8+s8hx8": 761
 }
}
```
