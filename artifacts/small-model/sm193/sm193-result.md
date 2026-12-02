**SM193 b-clock (v2-xa): NO GO at the 0.02% bar (passes 0.02%: False, passes 0.05%: False)**
**SM193 b-hist (v2-xabdfhijklmn): NO GO at the 0.05% bar (passes 0.02%: False, passes 0.05%: False)**

| arm | set / format | users | control LogLoss | arm LogLoss | instant difference | 95% CI | 128+ answers |
|---|---|---|---|---|---|---|---|
| b-clock | 732_ref | 723 | 0.277447 | 0.277423 | -0.0086% | [-0.0114, -0.0060] | -0.009% |
| b-clock | decisive_ref | 761 | 0.278604 | 0.278576 | -0.0101% | [-0.0126, -0.0077] | -0.009% |
| b-clock | 732_t24 | 723 | 0.277687 | 0.277667 | -0.0075% | [-0.0103, -0.0048] | +0.008% |
| b-hist | 732_ref | 723 | 0.277447 | 0.277453 | +0.0020% | [+0.0010, +0.0031] | +0.010% |
| b-hist | decisive_ref | 761 | 0.278604 | 0.278609 | +0.0018% | [+0.0010, +0.0025] | +0.004% |
| b-hist | 732_t24 | 723 | 0.277687 | 0.277695 | +0.0029% | [+0.0018, +0.0040] | +0.012% |

| model | T24 vs REF, 732 set | 95% CI |
|---|---|---|
| b-ctl | +0.0865% | [+0.0790, +0.0948] |
| b-clock | +0.0877% | [+0.0801, +0.0960] |
| b-hist | +0.0874% | [+0.0798, +0.0958] |

Models: b-ctl = six-layer Tiny Instant-Only with session inputs (SM183), retrained by the write-back screen's control recipe, seed 2025 (SM189); b-clock = the same with the wider clock inputs: time since the last review of the same note, deck and preset (SM193, obezag's v2-xa extension); b-hist = the same with card history summaries: last and longest successful interval, distinct study days (SM193, obezag's v2-xabdfhijklmn)

GPU minutes (SM193): 178

```
{
 "b-clock vs b-ctl 732 REF": {
  "users": 723,
  "gap": {
   "gap 1-15": {
    "pct": -0.0002,
    "ci": [
     -0.0033,
     0.0027
    ]
   },
   "gap 16-63": {
    "pct": -0.0011,
    "ci": [
     -0.0032,
     0.0011
    ]
   },
   "gap 64-511": {
    "pct": -0.008,
    "ci": [
     -0.0106,
     -0.0053
    ]
   },
   "gap 512-4095": {
    "pct": -0.0097,
    "ci": [
     -0.0139,
     -0.0054
    ]
   },
   "gap 4096+": {
    "pct": -0.0165,
    "ci": [
     -0.0227,
     -0.0106
    ]
   }
  }
 },
 "b-clock vs b-ctl decisive REF": {
  "users": 761,
  "gap": {
   "gap 1-15": {
    "pct": -0.0014,
    "ci": [
     -0.0035,
     0.0008
    ]
   },
   "gap 16-63": {
    "pct": -0.0023,
    "ci": [
     -0.0043,
     -0.0004
    ]
   },
   "gap 64-511": {
    "pct": -0.0093,
    "ci": [
     -0.0123,
     -0.0062
    ]
   },
   "gap 512-4095": {
    "pct": -0.0123,
    "ci": [
     -0.0154,
     -0.0093
    ]
   },
   "gap 4096+": {
    "pct": -0.015,
    "ci": [
     -0.0196,
     -0.0104
    ]
   }
  }
 },
 "b-hist vs b-ctl 732 REF": {
  "users": 723,
  "gap": {
   "gap 1-15": {
    "pct": 0.0006,
    "ci": [
     -0.0024,
     0.003
    ]
   },
   "gap 16-63": {
    "pct": 0.001,
    "ci": [
     -0.0006,
     0.0026
    ]
   },
   "gap 64-511": {
    "pct": 0.0009,
    "ci": [
     -0.0003,
     0.0021
    ]
   },
   "gap 512-4095": {
    "pct": 0.0038,
    "ci": [
     0.002,
     0.0057
    ]
   },
   "gap 4096+": {
    "pct": 0.0021,
    "ci": [
     -0.0004,
     0.0045
    ]
   }
  }
 },
 "b-hist vs b-ctl decisive REF": {
  "users": 761,
  "gap": {
   "gap 1-15": {
    "pct": 0.0016,
    "ci": [
     0.0001,
     0.0031
    ]
   },
   "gap 16-63": {
    "pct": 0.0014,
    "ci": [
     0.0,
     0.0028
    ]
   },
   "gap 64-511": {
    "pct": 0.0016,
    "ci": [
     0.0005,
     0.0027
    ]
   },
   "gap 512-4095": {
    "pct": 0.0016,
    "ci": [
     0.0006,
     0.0026
    ]
   },
   "gap 4096+": {
    "pct": 0.0027,
    "ci": [
     0.0008,
     0.0046
    ]
   }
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
  "sm193_inputs": null,
  "trunk_parameters": 185825
 },
 "b-clock": {
  "status": "complete",
  "users": 5500,
  "steps": 2750,
  "reviews": 222527100,
  "training_seconds": 2866.5,
  "reviews_per_second": 77630,
  "peak_allocated_mib": 7724,
  "commit": "4ff6dd6ee0af3a8c9064c702a07b399c565343fd",
  "sm193_inputs": "clock",
  "trunk_parameters": 186593
 },
 "b-hist": {
  "status": "complete",
  "users": 5500,
  "steps": 2750,
  "reviews": 222527100,
  "training_seconds": 2787.8,
  "reviews_per_second": 79823,
  "peak_allocated_mib": 7718,
  "commit": "4ff6dd6ee0af3a8c9064c702a07b399c565343fd",
  "sm193_inputs": "hist",
  "trunk_parameters": 186337
 }
}
{
 "ok": true,
 "problems": [],
 "facts": {
  "sm193_run_head": "4ff6dd6ee0af3a8c9064c702a07b399c565343fd",
  "trainings": {
   "b-ctl": {
    "status": "complete",
    "commit": "37b5561bce242e1eecec0bb0b1b01263a087b2db",
    "dirty": false,
    "args_ok": true,
    "base_ok": true,
    "inputs": "session",
    "sm193_inputs": "",
    "master_sha256_ok": true,
    "reviews": 222527100,
    "users": 5500,
    "master_sha256": "e0816e5a752c880193ad2e3aa46c6022d3862fefaec387838f7caa45a9bf80b0"
   },
   "b-clock": {
    "status": "complete",
    "commit": "4ff6dd6ee0af3a8c9064c702a07b399c565343fd",
    "dirty": false,
    "args_ok": true,
    "base_ok": true,
    "inputs": "session",
    "sm193_inputs": "clock",
    "master_sha256_ok": true,
    "reviews": 222527100,
    "users": 5500,
    "master_sha256": "77bad9f1dc83ff5ea0c442c3082f48be10c4a2d2b8024548f2229149d07c928a"
   },
   "b-hist": {
    "status": "complete",
    "commit": "4ff6dd6ee0af3a8c9064c702a07b399c565343fd",
    "dirty": false,
    "args_ok": true,
    "base_ok": true,
    "inputs": "session",
    "sm193_inputs": "hist",
    "master_sha256_ok": true,
    "reviews": 222527100,
    "users": 5500,
    "master_sha256": "66fcfb1bfbd6931f6f47d2607819d6e0ef28bb36ffe57bd5f8c4a659d3e04e37"
   }
  },
  "rows_732_b-ctl/w8+s8hx8": 723,
  "rows_732_b-ctl/w8+lr2.16.4q8x8": 723,
  "rows_732_b-clock/w8+s8hx8": 723,
  "rows_732_b-clock/w8+lr2.16.4q8x8": 723,
  "rows_732_b-hist/w8+s8hx8": 723,
  "rows_732_b-hist/w8+lr2.16.4q8x8": 723,
  "rows_decisive_b-ctl/w8+s8hx8": 761,
  "rows_decisive_b-clock/w8+s8hx8": 761,
  "rows_decisive_b-hist/w8+s8hx8": 762
 }
}
```
