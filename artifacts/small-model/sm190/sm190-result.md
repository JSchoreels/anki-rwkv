**SM190 verdict (five-layer Tiny with write-back vs the six-layer control, session base): NO GO**
**Five-layer without writers enough (same rule): False**
**Release base (a5-wb vs a-ctl, 732 set): worse**

| comparison | set / format | users | control LogLoss | arm LogLoss | instant change | 95% CI | 128+ answers |
|---|---|---|---|---|---|---|---|
| B_primary b5-wb vs b-ctl | 732_ref | 720 | 0.275332 | 0.276001 | +0.243% | [+0.215, +0.274] | +0.548% |
| B_primary b5-wb vs b-ctl | decisive_ref | 757 | 0.277413 | 0.278084 | +0.242% | [+0.210, +0.276] | +0.081% |
| B_primary b5-wb vs b-ctl | 732_t24 | 720 | 0.275564 | 0.276385 | +0.298% | [+0.268, +0.330] | +0.539% |
| B b5-wb vs b-wb | 732_ref | 720 | 0.275083 | 0.276001 | +0.334% | [+0.304, +0.366] | +0.490% |
| B b5-wb vs b-wb | decisive_ref | 757 | 0.277195 | 0.278084 | +0.321% | [+0.288, +0.354] | +0.166% |
| B b5-wb vs b-wb | 732_t24 | 720 | 0.275404 | 0.276385 | +0.356% | [+0.326, +0.389] | +0.471% |
| B b5-ctl vs b-ctl | 732_ref | 723 | 0.277447 | 0.278414 | +0.348% | [+0.317, +0.384] | +0.427% |
| B b5-ctl vs b-ctl | decisive_ref | 761 | 0.278604 | 0.27957 | +0.347% | [+0.311, +0.387] | +0.195% |
| B b5-ctl vs b-ctl | 732_t24 | 723 | 0.277687 | 0.278677 | +0.356% | [+0.324, +0.392] | +0.441% |
| B b5-wb vs b5-ctl | 732_ref | 720 | 0.276292 | 0.276001 | -0.105% | [-0.121, -0.093] | +0.081% |
| B b5-wb vs b5-ctl | decisive_ref | 757 | 0.278352 | 0.278084 | -0.096% | [-0.108, -0.085] | -0.113% |
| B b5-wb vs b5-ctl | 732_t24 | 720 | 0.276548 | 0.276385 | -0.059% | [-0.068, -0.050] | +0.089% |
| A a5-wb vs a-ctl | 732_ref | 720 | 0.277334 | 0.277925 | +0.213% | [+0.185, +0.245] | +0.461% |
| A a5-wb vs a-ctl | 732_t24 | 720 | 0.277583 | 0.278326 | +0.268% | [+0.238, +0.301] | +0.421% |
| A a5-wb vs a-wb | 732_ref | 720 | 0.277058 | 0.277925 | +0.313% | [+0.284, +0.346] | +0.419% |
| A a5-wb vs a-wb | 732_t24 | 720 | 0.277398 | 0.278326 | +0.335% | [+0.303, +0.370] | +0.385% |
| A a5-ctl vs a-ctl | 732_ref | 723 | 0.279508 | 0.280423 | +0.327% | [+0.297, +0.359] | +0.366% |
| A a5-ctl vs a-ctl | 732_t24 | 723 | 0.279765 | 0.280694 | +0.332% | [+0.301, +0.367] | +0.381% |

Models: b-ctl = six-layer, no writers (SM189 control, session base); b-wb = six-layer + writers (SM189, session base); b5-wb = five-layer + writers (SM190, session base); b5-ctl = five-layer, no writers (SM190, session base); a-ctl = six-layer, no writers (SM189 control, release base); a-wb = six-layer + writers (SM189, release base); a5-wb = five-layer + writers (SM190, release base); a5-ctl = five-layer, no writers (SM190, release base)

GPU minutes (SM190): 509

```
{
 "b5wb_vs_bctl_732": {
  "users": 720,
  "gap": {
   "gap 1-15": {
    "pct": 0.1999,
    "ci": [
     0.1681,
     0.2317
    ]
   },
   "gap 16-63": {
    "pct": 0.1888,
    "ci": [
     0.1624,
     0.2152
    ]
   },
   "gap 64-511": {
    "pct": 0.1951,
    "ci": [
     0.1709,
     0.2193
    ]
   },
   "gap 512-4095": {
    "pct": 0.2148,
    "ci": [
     0.1865,
     0.2472
    ]
   },
   "gap 4096+": {
    "pct": 0.3803,
    "ci": [
     0.308,
     0.4714
    ]
   }
  },
  "within_user_auc": {
   "arm": 0.8474,
   "control": 0.84831,
   "pct": -0.0996
  }
 },
 "b5wb_vs_bctl_decisive": {
  "users": 757,
  "gap": {
   "gap 1-15": {
    "pct": 0.2118,
    "ci": [
     0.1826,
     0.2448
    ]
   },
   "gap 16-63": {
    "pct": 0.2002,
    "ci": [
     0.1664,
     0.2433
    ]
   },
   "gap 64-511": {
    "pct": 0.2093,
    "ci": [
     0.1818,
     0.2382
    ]
   },
   "gap 512-4095": {
    "pct": 0.199,
    "ci": [
     0.1685,
     0.233
    ]
   },
   "gap 4096+": {
    "pct": 0.3626,
    "ci": [
     0.3001,
     0.4312
    ]
   }
  },
  "within_user_auc": {
   "arm": 0.84787,
   "control": 0.84881,
   "pct": -0.113
  }
 },
 "b5wb_vs_bwb_732": {
  "users": 720,
  "gap": {
   "gap 1-15": {
    "pct": 0.2283,
    "ci": [
     0.1972,
     0.2591
    ]
   },
   "gap 16-63": {
    "pct": 0.2446,
    "ci": [
     0.2188,
     0.27
    ]
   },
   "gap 64-511": {
    "pct": 0.2806,
    "ci": [
     0.2551,
     0.3066
    ]
   },
   "gap 512-4095": {
    "pct": 0.323,
    "ci": [
     0.2928,
     0.3567
    ]
   },
   "gap 4096+": {
    "pct": 0.5352,
    "ci": [
     0.4641,
     0.6266
    ]
   }
  },
  "within_user_auc": {
   "arm": 0.8474,
   "control": 0.84875,
   "pct": -0.1555
  }
 }
}
{
 "sm189-a-ctl": {
  "status": "complete",
  "arch": null,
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
  "arch": null,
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
  "arch": null,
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
  "arch": null,
  "users": 5500,
  "steps": 2750,
  "reviews": 222527100,
  "training_seconds": 5467.9,
  "reviews_per_second": 40697,
  "peak_allocated_mib": 9977,
  "commit": "37b5561bce242e1eecec0bb0b1b01263a087b2db",
  "writer_parameters": 85136,
  "trunk_parameters": 185825
 },
 "sm190-a5-ctl": {
  "status": "complete",
  "arch": "w64-c1-d1p1u1",
  "users": 5500,
  "steps": 2750,
  "reviews": 222527100,
  "training_seconds": 2373.7,
  "reviews_per_second": 93747,
  "peak_allocated_mib": 6527,
  "commit": "9ed021a8205b1959ce3620b8ace167ab3fd0a235",
  "writer_parameters": 0,
  "trunk_parameters": 165332
 },
 "sm190-a5-wb": {
  "status": "complete",
  "arch": "w64-c1-d1p1u1",
  "users": 5500,
  "steps": 2750,
  "reviews": 222527100,
  "training_seconds": 5291.1,
  "reviews_per_second": 42057,
  "peak_allocated_mib": 8799,
  "commit": "9ed021a8205b1959ce3620b8ace167ab3fd0a235",
  "writer_parameters": 85136,
  "trunk_parameters": 165332
 },
 "sm190-b5-ctl": {
  "status": "complete",
  "arch": "w64-c1-d1p1u1",
  "users": 5500,
  "steps": 2750,
  "reviews": 222527100,
  "training_seconds": 2517.3,
  "reviews_per_second": 88399,
  "peak_allocated_mib": 6535,
  "commit": "9ed021a8205b1959ce3620b8ace167ab3fd0a235",
  "writer_parameters": 0,
  "trunk_parameters": 166100
 },
 "sm190-b5-wb": {
  "status": "complete",
  "arch": "w64-c1-d1p1u1",
  "users": 5500,
  "steps": 2750,
  "reviews": 222527100,
  "training_seconds": 5422.0,
  "reviews_per_second": 41042,
  "peak_allocated_mib": 8803,
  "commit": "9ed021a8205b1959ce3620b8ace167ab3fd0a235",
  "writer_parameters": 85136,
  "trunk_parameters": 166100
 }
}
{
 "ok": true,
 "problems": [],
 "facts": {
  "run_tree_head": "9ed021a8205b1959ce3620b8ace167ab3fd0a235",
  "changed_since_sm189_run": [
   "scripts/sm189_train.py"
  ],
  "sm189_trainings": {
   "b-ctl": {
    "status": "complete",
    "commit": "37b5561bce242e1eecec0bb0b1b01263a087b2db",
    "dirty": false,
    "recipe_hash": "7d4de840d380ce7e",
    "base_sha256": "8756f467bc367a4bccc34d615c92eb1d7825c8b35fe0d498aa1c4aa12e7cfb19",
    "sm179_inputs": "session",
    "master_sha256_ok": true
   },
   "b-wb": {
    "status": "complete",
    "commit": "37b5561bce242e1eecec0bb0b1b01263a087b2db",
    "dirty": false,
    "recipe_hash": "7d4de840d380ce7e",
    "base_sha256": "8756f467bc367a4bccc34d615c92eb1d7825c8b35fe0d498aa1c4aa12e7cfb19",
    "sm179_inputs": "session",
    "master_sha256_ok": true,
    "writers_present": true
   },
   "a-ctl": {
    "status": "complete",
    "commit": "37b5561bce242e1eecec0bb0b1b01263a087b2db",
    "dirty": false,
    "recipe_hash": "7d4de840d380ce7e",
    "base_sha256": "23f037282379199bd113a5297737c920fcbefd702b7b76eecc0095b8a31186a2",
    "sm179_inputs": "",
    "master_sha256_ok": true
   },
   "a-wb": {
    "status": "complete",
    "commit": "37b5561bce242e1eecec0bb0b1b01263a087b2db",
    "dirty": false,
    "recipe_hash": "7d4de840d380ce7e",
    "base_sha256": "23f037282379199bd113a5297737c920fcbefd702b7b76eecc0095b8a31186a2",
    "sm179_inputs": "",
    "master_sha256_ok": true,
    "writers_present": true
   }
  },
  "recipe_hash": "7d4de840d380ce7e",
  "sm189_rows_732_b-ctl/w8+s8hx8": 723,
  "sm189_rows_732_b-ctl/w8+lr2.16.4q8x8": 723,
  "sm189_rows_732_b-wb/w8+s8hx8": 720,
  "sm189_rows_732_b-wb/w8+lr2.16.4q8x8": 720,
  "sm189_rows_732_a-ctl/w8+s8hx8": 723,
  "sm189_rows_732_a-ctl/w8+lr2.16.4q8x8": 723,
  "sm189_rows_732_a-wb/w8+s8hx8": 720,
  "sm189_rows_732_a-wb/w8+lr2.16.4q8x8": 720,
  "sm189_rows_decisive_b-ctl/w8+s8hx8": 761,
  "sm189_rows_decisive_b-wb/w8+s8hx8": 757,
  "sm190_trainings": {
   "b5-wb": {
    "ok": true,
    "recipe_hash": "7d4de840d380ce7e"
   },
   "b5-ctl": {
    "ok": true,
    "recipe_hash": "7d4de840d380ce7e"
   },
   "a5-wb": {
    "ok": true,
    "recipe_hash": "7d4de840d380ce7e"
   },
   "a5-ctl": {
    "ok": true,
    "recipe_hash": "7d4de840d380ce7e"
   }
  }
 }
}
```
