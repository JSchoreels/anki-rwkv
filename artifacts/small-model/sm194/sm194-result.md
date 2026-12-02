**SM194 b-create (v2-xab + v2-xabdf (batch part)): PENDING at the 0.02% bar (passes 0.02%: None, passes 0.05%: None)**
**SM194 b-sib (v2-xabd): PENDING at the 0.02% bar (passes 0.02%: None, passes 0.05%: None)**
**DQ07 b-ctl-ids64: NO FIX NEEDED (within 0.02%)**
**DQ07 b-ctl-notes64: WORSE (beyond +0.02%, CI above 0)**

| arm | set / format | users | control LogLoss | arm LogLoss | instant difference | 95% CI | 128+ answers |
|---|---|---|---|---|---|---|---|
| b-create | 732_ref | 723 | 0.277447 | 0.277426 | -0.0075% | [-0.0105, -0.0048] | -0.001% |
| b-create | decisive_ref | 761 | 0.278604 | 0.278585 | -0.0068% | [-0.0095, -0.0041] | -0.009% |
| b-create | 732_t24 | 723 | 0.277687 | 0.277666 | -0.0076% | [-0.0105, -0.0049] | +0.011% |
| b-create | 732_ref_existing | 708 | 0.271824 | 0.271809 | -0.0055% | [-0.0088, -0.0024] |  |
| b-sib | 732_ref | 723 | 0.277447 | 0.277433 | -0.0051% | [-0.0089, -0.0013] | -0.003% |
| b-sib | decisive_ref | 761 | 0.278604 | 0.278591 | -0.0047% | [-0.0083, -0.0011] | -0.004% |
| b-sib | 732_t24 | 723 | 0.277687 | 0.277673 | -0.0053% | [-0.0092, -0.0014] | +0.001% |
| b-sib | 732_ref_existing | 708 | 0.271824 | 0.271804 | -0.0072% | [-0.0120, -0.0024] |  |
| b-create | 732_ref_deleted (report only) | 617 | 0.298664 | 0.298621 | -0.0144% | [-0.0199, -0.0086] |  |
| b-sib | 732_ref_deleted (report only) | 617 | 0.298664 | 0.29867 | +0.0020% | [+0.0000, +0.0040] |  |

DQ07 (b-ctl rescored, 732 set, REF, against SM189's b-ctl rows):

| scoring | subset | users | control LogLoss | rescored LogLoss | difference | 95% CI | 128+ answers |
|---|---|---|---|---|---|---|---|
| b-ctl-ids64 | benchmark | 723 | 0.277447 | 0.277443 | -0.0015% | [-0.0034, +0.0006] | -0.009% |
| b-ctl-ids64 | benchmark_existing | 708 | 0.271824 | 0.27182 | -0.0012% | [-0.0033, +0.0011] |  |
| b-ctl-ids64 | benchmark_deleted | 617 | 0.298664 | 0.298657 | -0.0024% | [-0.0054, +0.0008] |  |
| b-ctl-notes64 | benchmark | 723 | 0.277447 | 0.277533 | +0.0310% | [+0.0163, +0.0468] | -0.041% |
| b-ctl-notes64 | benchmark_existing | 708 | 0.271824 | 0.271853 | +0.0107% | [+0.0055, +0.0167] |  |
| b-ctl-notes64 | benchmark_deleted | 617 | 0.298664 | 0.298964 | +0.1006% | [+0.0454, +0.1506] |  |

| model | T24 vs REF, 732 set | 95% CI |
|---|---|---|
| b-ctl | +0.0865% | [+0.0790, +0.0948] |
| b-create | +0.0865% | [+0.0790, +0.0949] |
| b-sib | +0.0863% | [+0.0787, +0.0948] |

Models: b-ctl = six-layer Tiny Instant-Only with session inputs (SM183), retrained by the write-back screen's control recipe, seed 2025 (SM189); b-create = the same with creation-time inputs: delay from card creation to first review, note batch gap and flag (SM194, obezag's v2-xab and the batch part of v2-xabdf); b-sib = the same with sibling inputs: siblings created so far, creation rank, one-creation-event flag (SM194, obezag's v2-xabd); b-ctl-ids64 = SM189's b-ctl scored with int64 entity ids (DQ07, codes); b-ctl-notes64 = SM189's b-ctl scored with int64 ids and one note per deleted card (DQ07, notes)

GPU minutes (SM194): 206

```
{
 "b-create vs b-ctl 732 REF": {
  "users": 723,
  "gap": {
   "gap 1-15": {
    "pct": -0.0008,
    "ci": [
     -0.0067,
     0.0047
    ]
   },
   "gap 16-63": {
    "pct": -0.0012,
    "ci": [
     -0.0048,
     0.0026
    ]
   },
   "gap 64-511": {
    "pct": -0.009,
    "ci": [
     -0.0132,
     -0.0049
    ]
   },
   "gap 512-4095": {
    "pct": -0.0115,
    "ci": [
     -0.016,
     -0.0073
    ]
   },
   "gap 4096+": {
    "pct": -0.0085,
    "ci": [
     -0.0139,
     -0.0033
    ]
   }
  }
 },
 "b-create vs b-ctl decisive REF": {
  "users": 761,
  "gap": {
   "gap 1-15": {
    "pct": -0.0026,
    "ci": [
     -0.0063,
     0.0011
    ]
   },
   "gap 16-63": {
    "pct": -0.0029,
    "ci": [
     -0.0065,
     0.0008
    ]
   },
   "gap 64-511": {
    "pct": -0.0077,
    "ci": [
     -0.0115,
     -0.0042
    ]
   },
   "gap 512-4095": {
    "pct": -0.0106,
    "ci": [
     -0.0148,
     -0.007
    ]
   },
   "gap 4096+": {
    "pct": -0.0094,
    "ci": [
     -0.014,
     -0.0047
    ]
   }
  }
 },
 "b-sib vs b-ctl 732 REF": {
  "users": 723,
  "gap": {
   "gap 1-15": {
    "pct": -0.0014,
    "ci": [
     -0.004,
     0.0016
    ]
   },
   "gap 16-63": {
    "pct": -0.0026,
    "ci": [
     -0.005,
     -0.0004
    ]
   },
   "gap 64-511": {
    "pct": -0.0041,
    "ci": [
     -0.0076,
     -0.001
    ]
   },
   "gap 512-4095": {
    "pct": -0.0054,
    "ci": [
     -0.0098,
     -0.0007
    ]
   },
   "gap 4096+": {
    "pct": -0.0095,
    "ci": [
     -0.021,
     0.0031
    ]
   }
  }
 },
 "b-sib vs b-ctl decisive REF": {
  "users": 761,
  "gap": {
   "gap 1-15": {
    "pct": 0.0009,
    "ci": [
     -0.001,
     0.0029
    ]
   },
   "gap 16-63": {
    "pct": 0.0003,
    "ci": [
     -0.0014,
     0.0019
    ]
   },
   "gap 64-511": {
    "pct": -0.0012,
    "ci": [
     -0.0035,
     0.0011
    ]
   },
   "gap 512-4095": {
    "pct": -0.0054,
    "ci": [
     -0.0092,
     -0.0016
    ]
   },
   "gap 4096+": {
    "pct": -0.0153,
    "ci": [
     -0.0263,
     -0.0057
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
  "sm194_inputs": null,
  "trunk_parameters": 185825
 },
 "b-create": {
  "status": "complete",
  "users": 5500,
  "steps": 2750,
  "reviews": 222527100,
  "training_seconds": 2821.5,
  "reviews_per_second": 78868,
  "peak_allocated_mib": 7718,
  "commit": "1ad7cd22bb4185650845429888673bf7c436f9ad",
  "sm194_inputs": "create",
  "trunk_parameters": 186337
 },
 "b-sib": {
  "status": "complete",
  "users": 5500,
  "steps": 2750,
  "reviews": 222527100,
  "training_seconds": 2895.8,
  "reviews_per_second": 76844,
  "peak_allocated_mib": 7716,
  "commit": "1ad7cd22bb4185650845429888673bf7c436f9ad",
  "sm194_inputs": "sib",
  "trunk_parameters": 186209
 }
}
{
 "ok": true,
 "problems": [],
 "facts": {
  "sm194_run_head": "1ad7cd22bb4185650845429888673bf7c436f9ad",
  "trainings": {
   "b-ctl": {
    "status": "complete",
    "commit": "37b5561bce242e1eecec0bb0b1b01263a087b2db",
    "dirty": false,
    "args_ok": true,
    "base_ok": true,
    "inputs": "session",
    "sm194_inputs": "",
    "master_sha256_ok": true,
    "reviews": 222527100,
    "users": 5500,
    "master_sha256": "e0816e5a752c880193ad2e3aa46c6022d3862fefaec387838f7caa45a9bf80b0"
   },
   "b-create": {
    "status": "complete",
    "commit": "1ad7cd22bb4185650845429888673bf7c436f9ad",
    "dirty": false,
    "args_ok": true,
    "base_ok": true,
    "inputs": "session",
    "sm194_inputs": "create",
    "master_sha256_ok": true,
    "reviews": 222527100,
    "users": 5500,
    "master_sha256": "5659e9b9b522045857f8b797681cb2bb12a5cf98bf83e878a01bffb7d9d2b0cb"
   },
   "b-sib": {
    "status": "complete",
    "commit": "1ad7cd22bb4185650845429888673bf7c436f9ad",
    "dirty": false,
    "args_ok": true,
    "base_ok": true,
    "inputs": "session",
    "sm194_inputs": "sib",
    "master_sha256_ok": true,
    "reviews": 222527100,
    "users": 5500,
    "master_sha256": "6c16ec5b44702229f1ef6cf4a7992d56d6c8e511f7477cbd835d6cf8e960a3ad"
   }
  },
  "rows_732_b-ctl/w8+s8hx8": 723,
  "rows_732_b-ctl/w8+lr2.16.4q8x8": 723,
  "rows_732_b-create/w8+s8hx8": 723,
  "rows_732_b-create/w8+lr2.16.4q8x8": 723,
  "rows_732_b-sib/w8+s8hx8": 723,
  "rows_732_b-sib/w8+lr2.16.4q8x8": 723,
  "rows_732_b-ctl-ids64/w8+s8hx8": 723,
  "rows_732_b-ctl-notes64/w8+s8hx8": 723,
  "rows_decisive_b-ctl/w8+s8hx8": 761,
  "rows_decisive_b-create/w8+s8hx8": 762,
  "rows_decisive_b-sib/w8+s8hx8": 762
 }
}
```
