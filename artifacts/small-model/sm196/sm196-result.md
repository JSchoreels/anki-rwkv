**SM196 overall: donations train as well**
**732_ref: donations train as well**
**decisive_ref: donations train as well**
**732_t24: donations train as well**

| comparison | users | control LogLoss | arm LogLoss | instant difference | 95% CI | 128+ answers |
|---|---|---|---|---|---|---|
| D vs A 732_ref | 723 | 0.27749 | 0.277567 | +0.0279% | [+0.0182, +0.0385] | +0.054% |
| D vs A decisive_ref | 761 | 0.278632 | 0.278705 | +0.0263% | [+0.0182, +0.0358] | +0.058% |
| D vs A 732_t24 | 723 | 0.277725 | 0.27781 | +0.0304% | [+0.0206, +0.0414] | +0.051% |
| D vs A 732 REF benchmark_existing (report only) | 708 | 0.271875 | 0.271923 | +0.0178% | [+0.0057, +0.0300] |  |
| D vs A 732 REF benchmark_deleted (report only) | 617 | 0.298673 | 0.29886 | +0.0626% | [+0.0468, +0.0827] |  |
| a-10k vs b-ctl 732 REF (report only) | 723 | 0.277447 | 0.27749 | +0.0153% | [+0.0092, +0.0224] | -0.014% |
| a-10k vs b-ctl decisive REF (report only) | 761 | 0.278604 | 0.278632 | +0.0099% | [+0.0046, +0.0166] | -0.008% |
| d-don vs b-ctl 732 REF (report only) | 723 | 0.277447 | 0.277567 | +0.0432% | [+0.0341, +0.0528] | +0.040% |
| d-don vs b-ctl decisive REF (report only) | 761 | 0.278604 | 0.278705 | +0.0363% | [+0.0279, +0.0460] | +0.049% |
| a-10k T24 vs REF 732 (report only) | 723 | 0.27749 | 0.277725 | +0.0850% | [+0.0773, +0.0934] | +0.054% |
| d-don T24 vs REF 732 (report only) | 723 | 0.277567 | 0.27781 | +0.0875% | [+0.0800, +0.0958] | +0.051% |

Models: a-10k = six-layer Tiny Instant-Only with session inputs (SM183), continued by the write-back screen's control recipe (SM189) on 2,500 users of the 10k dataset (250 in phase A), seed 2025 (SM196 arm A); d-don = the same recipe and steps on donated reviews: each of the 2,500 slots replaced by a size-matched donor with the slot's review count (SM196 arm D); b-ctl = the same recipe on all 5,000 gate users (SM189's control, reference only)

GPU minutes (SM196): 120

```
{
 "all": {
  "slots": 2250,
  "ce_arm_a": 0.53417,
  "ce_arm_d": 0.53627,
  "d_vs_a_pct": 0.395,
  "median_paired_pct": -1.28
 },
 "by_source": {
  "Expertium": {
   "slots": 16,
   "ce_arm_a": 0.5155,
   "ce_arm_d": 0.53002,
   "d_vs_a_pct": 2.816,
   "median_paired_pct": 7.293
  },
  "Fushi": {
   "slots": 27,
   "ce_arm_a": 0.49434,
   "ce_arm_d": 0.56233,
   "d_vs_a_pct": 13.754,
   "median_paired_pct": 18.028
  },
  "LMSherlock": {
   "slots": 44,
   "ce_arm_a": 0.47656,
   "ce_arm_d": 0.48251,
   "d_vs_a_pct": 1.248,
   "median_paired_pct": 11.501
  },
  "campaign": {
   "slots": 2163,
   "ce_arm_a": 0.53571,
   "ce_arm_d": 0.53703,
   "d_vs_a_pct": 0.248,
   "median_paired_pct": -1.722
  }
 },
 "by_donor_size": {
  "10k-50k": {
   "slots": 965,
   "ce_arm_a": 0.55108,
   "ce_arm_d": 0.55593,
   "d_vs_a_pct": 0.88,
   "median_paired_pct": -0.622
  },
  "200k+": {
   "slots": 232,
   "ce_arm_a": 0.54025,
   "ce_arm_d": 0.52627,
   "d_vs_a_pct": -2.587,
   "median_paired_pct": 1.265
  },
  "50k-200k": {
   "slots": 788,
   "ce_arm_a": 0.52376,
   "ce_arm_d": 0.52955,
   "d_vs_a_pct": 1.104,
   "median_paired_pct": -2.364
  },
  "< 10k": {
   "slots": 265,
   "ce_arm_a": 0.56781,
   "ce_arm_d": 0.57259,
   "d_vs_a_pct": 0.842,
   "median_paired_pct": 1.052
  }
 },
 "by_kind": {
  "collections only": {
   "slots": 2087,
   "ce_arm_a": 0.53389,
   "ce_arm_d": 0.53697,
   "d_vs_a_pct": 0.577,
   "median_paired_pct": -0.736
  },
  "has a research export (.revlog)": {
   "slots": 163,
   "ce_arm_a": 0.53784,
   "ce_arm_d": 0.52692,
   "d_vs_a_pct": -2.031,
   "median_paired_pct": -5.368
  }
 },
 "by_slot_reviews": {
  "10k-40k": {
   "slots": 935,
   "ce_arm_a": 0.55672,
   "ce_arm_d": 0.56037,
   "d_vs_a_pct": 0.656,
   "median_paired_pct": -0.478
  },
  "40k-81,919": {
   "slots": 385,
   "ce_arm_a": 0.52684,
   "ce_arm_d": 0.54414,
   "d_vs_a_pct": 3.284,
   "median_paired_pct": -3.163
  },
  "81,920 (cap)": {
   "slots": 542,
   "ce_arm_a": 0.52682,
   "ce_arm_d": 0.52053,
   "d_vs_a_pct": -1.195,
   "median_paired_pct": -1.875
  },
  "< 10k": {
   "slots": 388,
   "ce_arm_a": 0.55842,
   "ce_arm_d": 0.5637,
   "d_vs_a_pct": 0.946,
   "median_paired_pct": 0.889
  }
 }
}
{
 "a-10k": {
  "status": "complete",
  "users": 2750,
  "steps": 1375,
  "reviews": 109511913,
  "training_seconds": 1333.1,
  "reviews_per_second": 82149,
  "peak_allocated_mib": 7585,
  "commit": "59e9cc574be15e320b1e3e1accddabb820a00991"
 },
 "d-don": {
  "status": "complete",
  "users": 2750,
  "steps": 1375,
  "reviews": 109511913,
  "training_seconds": 1291.5,
  "reviews_per_second": 84792,
  "peak_allocated_mib": 7917,
  "commit": "59e9cc574be15e320b1e3e1accddabb820a00991"
 }
}
{
 "ok": true,
 "problems": [],
 "facts": {
  "plan_sha256": "f7e55a0fbc7f37bfb51c926f2db179336a022e769cac7f63a65805ea7cfe74cd",
  "trainer_reviews_expected": 109511913,
  "trainings": {
   "a-10k": {
    "status": "complete",
    "commit": "59e9cc574be15e320b1e3e1accddabb820a00991",
    "dirty": false,
    "args_ok": true,
    "base_ok": true,
    "inputs": "session",
    "plan_ok": true,
    "master_sha256_ok": true,
    "reviews": 109511913,
    "users": 2750,
    "steps": 1375,
    "master_sha256": "69822edcb3c1bcc5473857ae0a1c1914b83e0b875e5a130df400d48aa0e5f593"
   },
   "d-don": {
    "status": "complete",
    "commit": "59e9cc574be15e320b1e3e1accddabb820a00991",
    "dirty": false,
    "args_ok": true,
    "base_ok": true,
    "inputs": "session",
    "plan_ok": true,
    "master_sha256_ok": true,
    "reviews": 109511913,
    "users": 2750,
    "steps": 1375,
    "master_sha256": "19ce432e81c091ca8eb5a254c48087f374d18af8de06b4821d7320d4f7321fee"
   }
  },
  "rows_732_a-10k/w8+s8hx8": 723,
  "rows_732_a-10k/w8+lr2.16.4q8x8": 723,
  "rows_732_d-don/w8+s8hx8": 723,
  "rows_732_d-don/w8+lr2.16.4q8x8": 723,
  "rows_decisive_a-10k/w8+s8hx8": 761,
  "rows_decisive_d-don/w8+s8hx8": 761
 }
}
```
