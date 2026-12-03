**SM195 verdict, Small two-head with session inputs (SM185) + write-back: PENDING; curve head: None**
**SM195 verdict, Small Instant-Only with session inputs (SM185) + write-back: not run**

| arm | set / format | users | head | control LogLoss | arm LogLoss | change | 95% CI | 128+ answers |
|---|---|---|---|---|---|---|---|---|
| th | 732_ref | 719 | instant | 0.275375 | 0.275323 | -0.019% | [-0.023, -0.015] | +0.030% |
| th | 732_ref | 719 | curve | 0.300972 | 0.300957 | -0.005% | [-0.017, +0.008] | -0.098% |
| th | decisive_ref | 757 | instant | 0.276672 | 0.276635 | -0.013% | [-0.016, -0.011] | -0.009% |
| th | decisive_ref | 757 | curve | 0.301375 | 0.301356 | -0.006% | [-0.013, +0.003] | -0.010% |
| th | 732_f6 | 720 | instant | 0.274679 | 0.274646 | -0.012% | [-0.015, -0.009] | +0.025% |
| th | 732_f6 | 720 | curve | 0.300019 | 0.300018 | -0.000% | [-0.010, +0.017] | -0.094% |
| th | format_cost_wb | 719 | instant | 0.275323 | 0.2755 | +0.064% | [+0.058, +0.072] | +0.093% |
| th | format_cost_wb | 719 | curve | 0.300957 | 0.301071 | +0.038% | [+0.028, +0.048] | +0.135% |
| th | format_cost_ctl | 723 | instant | 0.276632 | 0.276792 | +0.058% | [+0.052, +0.064] | +0.100% |
| th | format_cost_ctl | 723 | curve | 0.301824 | 0.301926 | +0.034% | [+0.025, +0.041] | +0.104% |

Curve labels (two-head): {"732_ref": "curve not worse", "decisive_ref": "curve not worse", "732_f6": "curve not worse"}

GPU minutes: 412

```
{
 "th_732": {
  "instant": {
   "users": 719,
   "gap": {
    "gap 1-15": {
     "pct": -0.0083,
     "ci": [
      -0.0116,
      -0.0052
     ]
    },
    "gap 16-63": {
     "pct": -0.0103,
     "ci": [
      -0.0137,
      -0.0073
     ]
    },
    "gap 64-511": {
     "pct": -0.0122,
     "ci": [
      -0.0153,
      -0.0092
     ]
    },
    "gap 512-4095": {
     "pct": -0.0181,
     "ci": [
      -0.0219,
      -0.0145
     ]
    },
    "gap 4096+": {
     "pct": -0.042,
     "ci": [
      -0.0575,
      -0.0299
     ]
    }
   },
   "within_user_auc": {
    "arm": 0.84944,
    "control": 0.8494,
    "pct": 0.0055
   }
  },
  "curve": {
   "users": 719,
   "gap": {
    "gap 1-15": {
     "pct": -0.0014,
     "ci": [
      -0.0053,
      0.0019
     ]
    },
    "gap 16-63": {
     "pct": -0.0066,
     "ci": [
      -0.0104,
      -0.0028
     ]
    },
    "gap 64-511": {
     "pct": -0.0052,
     "ci": [
      -0.0119,
      0.005
     ]
    },
    "gap 512-4095": {
     "pct": -0.0082,
     "ci": [
      -0.0144,
      -0.0017
     ]
    },
    "gap 4096+": {
     "pct": 0.0013,
     "ci": [
      -0.0447,
      0.0552
     ]
    }
   },
   "within_user_auc": {
    "arm": 0.80173,
    "control": 0.80172,
    "pct": 0.0009
   }
  }
 },
 "th_decisive": {
  "instant": {
   "users": 757,
   "gap": {
    "gap 1-15": {
     "pct": -0.0079,
     "ci": [
      -0.0105,
      -0.0052
     ]
    },
    "gap 16-63": {
     "pct": -0.0069,
     "ci": [
      -0.01,
      -0.0038
     ]
    },
    "gap 64-511": {
     "pct": -0.01,
     "ci": [
      -0.013,
      -0.0071
     ]
    },
    "gap 512-4095": {
     "pct": -0.0135,
     "ci": [
      -0.0166,
      -0.0108
     ]
    },
    "gap 4096+": {
     "pct": -0.0254,
     "ci": [
      -0.0333,
      -0.0184
     ]
    }
   },
   "within_user_auc": {
    "arm": 0.84988,
    "control": 0.84985,
    "pct": 0.0038
   }
  },
  "curve": {
   "users": 757,
   "gap": {
    "gap 1-15": {
     "pct": -0.0023,
     "ci": [
      -0.0054,
      0.0006
     ]
    },
    "gap 16-63": {
     "pct": -0.0105,
     "ci": [
      -0.0234,
      -0.0029
     ]
    },
    "gap 64-511": {
     "pct": -0.0068,
     "ci": [
      -0.0116,
      -0.0024
     ]
    },
    "gap 512-4095": {
     "pct": -0.0036,
     "ci": [
      -0.0091,
      0.0016
     ]
    },
    "gap 4096+": {
     "pct": -0.0098,
     "ci": [
      -0.0309,
      0.0225
     ]
    }
   },
   "within_user_auc": {
    "arm": 0.80036,
    "control": 0.80034,
    "pct": 0.0028
   }
  }
 }
}
{
 "sm195-th-ctl": {
  "status": "complete",
  "users": 5500,
  "steps": 2750,
  "reviews": 150546886,
  "training_seconds": 4080.5,
  "reviews_per_second": 36894,
  "peak_allocated_mib": 8119,
  "commit": "7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090",
  "loss": "both",
  "source": "user_id:2",
  "writer_parameters": 0,
  "trunk_parameters": 332279
 },
 "sm195-th-wb": {
  "status": "complete",
  "users": 5500,
  "steps": 2750,
  "reviews": 150546886,
  "training_seconds": 9418.4,
  "reviews_per_second": 15984,
  "peak_allocated_mib": 9091,
  "commit": "7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090",
  "loss": "both",
  "source": "user_id:2",
  "writer_parameters": 85136,
  "trunk_parameters": 332279
 }
}
```
