# SM201 read-out (sm201_report.py)

**six-layer Tiny two-head with session inputs + one extra pass (SM183, SM197), arm g1 (hinge weight 0.3, no margin): NO GO (cost)**

| set / format | rule users | instant change | curve change | pooling changes a button: arm / reference | display order broken: arm / reference | Good changed: arm / reference |
|---|---|---|---|---|---|---|
| 732 REF | 723 | +0.012% [+0.008, +0.017] | +0.366% [+0.306, +0.436] | 0.400% / 18.051% | 0.400% / 18.051% | 0.182% / 10.714% |
| 732 T24 | 723 | +0.012% [+0.007, +0.016] | +0.366% [+0.307, +0.435] | 0.385% / 17.846% | 0.385% / 17.846% | 0.178% / 10.609% |
| decisive REF | 761 | +0.011% [+0.007, +0.016] | +0.372% [+0.302, +0.461] | 0.541% / 18.656% | 0.541% / 18.656% | 0.260% / 10.391% |

**six-layer Tiny two-head with session inputs + one extra pass (SM183, SM197), arm g2 (hinge weight 1.0, logit margin 0.02): TUNING ARM (732 REF only)**

| set / format | rule users | instant change | curve change | pooling changes a button: arm / reference | display order broken: arm / reference | Good changed: arm / reference |
|---|---|---|---|---|---|---|
| 732 REF | 723 | +0.032% [+0.026, +0.038] | +0.607% [+0.515, +0.713] | 0.058% / 18.051% | 0.058% / 18.051% | 0.027% / 10.714% |

**Small two-head with session inputs + one extra pass (SM185, SM195), arm g1 (hinge weight 0.3, no margin): NO GO (cost)**

| set / format | rule users | instant change | curve change | pooling changes a button: arm / reference | display order broken: arm / reference | Good changed: arm / reference |
|---|---|---|---|---|---|---|
| 732 REF | 723 | +0.025% [+0.020, +0.030] | +0.446% [+0.361, +0.545] | 0.327% / 19.485% | 0.327% / 19.485% | 0.156% / 12.166% |
| 732 F6 | 723 | +0.029% [+0.024, +0.033] | +0.443% [+0.358, +0.542] | 0.314% / 19.356% | 0.314% / 19.356% | 0.150% / 12.045% |
| decisive REF | 761 | +0.021% [+0.018, +0.025] | +0.401% [+0.325, +0.493] | 0.442% / 20.183% | 0.442% / 20.183% | 0.199% / 12.148% |

Selected arm for Small: g1

Training: {"sm201-small-g1": {"status": "complete", "reviews": 150546886, "training_seconds": 4592.7, "reviews_per_second": 32780, "peak_allocated_mib": 9447, "grade_order": {"weight": 0.3, "density": 0.08, "horizons_days": [0.00347222, 0.00694444, 0.04166667, 0.16666667, 0.5, 1.0, 2.0, 4.0, 7.0, 15.0, 30.0, 60.0, 120.0, 240.0, 480.0, 960.0, 1920.0, 3650.0, 7300.0, 36500.0], "margin": 0.0, "seed": 201}}, "sm201-tiny-g1": {"status": "complete", "reviews": 222527100, "training_seconds": 3190.7, "reviews_per_second": 69743, "peak_allocated_mib": 9460, "grade_order": {"weight": 0.3, "density": 0.08, "horizons_days": [0.00347222, 0.00694444, 0.04166667, 0.16666667, 0.5, 1.0, 2.0, 4.0, 7.0, 15.0, 30.0, 60.0, 120.0, 240.0, 480.0, 960.0, 1920.0, 3650.0, 7300.0, 36500.0], "margin": 0.0, "seed": 201}}, "sm201-tiny-g2": {"status": "complete", "reviews": 222527100, "training_seconds": 3181.7, "reviews_per_second": 69941, "peak_allocated_mib": 9460, "grade_order": {"weight": 1.0, "density": 0.08, "horizons_days": [0.00347222, 0.00694444, 0.04166667, 0.16666667, 0.5, 1.0, 2.0, 4.0, 7.0, 15.0, 30.0, 60.0, 120.0, 240.0, 480.0, 960.0, 1920.0, 3650.0, 7300.0, 36500.0], "margin": 0.02, "seed": 201}}}

GPU minutes: 450.0
