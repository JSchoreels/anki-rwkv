# Small without session inputs, 20% grade weight (SM242)

Written 2026-12-23 before training. Jonathan set session inputs aside (D-1223-07), so this tests the confirmed grade
weight on a Small that could replace the one in the app without moving due counts through session timing.

- **Arm (SM242-MIX):** SM238-NONE with grade weight K = 0.2 instead of 1.0. Nothing else changes: all six session
  inputs and the preset input stay masked, same start, 8,000 users, order, seed 2026, schedule, trainer (5bacb654) and
  filtered inputs. Two passes, about 685 GPU minutes, cap 840.
- **Control:** SM238-NONE, already trained and scored. **Reference:** prior Small Instant (SM113), in the app today.
- **Known before training**, 723 reused users, six-bit state: SM238-NONE against SM113 is -0.0459% [-0.0578, -0.0347]
  at question time and -0.0057% [-0.0141, +0.0024] at the previous answer.

**Scoring:** the 723 users of the SM238 screen at the six-bit state, question time and previous answer, about 100 GPU
minutes, cap 150.

**First-seed pass, all of these (pooled LogLoss, 95% paired user bootstrap):**
1. question time at least 0.05% lower than SM113 and than SM238-NONE, upper limits below 0;
2. previous answer no higher than SM113, upper limit at most +0.02%;
3. four-grade loss below +0.5% and grade given pass below +1.0% against SM238-NONE;
4. bias and calibration error at most 0.0005 above SM238-NONE at both times;
5. idle pools whose due count changes at 82%: at most 10% more than SM238-NONE.

Calibration and idle changes against SM113 are reported too. SM238-NONE already has more bias than SM113 at the
previous answer (0.0022 against 0.0010), so any export needs that reviewed first.

**Next if it passes:** decisive set (761 users), then a second seed. No export, activation or release without Jonathan.
If it fails, close it. The users are reused for model selection, so this is a screen.
