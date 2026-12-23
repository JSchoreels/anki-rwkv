# Tiny without session inputs, 20% grade weight (SM243)

Written 2026-12-23 before training. Same question as SM242, for Tiny.

- **Arm (SM243-MIX):** SM239-NONE with grade weight K = 0.2 instead of 1.0. Nothing else changes. Two passes, about 300
  GPU minutes, cap 380. No extra pass.
- **Control:** SM239-NONE, already trained and scored. **Reference:** the Tiny Instant model in the app (SM130io).
- **Scoring:** the 723 users of the SM239 screen at Tiny's eight-bit state, question time and previous answer, about 55 GPU
  minutes, cap 90.

**First-seed pass, all of these (pooled LogLoss, 95% paired user bootstrap):** question time and previous answer both at
least 0.05% lower than SM239-NONE, upper limits below 0; four-grade loss below +0.5% and grade given pass below +1.0%; bias and
calibration error at most 0.0005 above SM239-NONE at both times; idle pools whose due count changes at 82% at most 10% more.
Then question time must also beat SM130io on the same users before any second seed. The app combines two Tiny models, so an
export also needs that pair tested. No export, activation or release without Jonathan. Reused users: a screen.
