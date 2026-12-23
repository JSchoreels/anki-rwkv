# Keep some grade weight in Tiny's last pass (SM233-EXTRA)

Written 2026-12-23 before any score of this model. Question: does keeping 20% grade weight in the extra pass, instead
of 0%, give back grade quality without losing recall?

- **Arm:** SM233-EXTRA (K = 0.2 in the extra pass). **Control:** the saved SM226 extra pass (tag mixx, K = 0). Both
  start from the same weights (8aa70295...) with the same seed, code, 5,500 visits, 2,750 updates, 222,996,818 reviews
  and 186,745,172 labels. The only setting that differs is K, so the hold of D-1217-10 is lifted (as in D-1222-15).
- **Scoring:** 732 set (723 users) at question time, at the reference state and at Tiny's own format (T24), same
  scorer as run_read.py. About 25 GPU minutes, cap 45. The control's saved rows are reused.
- **Pass (as registered by the packet):** grade loss given a pass at least 0.05% lower and Instant LogLoss no higher
  than the control, at both formats. The 95% interval of the grade gain must exclude 0.
- **If it passes:** it becomes the recipe for Tiny's extra pass at the next Tiny training. One seed on reused users, a
  grade gain rather than a recall gain, so no stopping-rule credit, export or release. If it fails: close it.
