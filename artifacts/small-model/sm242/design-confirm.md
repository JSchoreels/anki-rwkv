# Confirming SM242: larger user set, then a second seed

Written 2026-12-24 after the first seed passed (D-1224-01) and before any score below.

1. **Decisive set (761 of 765 users, reference state, question time):** SM242-MIX, its control SM238-NONE and the Small in the
   app (SM113), all scored in this run, about 50 GPU minutes, cap 90. Pass: at least 0.05% lower than both, upper 95% limits below 0;
   four-grade loss below +0.5% and grade given pass below +1.0% against SM238-NONE.
2. **Second seed (SM242-MIXB),** only if 1 passes. One change: training seed 2025 instead of 2026. About 670 GPU minutes, cap 840,
   then the same 723-user scoring. Pass: every rule of design.md again, alone, without pooling the seeds.

A pass on both makes it a confirmed candidate to replace SM113. Export, answer-time head, app checks and release need their own
work and Jonathan's approval.
