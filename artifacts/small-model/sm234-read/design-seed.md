# Second seed of Small at 20% grade weight (SM234-MIXB)

Written 2026-12-23, launched only if the first seed (SM234-MIX) also gains at least 0.05% on the decisive set with the
upper limit below 0. One change: training seed 2025 instead of 2026 (random inputs and dropout). Same start, 8,000
users, order, schedule, trainer (5bacb654) and filtered inputs. Two passes, about 11.3 GPU hours, cap 14.

Pass = every one of these, alone, without pooling the seeds:
- question time vs SM234-STOCK and vs session-input Small (SM205): at least 0.05% lower, upper 95% limit below 0, at
  REF and F6 on the 732 set and at REF on the decisive set;
- four-grade loss below +0.5% and grade given pass below +1.0% vs SM234-STOCK;
- previous answer: no worse than SM205, bias and calibration error at most 0.001 above it.
A pass confirms the recipe and counts for the stopping rule. It does not activate anything: the session-input family
stays off in the app until the due queue has its own fix (prior Small SM113 still wins at the previous answer).
