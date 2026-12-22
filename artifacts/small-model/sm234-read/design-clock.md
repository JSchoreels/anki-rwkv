# Small at 20% grade weight (SM234-MIX) at the previous answer

Written 2026-12-23 after the question-time result, before any previous-answer score. Scoring only, reused 723 users.
Scorer: SM231's score.py with only the checkpoint, paths and parity checks changed. Each user must reproduce SM231's
saved review keys, labels, card pool and overlap flags exactly, and this model's own question-time LogLoss within 2e-6.
References are SM231's saved predictions: session-input Small (SM205) and prior Small (SM113), F6 state for all.

Questions, equal weight per review, 10,000 paired user draws, 95% intervals:
1. Previous answer, mix vs SM205: no worse (point <= 0) means the grade-weight gain does not cost scheduling accuracy.
2. Previous answer, mix vs SM113: above 0 means the older Small must still set the queue (DUE-STABLE, D-1217-12).
3. Due count at 82% over idle offsets 0-120 s in the fixed pools: reported next to SM205's, no gate.
Bias and ten-bin calibration error at each clock are reported; an increase above 0.001 vs SM205 blocks a GO.

SM205 stands in for the matched 100% control (SM234-STOCK): the two differ by +0.002% [-0.004, +0.008] at question
time on the same users and format. Cost: about 90 GPU minutes, cap 150.
