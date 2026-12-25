# Two remaining checks for the new Tiny pair (SM243-GAPS)

Written 2026-12-25 before any of these scores. Scoring only, eight-bit state, about 3 GPU hours, cap 4.

1. **Previous answer, 723 users:** today's pair (SM130io at 0.69 with SM130th) against the new pair (SM243 with SM130th). SM243's scores
   exist. SM130io and SM130th are scored with the same method (sm231 / sm238: neutral metadata, inputs recomputed at the previous
   answer). Pass: new pair no higher than today's, upper 95% limit at most +0.02%.
2. **Larger set, 761 users of the decisive set, question time:** SM243, SM130io and SM130th with per-answer output. Pass: new pair at
   least 0.05% below today's pair, upper limit below 0, and calibration error at most 0.0005 above today's.

The new pair's weight is fixed now at 0.74, the middle of the four cross-fitted choices (0.73 to 0.75), and is not refitted here.
First seed (SM243-MIX) only, as the export candidate. Failing either check stops the Tiny export until reviewed.
