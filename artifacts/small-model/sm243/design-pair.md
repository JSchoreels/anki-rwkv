# Tiny as the app uses it: SM243 blended with the two-head model (SM243-PAIR)

Written 2026-12-24 after SM243 alone was read out (D-1224-02) and before any blended score.

The app blends two Tiny models for the instant prediction: SM130io at weight 0.69 and the two-head SM130th at 0.31, on the logit.

- **New pair:** SM243 with SM130th. **Reference:** today's pair at 0.69. Question time, eight-bit state (`w8+lr2.16.4q8x8`), 723 users.
- **GPU:** score SM130io and SM130th once with per-answer output, about 26 minutes, cap 45. SM243's output is saved already.
  SM130io must reproduce its saved SM148 LogLoss for every user.
- **Weight:** chosen on one half of the users (0.50 to 1.00, steps of 0.01) and judged on the other half, then swapped. The fixed 0.69 is
  reported too.
- **Pass:** at the cross-fitted weight at least 0.05% lower than today's pair, upper 95% limit below 0, and pooled ten-bin
  calibration error at most 0.0005 above today's pair.
- **If it passes:** a second seed of SM243 is worth its 6 GPU hours, judged as a pair. If it fails: close SM243. The previous answer is
  not measured for the app's models here, so an export also needs that.

**Amended 2026-12-24 17:40, before any blended score was read:** exact per-user agreement of SM130io failed only by rounding between two
scorer versions (647 of 723 users exact, largest difference 3.5e-5, pooled 0.00004%). The check is now a pooled difference below 0.001%.
