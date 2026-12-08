# SM200LO result: answer-time heads, recalibration and Tiny ensemble for the labels-only Instant-Only models

Run 12-08 10:29-14:51 (launcher `heads-sm200lo-gpu.sh`, last line `SM200LO DONE`), 198 GPU minutes (budget 360).
Scored on the 732 set (722 users for the heads, 723 for the ensemble), show-time inputs, leak-free.

## Answer-time heads (gate: grade unchanged bitwise + head beats the card's last time and the user median, CI clear of zero)

| key | grade unchanged | time LogLoss head (ablation / card's last / user median) | head vs user median | gate | SM200 head of the replaced key | new vs replaced |
|---|---|---|---|---|---|---|
| `sm204tio` (six-layer Tiny Instant-Only, SM204 arm I) | True (5 users) | 1.9039 (2.0413 / 2.4751 / 2.3849) | -0.4810 [-0.5088, -0.4571] (-20.2%) | pass | `sm189tio` 1.9056 | -0.0017 (-0.09%) |
| `sm205sio` (Small Instant-Only, SM205) | True (5 users) | 1.8739 (2.0420 / 2.4751 / 2.3849) | -0.5111 [-0.5395, -0.4863] (-21.4%) | pass | `sm197sio` 1.8770 | -0.0031 (-0.17%) |

Reliable at every S (raw): no for both (as for every Tiny / Small head of SM200); 8-30 s reliable raw.

## Rolling recalibration (G1-G4)

| key | go | 2-10 s cells reliable raw / recalibrated | Good or Easy within 4 s reliable raw / recalibrated | ECE 4 s raw / recalibrated | replaced key (SM200 recal) |
|---|---|---|---|---|---|
| `sm204tio` | go | 13 / 21 | no / yes | 0.0146 / 0.0016 | `sm189tio`: go, 14 / 21, no / yes, 0.0141 / 0.0021 |
| `sm205sio` | go | 14 / 21 | no / yes | 0.0108 / 0.0011 | `sm197sio`: go, 14 / 21, no / yes, 0.0125 / 0.0013 |

"Good or Easy within 4 s" is reliable only after recalibration, as for the replaced keys.

## Tiny instant ensemble (`sm197tth` + `sm204tio`), SM160 rule

- Weight fit (100 training users, CPU): w_fit 0.70 (probability average 0.70), -0.091% vs the Instant-Only model alone.
- 732 set (723 users, 30,479,310 reviews, coverage OK, dumps vs rows within 5.0e-7, reproduction vs committed rows 0.0):
  w_fit 0.70 (oracle 0.70), instant LogLoss -0.0794% [-0.0890, -0.0693] vs `sm204tio` alone; old weight 0.72: -0.0789%.
- go = True (D <= -0.05% and CI upper < 0), valid = True. The fork gets `NEXT_TINY_LO_INSTANT_ENSEMBLE_WEIGHT = 0.70`.

## Verdict

Both heads pass their gate and are slightly better than the heads they replace; both recalibrations go; the ensemble
weight 0.70 is valid and go. The export continues (HANDOFF steps 2-6).

Files: `sm200lo-result.{md,json}`, `*-gate.json`, `gpu/ens-result.json`, `../sm200lo-recal/sm200lo-recal-result.{md,json}`.
