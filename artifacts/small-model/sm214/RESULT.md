# SM214 result: Tiny export prep for the SM209 arm X2 Tiny two-head (`sm209tth`)

Run Thu 12-10 06:04-09:24 (launcher `launch-sm214-gpu.sh`, last line `SM214 DONE`), 106 GPU minutes (budget 160, plan
~105). Scored on the 732 set (722 users for the head, 723 for the ensemble), show-time inputs, leak-free. Pre-registered
in `design.md`; verdict `sm214-verdict.{md,json}` (rerun by the read-out on the same files: identical).

**Verdict: READY.** The fork gets `sm209tth` with its answer-time head and the Tiny instant ensemble weight **0.66** for
the pair `sm209tth` + `sm204tio`.

The log line `verdict exit 0 (0 READY, 4 NEAR, 3 NOT READY, 2 inputs missing)` carries a fixed legend of the verdict
script's exit codes (written into the launcher, line 442); the run's exit code is 0 = READY.

## Chosen seed

The six-layer Tiny two-head model with session inputs, session-aware teacher and a curve-weighted extra pass (SM209 arm
X2), seed a (`x2`, base SM207 arm T seed 2025): on the 732 set at REF vs the control `c1`, instant -0.0937% [-0.1259,
-0.0659] and curve -0.0083% [-0.0245, +0.0073], sum -0.1020%; seed b (`x2-s2`) -0.0856% + +0.0026% = -0.0830%. Both
passed the rule alone; seed a is better on both heads (`origin/sm209` `sm209-result.json` `rule.x2.seed_alone`).

## Answer-time head (H1 gate: grade unchanged bitwise + head beats the card's last time and the user median, CI clear of zero)

| key | grade unchanged | time LogLoss head (ablation / card's last / user median) | head vs user median | gate | head it replaces (SM200) | new vs replaced (paired, 722 users) |
|---|---|---|---|---|---|---|
| `sm209tth` (SM209 arm X2) | True (5 users) | 1.9096 (2.0413 / 2.4751 / 2.3849) | -0.4753 [-0.5032, -0.4513] (-19.9%) | pass | `sm197tth` 1.9123 | -0.142% [-0.224, -0.073] (H2 pass), 405 users better |

Mean abs ln error 0.4852 vs 0.4863 for the replaced head (-0.220% [-0.309, -0.133]). Head vs ablation -0.1317
[-0.1403, -0.1225]. Head training: 1,991 users, one skipped (user 474, out of memory; the same user was skipped by the
SM200 head of `sm197tth`). Reliable at every S (raw): no, as for every Tiny / Small head of SM200; 8-30 s reliable raw.

## Rolling recalibration (R1: G1-G4)

| key | go | 2-10 s cells reliable raw / recalibrated | Good or Easy within 4 s reliable raw / recalibrated | ECE 4 s raw / recalibrated | replaced key (SM200 recal) |
|---|---|---|---|---|---|
| `sm209tth` | go | 12 / 21 | no / yes | 0.0158 / 0.0012 | `sm197tth`: go, 12 / 21, no / yes, 0.0156 / 0.0011 |

"Good or Easy within 4 s" is reliable only after recalibration, as for the replaced key. LogLoss 4 s recalibrated vs raw
-0.0045 [-0.0052, -0.0038] (-1.29%); 96.2% of rows recalibrated (722 users).

## Tiny instant ensemble (`sm209tth` + `sm204tio`), SM160 rule (E1 valid, E2 go)

- Weight fit (100 training users, CPU, none in any training tier or the 732 set): w_fit 0.66 (probability average
  0.67), -0.105% vs the Instant-Only model alone on those users.
- 732 set (723 users, 30,479,310 reviews, coverage OK, dumps vs rows within 5.0e-7, reproduction vs committed rows 0.0
  for both models): w_fit 0.66 (oracle 0.66), instant LogLoss **-0.0909% [-0.1004, -0.0813]** vs the six-layer Tiny
  Instant-Only model (SM204 arm I, `sm204tio`) alone; at the current weight 0.70: -0.0895% [-0.0981, -0.0809]; at 0.72:
  -0.0879%. The two-head model alone is +0.249% vs the Instant-Only model alone.
- go = True (D <= -0.05% and CI upper < 0), valid = True. Fork constant for the pair: 0.66.
- Report only: the new ensemble vs the current next-family Tiny ensemble (`sm197tth` + `sm204tio` at 0.70, same
  Instant-Only dumps): **-0.0116% [-0.0156, -0.0078]**; the new two-head vs `sm197tth` on instant alone: -0.0959%
  [-0.1281, -0.0684].

## Gates

| gate | result |
|---|---|
| H1 SM200 gate of the new head | pass |
| H2 head at least as good as `sm197tth`'s | pass (-0.142% [-0.224, -0.073]) |
| R1 recalibration go | go |
| E1 ensemble result valid | True |
| E2 ensemble go (weight shipped) | True, 0.66 |

Files: `sm214-verdict.{md,json}`, `gpu/ens-result.json`, `gpu/*.log`; run tree (`sm214-run`)
`artifacts/small-model/sm214/sm214-result.{md,json}`, `sm209tth-gate.json`, `sm214-recal/sm214-recal-result.{md,json}`.
