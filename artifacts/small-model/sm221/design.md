# Recall-only cool-down for the Tiny Instant-Only (SM221): design

Pre-registered 2026-12-12, before any GPU result. Branch `sm221` (this folder), run tree `sm221-run` (`wt/sm221-run`,
commit 5bacb654 = SM204 arm I's tree cd220759 plus one opt-in switch).

## Question

The recall-weighted instant loss (SM216 / SM217) trains the Instant-Only on the binary recall LogLoss
(K 0: `BCE(recall)` only, instead of the 4-class grade cross-entropy `CE4 = BCE(recall) + 1[pass] x CE(grade | pass)`).
Applied in one short extra pass on top of the Tiny Instant-Only (SM204 arm I, `sm204tio`), it gave -0.045% instant
LogLoss on the 732 set (SM217 tk0b, now the shipped `sm217tio`, fork fa5418b45) and -0.035% for the shipped ensemble.
SM216's control arm showed an extra pass with the old loss gains nothing (+0.002%): the gain comes from the objective,
not from more training. So the open question SM216's design named as the follow-up: **does training the whole
cool-down (both passes, 1.16 billion reviews) with the recall-only loss give more than the short extra pass did?**

## Why this screen (and not the two runners-up)

1. **Chosen: recall-only cool-down for the Tiny Instant-Only (SM221).** It is the one untested step of the only
   objective change that produced a go in the last two weeks, on a model that ships (next-family Tiny). The extra pass
   only saw 81,920 reviews per gate user for a few hundred updates; a full cool-down at K 0 lets every layer adapt to
   the binary target, so a further -0.02 to -0.05% is plausible, while the risk is bounded (the extra pass is re-applied
   on top, so the arm is the shipped recipe with one change). It costs about 8.4 GPU hours, fits the budget, and needs
   no user decision: a go would be a drop-in replacement of `sm217tio` (same architecture, same export path).
2. **Runner-up: 6-bit factors (F6) for the next-family Tiny pair.** Scoring only (about 2 GPU hours) for about 14%
   smaller Tiny card states, but it re-tests SM152's variant that was declined on the long-card CI (cards with 128+
   answers +0.205%, CI upper +1.852%), and whether Tiny moves off T24 is the user's call (D-1124-05). It is cheap to
   run once the user wants to revisit the Tiny state format; it is not an exploration screen with an open LogLoss gain.
3. **Runner-up: recall-only extra pass on the Big Instant-Only (SM188).** The gain shrank with size (Tiny -0.045%,
   Small about -0.02% and gone on the second seed, SM220), Big's extra passes are already converged (SM198 -0.000%),
   and Big passes cost three to four times more GPU time. Expected gain per GPU hour is the lowest of the three.

Also considered and dropped: obezag's reset flag (expected about -0.007%), more donor data for Tiny (flat data scaling,
SM174 / SM196), deck write-back (no go on the speed budget, 12-05), recency weighting F84 (expected neutral), 4-bit shifts (not in
the fork codec), PR #8's contractive penalty (not merged; awaits the user).

Stopping rule D-1207-01: week 49 had gos (SM189 -0.09%, SM204, SM205); week 50 has SM209 (12-09, "the stopping rule
resets"). A new screen is allowed.

## Arms

| arm | what | code | GPU min |
|---|---|---|---|
| G1 `sm221-ctlcheck` | SM204 arm I's pass 1, unchanged options, on wt/sm221-run's default path, to its 400-user snapshot | wt/sm221-run | 15 |
| `rk0` (cool-down) | SM204 arm I's labels-only two-pass cool-down of the Tiny Instant-Only, with `"instant_recall_kappa": 0.0` (pass 1 + pass 2; same rows, seeds, shuffles, learning-rate schedule, start) | wt/sm221-run | 2 x 165 |
| `rk0x` (decision model) | `rk0`'s end + sm217tio's extra pass unchanged (sm216_train.py --kappa 0, SM197's Instant-Only recipe, 5,000 gate users, 81,920 reviews, seed 2026) | wt/sm195-run | 60 |
| reference | `sm217tio` (SM217 tk0b): SM204 arm I's cool-down (stock loss) + the same extra pass, seed 2026 | committed rows / dumps | 0 |

The only difference between `rk0x` and the reference is K in the cool-down (1 vs 0). The switch is the trainer's own
loss variant (`_get_loss_variant`): `p_loss = K x p_loss + (1 - K) x p_binary_loss`, exactly the term SM216's wrapper
patches in for the extra pass (SM216 P2 proved it equals the BCE definition used there). Absent key = stock path.

Scoring (wt/sm195-run's scorer, show-time session inputs, e2s-query, split-existing, neighbour deleted cards): `rk0x`
on the 732 set at REF (w8+s8hx8), the decisive set at REF, the 732 set at T24 (w8+lr2.16.4q8x8, Tiny's shipped
format) with per-review dumps; report only: `rk0` (before the extra pass) on the 732 set at REF.

## Rule (pre-registered; sm221_report.py)

Statistic: % = 100 x (sum over users of LogLoss x reviews of the arm / the same of the reference - 1), instant head,
paired user bootstrap (2,000 draws, numpy default_rng(0), 95% percentile CI). Rule users = the users the reference run
scored: 723 on the 732 set (REF and T24), 761 of the 765 decisive users (4 long users run out of memory on Tiny). The
read-out is PENDING if `rk0x` misses any of them or has a non-finite row.

**GO** (free change: same size, same speed, same export) if all hold:
1. `rk0x` vs `sm217tio`: <= -0.02% with CI upper < 0 on all three sets (732 REF, decisive REF, 732 T24);
2. guards vs `sm204tio` (732 REF, point): 4-class CE <= +0.5% and its grade-given-pass part <= +1.0% (SM217's guards;
   sm217tio itself is at about +0.42 to +0.45% on the grade part);
3. the shipped ensemble: E(rk0x, sm217tth) vs E(sm217tio, sm217tth), w 0.68 (SM219's weight), T24, 732 set, per-review
   dumps: <= -0.02% with CI upper < 0.

It counts for the stopping rule if the ensemble gain is <= -0.05%. Otherwise NO GO with the failing condition named.

Seed noise: SM191 measured Tiny seed-to-seed noise <= 0.0075%; the free bar (0.02%) is above it, but SM220 showed a
single-seed go can vanish. A **go here is single-seed**: a second cool-down seed (training_seed 2026 for the
cool-down, about 6 GPU hours) must confirm it before any export. No second seed is run in this screen.

Report only: speed vs SM204 arm I's passes (training >= 0.8x expected: same model, one extra softmax term), cards
with 128+ answers, the oracle ensemble weight, `rk0` vs `sm204tio` and vs `sm217tio`, `rk0x` vs `rk0` (the extra
pass on top of a recall-only cool-down).

## Proofs

CPU (`sm221_check.py cpu`, `check-cpu-sm221.json`, ALL OK before launch):
- P0 trees at their commits and clean; wt/sm221-run differs from cd220759 in exactly the four switch files; SM204 arm
  I's passes not resumed; prepared folders equal SM204's except the switch (`sm221_prepare.py pair`); sm216_train.py
  byte-identical to SM217's; sm204tio / sm217tio / sm217tth at their recorded sha256.
- P1 default path bit-identical: SM204 arm I's options through the real cool-down trainer path (sm221_updates.py, 6
  updates on 2 users) on cd220759 and on 5bacb654: same batches, losses (float hex), terms and gradient hashes.
- P2 the K 0 arm: trainer loss = K 0 loss bit for bit = instant term alone; at K 0 / 1 / 0.3 the instant term equals
  the independently recomputed BCE / CE4 / mix (relative <= 1e-6); CE4 = BCE on fail rows; same batches as the
  control and, at K 1, the control's first loss bit for bit; K 0 and K 1 differ.
- P3 data separation (8,000 final-tier training users; no overlap with the 732, decisive or sealed users).
- P4 the report reproduces SM217's committed numbers (tk0b vs sm204tio 732 REF -0.0453% [-0.0538, -0.0366]; SM217's
  pair vs the previous shipped pair at w 0.66 -0.0356% [-0.0424, -0.0290]).

GPU (launcher, before training):
- trainer smoke: `sm221_run.py smoke` on a scratch copy of `sm221-rk0-p1`, result.json records kappa 0.0.
- G1: `sm221-ctlcheck` to 400 users equals SM204 arm I's pass-1 snapshot bit for bit (master, optimizer, counters,
  update log); the cool-down is deterministic (SPEED0094).
- GPU smoke (`sm221_gpu_check.py`): the K 0 extra pass on the longest gate user from sm217tio (peak <= 10,400 MiB);
  the scorer + dump reproduce sm217tio / sm217tth T24 rows and SM217's dumps on 3 users.

## Budget

About 505 GPU minutes expected (trainer smoke 8, G1 15, GPU smoke 20, two passes 2 x 165, extra pass 60, scoring
57, report-only 15). Hard cap 570 (BUDGET_TOTAL). Cap 0.8 on every GPU job (scorer retries 0.92 for memory only).
CPU processes stay under 6 GB. quiet.json windows respected (snapshot stop and resume).
