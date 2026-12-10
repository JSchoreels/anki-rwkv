# Recall-weighted instant loss (SM216): design

Written Thu 2026-12-10 about 10:00, before any GPU ticket and before any score of an arm (only the CPU proofs and the
CPU pre-checks below ran). Branch `sm216` (from `origin/main` `449a123d`), worktree `C:/Users/jonat/workspace/wt/sm216`.
Track: small model.

**No run-tree change.** The extra passes and all scoring run in SM197's run tree `C:/Users/jonat/workspace/wt/sm195-run`
(`7b7a86c7`, clean, unedited). The bases sit in `C:/Users/jonat/workspace/wt/sm179-run` (`cd220759`, clean; nothing
runs there). The one new piece of code is `sm216_train.py` in this branch: it imports the run tree's
`scripts/sm195_train.py` unchanged and replaces, inside that process only, the instant loss it trains on.

## The question

The instant head is a 4-way softmax over the answer buttons (Again, Hard, Good, Easy). It is trained on the 4-class
cross-entropy CE4, but what we score and what the app shows as RWKV-Instant is only the recall part: p = 1 - P(Again),
scored with the binary LogLoss. CE4 splits exactly into two parts (CPU proof K2, identity to 0.0 on every row):

    CE4 = BCE(recall) + 1[pass] * CE(grade | pass)

On the shipped Tiny Instant-Only (SM204 arm I, `sm204tio`), on 85 held-out users of the 732 set, the binary LogLoss is
0.284 and CE4 is 0.553 nats: **about half of the instant training loss (0.269 nats, 49%) is spent on predicting which
of Hard, Good or Easy a passing answer gets**, a task nothing scores. The six-layer Tiny is capacity-limited (it is
0.29% better on instant once it no longer has to learn the curve, SM183; Instant-Only vs two-head), so the trunk's
split between these two tasks may matter in the same way.

**Does an extra pass that gives the grade-given-pass part less weight lower the instant LogLoss of the next-family
Instant-Only models (the models behind RWKV-Instant) by at least 0.02% (free change), ideally 0.05%?**

The trained loss is `K * CE4 + (1 - K) * BCE = BCE + K * CE(grade | pass)`. K = 1 is today's loss. The 4-class
prediction (`p_rating`, part of the package interface) stays trained at weight K, and a guard checks it.

## Why this screen (picked 12-10 under the stopping rule D-1207-01)

Week 50 already has a go (SM209). Ideas checked on the CPU this morning, before this design (scratchpad scripts, not
committed; all on held-out users of the 732 set, sm204tio and the exported Tiny two-head SM209 arm X2):

| idea | CPU pre-check | verdict |
|---|---|---|
| Weight averaging ("soup") of Tiny Instant-Only cool-downs from the same start (sm204tio + SM207 arm I2 two seeds; weights 14-17% apart) | 28 users: soup of 3 +0.015%, soup of 2 +0.012%; the logit ensemble of the same models -0.048% / -0.029% (3x compute) | dropped: averaging loses the ensemble gain |
| The curve head as a third member of the Tiny instant ensemble | 28 users: best curve weight 0 | dropped |
| Learned stacking of the two Tiny instant predictions (scale + bias) | 28 users, 2-fold: -0.010% to +0.017% vs the fixed weight 0.7 | dropped |
| New show-time inputs: duration of the previous / last 10 answers, Hard and Easy share, new-card share, same deck as the previous answer, sibling answered earlier in the session (and Again), deck Again share | residual probe on 85 users, 5 x 2-fold: each -0.011% to -0.013%, the same as a bias term alone (-0.012%); together -0.008% | dropped: no information left in these signals |
| Recall-weighted instant loss (this screen) | half of CE4 is the unscored grade-given-pass part | screened here |

**Why not the obvious alternatives.**
- A second Small seed of SM210: declined (even a pass gains under 0.05%).
- Write-back on the Instant-Only Tiny: +46% Tiny parameters and a card + note writer needs the Rust replay bench first
  (D-1205-01).
- The session-aware teacher on the curve only for the Tiny two-head: arm C of SM204 and arm T of SM207 bracket it at a
  curve cost of about +0.03% to +0.05%: expected NO GO.
- A full cool-down with the new loss (about 300 min per Tiny arm, 680 per Small arm): first see if an extra pass
  moves the instant LogLoss at all.

## Arms (pre-registered)

Every arm is SM197's Instant-Only extra pass: `sm195_train.py --arm ctl --loss instant --source user_id:0 --seed 2025
--workers 6 --memory-fraction 0.8` (5,000 gate users in `random.Random(2025)` order; phase A 500 users with only the
instant head training, phase B 5,000 users; AdamW, 2,750 steps, hard labels, no teacher), with session inputs, through
`sm216_train.py --kappa K`. Only the base and K change.

| arm | base (sha256) | arch, review cap | K | what it answers |
|---|---|---|---|---|
| **tc** (Tiny control) | next-family Tiny Instant-Only `sm204tio` = `sm204-io-lo-p2` (`2e2d8b16...`) | `w64-c1-d2p1u1`, 81,920 | 1 | the extra pass alone on a labels-only Instant-Only (never run) |
| **tk5** | as tc | as tc | 0.5 | grade-given-pass part at half weight |
| **tk2** | as tc | as tc | 0.2 | grade-given-pass part at a fifth |
| **sc** (Small control) | next-family Small Instant-Only `sm205sio` = `sm205-io-lo-p2` (`27311904...`) | `w64`, 40,960 | 1 | as tc, Small |
| **sk5** | as sc | as sc | 0.5 | as tk5, Small |
| **sk2** | as sc | as sc | 0.2 | as tk2, Small |

- **Order:** smoke, G1, tc, tk5, tk2, interim gate, sc, sk5, sk2, read-out.
- **Interim gate (pre-registered, saves about 330 GPU min):** the Small part runs only if one Tiny comparison on the
  732 set at REF reaches -0.01% or better: tc vs `sm204tio`, tk5 vs tc, or tk2 vs tc (`sm216_report.py interim tiny`).
  The capacity argument predicts the largest effect on Tiny; if nothing moves there, Small is not worth its 5.5 hours.
- **Seeds:** one (extra-pass seed 2025). SM191 measured the training-seed noise of this recipe at <= 0.0075%, so the
  0.02% bar applies without a second seed.
- **Folders** (not committed): `C:/Users/jonat/workspace/wt/sm216/work/sm216-train/sm216-{g1,tc,tk5,tk2,sc,sk5,sk2}/`.

## G1: the matched control

The source recipe is SM197's Small Instant-Only extra pass (base SM185 Instant-Only `sm185-io-ses-p2`, `aa6e61ce...`;
log `wt/sm197/artifacts/small-model/sm197/gpu/train-sm197-sio-ctl.out`, 55 lines, equal to origin/sm197's). G1 reruns
it with SM197's command, tree, base and seed, through the wrapper at K = 1 (`--kappa 1 --stop-after-users 1000`): the
first 1,000 users (500 phase A + 500 phase B, about 12 GPU min). `sm216_check.py ctl` compares the 10 logged lines
(users 100 to 1,000) with SM197's -> `gpu/check-ctl-sm216.json`:
- **bitwise:** every logged field (phase, users, steps, ce, learning rates) identical;
- **near:** same phase, users, steps and learning rates on every line, ce within 1e-3. The extra-pass trainer is not
  bit-reproducible on the GPU (SM202, SM209 and SM210 all read "near", first difference at 600-700 users, 1e-5);
  F22 does not apply here (it is an option of the cool-down trainer, not of `sm195_train.py`, whose tree is unchanged
  since SM197);
- **fail:** anything else; the launcher stops (`SM216 STOP`).

Either way the rule compares each arm with its **matched control retrained in this run** (tc, sc: same base, command
and seed, K = 1), and also with the shipped model.

## Proofs (CPU, `sm216_check.py cpu` -> `check-cpu-sm216.json`; ALL OK before launch, 44 s)

- **K0 trees and inputs.** Both run trees at their commits and clean; the sha256 of `sm204tio`, `sm205sio` and the
  G1 base as above; SM197's Small Instant-Only log has 55 lines, equal to origin/sm197's. OK.
- **K1 the wrapper on the real trainer path** (`sm204tio`, `--loss instant`, users 2388 and 4676 x 600 reviews, both
  phases, CPU). OK.
  - (a) `--kappa 1` = the stock `sm195_train.py` bit for bit: every saved tensor and all 4 logged lines equal;
    result.json records K 1.0 and the stock CE4 / BCE means.
  - (b) `--kappa 0.2` runs, every logged loss is finite, the master differs from (a), result.json records 0.2.
  - (c) `--kappa 1 --stop-after-users 3`: 3 logged lines, equal to (a)'s first 3; status `stopped-after-users`; no
    checkpoint written.
- **K2 what K does** (user 2388, 600 reviews, the trainer's own `load_user` and `logits_of`, FP32 master, 318 query
  rows). Per row CE4 - BCE - 1[pass] CE(grade | pass) = 0.0 (max abs); the binary label equals "not Again" on every
  row; the trainer's CE4 0.453723 equals the row mean; its BCE 0.135897 equals the row mean; the grade-given-pass part
  is 70% of CE4 for this user; the trained loss at K = 1 / 0.5 / 0.2 (0.4537 / 0.2948 / 0.1995) is linear in K. OK.
- **K3 report selftest.** From committed rows the report reproduces SM205 (`sm205sio` vs SM185 Instant-Only:
  -0.2529% [-0.3041, -0.2083]) and SM204 arm I (`sm204tio` vs SM183 Instant-Only: -0.1985% [-0.2544, -0.1477]),
  732 set at REF; the 4-class CE comparison works on those rows. OK.
- **K4 data separation.** The 5,000 gate users are final-tier training users and overlap neither the 732 set, nor the
  765 decisive users (sha256 `3edad607...`), nor the 500 sealed final-test users; no proof or smoke user is sealed. OK.

## GPU smoke (`sm216_gpu_check.py` -> `gpu/check-gpu-sm216.json`, one ticket)

- **S1:** the K = 0.2 extra pass on the longest gate user (6810): Tiny from `sm204tio` at 81,920 reviews and Small
  from `sm205sio` at 40,960, cap 0.8. Each must exit 0 with finite losses, a peak of at most 10,400 MiB, and record
  K 0.2.
- **S2:** the scorer reproduces the committed rows of the two shipped models on 3 users of the 732 set (instant head):
  `sm204tio` at REF and T24 (origin/sm204), `sm205sio` at REF and F6 (origin/sm205); within 2e-5 at REF and 2e-4 at
  the shipped formats.

## Evaluation

SM197's scorer and flags, unchanged (`wt/sm195-run/scripts/small_model_heldout.py`, one model per ticket): `--inputs
e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets 0,1,3,5,9,16,32,128,300,1000`;
`SM179_INPUTS=session`, `PYTORCH_JIT=0`; memory cap 0.8, retry passes at 0.92 for memory only.

Sets: the 732 set (723 users) at REF `w8+s8hx8` and at the size's shipped state format (Tiny T24 `w8+lr2.16.4q8x8`,
Small F6 `w8+lr2.16.4q6x8`), and the 765 decisive users at REF. The shipped models' rows are the committed ones
(origin/sm204, origin/sm205, same scorer tree), checked by S2.

## Rule (pre-registered; `sm216_report.py`)

**Statistic** (SM203-SM210's). Instant head: % = 100 x (sum over users of LogLoss x reviews of the model / the same of
the reference - 1), benchmark rows, paired user bootstrap (2,000 draws, numpy `default_rng(0)`), 95% percentile CI,
on the users with a finite row for both models and equal benchmark sizes.

**Bar.** Every arm is a **free** change: the same parameters, state, compute and format in the app; the extra pass
costs the same as SM197's. So the bar is **0.02%** (D-1202-01 / D-1202-07).

- **Gain on a set:** change <= **-0.02%** and CI upper bound < 0.
- **Grade-distribution guard:** the instant head's 4-class cross-entropy (`instant_rating_cross_entropy`, all labelled
  query rows) on the 732 set at REF is no worse than **+0.5%** vs the shipped model (point). The grade-given-pass part
  is reported separately.
- **Arm GO** (tk5, tk2, sk5, sk2): gains on all three sets **vs its matched control** (the loss is what helps) **and
  vs the shipped model** (it beats what ships), and the guard holds. Labels: "NO GO (gain comes from the extra pass,
  not the loss)" if it beats the shipped model but not its control; "NO GO (grade distribution worse than the guard)".
- **Control GO** (tc, sc; "the extra pass alone on a labels-only Instant-Only"): gains on all three sets vs the shipped
  model, and the guard holds.
- **PENDING** (exit 2): fewer than 720 rule users on the 732 set or 743 on the decisive users, a non-finite row, or a
  missing scoring.
- **Stopping rule D-1207-01:** a GO counts as "a go of at least 0.05%" if it changes the instant LogLoss by -0.05% or
  more vs the shipped model on the 732 set at REF. The report writes this flag next to each GO.
- **Which model the next family would take** (per size): among the GOs, the lowest change vs the shipped model on the
  732 set at REF; a tie (same to 0.001%) goes to the larger K (closer to the stock loss). A GO is a candidate only:
  export (answer-time head refit, the Tiny instant ensemble weight, fork) is its own step.

**Report only:** each arm vs its control and vs the shipped model with users better / worse; cards with 128+ earlier
answers; the 4-class CE and the grade-given-pass part for every comparison; the format cost (shipped format vs REF);
the training CE4 and BCE means; training speed.

**Not measured here.** The Tiny instant ensemble (`sm209tth` two-head instant head + Tiny Instant-Only, weight 0.70) is
not rescored; a Tiny GO refits its weight at export, as in D-1208-02. The answer-time heads read the trunk, so they
are refit at export too.

## Costs (always reported)

- **In the app:** none (same model, same state, same compute).
- **Training:** reviews/s, minutes and peak memory of every extra pass against its matched control. The loss change
  is two scalars per user batch; the speed should be identical (speed budget: training >= 0.8x). SM197's Small
  Instant-Only pass ran at 38,846 reviews/s (64.7 min).
- **8k 10-epoch ETA:** unchanged (the epoch trainer and its recipe are not touched).
- **GPU minutes** per ticket.

## Queue, budget, ETA

`launch-sm216-gpu.sh` runs detached (WMI hidden), one queue ticket per step (owner `sm216`, cap 0.8). Before every
ticket it checks the STOP file, the quiet windows (`sm135_block.py`) and the budget: used + expected <=
`BUDGET_TOTAL` = **720 GPU minutes, the hard cap**.

| step | expected GPU minutes |
|---|---|
| GPU smoke (S1 x 2 + S2 x 4) | about 12 (cap 20) |
| G1: first 1,000 users of SM197's Small Instant-Only pass | about 12 (cap 20) |
| Tiny: 3 extra passes + 3 x 3 scorings | 3 x (about 45 + 38) = about 250 |
| Small (only if the interim gate passes): 3 extra passes + 3 x 3 scorings | 3 x (65 + 45) = about 330 |
| **total** | **about 280 (Small skipped) to 610** |

GPU idle since about 09:30 Thu 12-10. Launch about 10:30: `SM216 Tiny scored` about 15:00, `SM216 DONE` about
15:00 (Small skipped) or 20:30-21:30 Thu 12-10.

## Risks

- **A short pass may not move the instant LogLoss.** SM209's curve weight 2 moved its head by about 0.01% in this
  pass. The interim gate stops at Tiny if nothing reaches -0.01%; a NO GO here still tells whether a full cool-down
  with the loss is worth trying (only if the effect is real but small).
- **The 4-class prediction may get worse.** The guard (+0.5% CE4) and the separate grade-given-pass column show it;
  K = 0.5 is the conservative arm.
- **The control may itself gain** (an extra pass on a labels-only Instant-Only was never run; SM203 measured +0.004%
  for the two-head after a labels-only cool-down). Then tc / sc are candidates themselves ("control GO") and the arms
  must beat them to count as a loss effect.
- **The G1 rerun may not reproduce bit for bit** (known for this trainer). Covered by "near" and by the matched
  controls retrained in the run.
