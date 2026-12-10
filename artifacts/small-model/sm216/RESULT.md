# Recall-weighted instant loss (SM216): result

Read out Thu 2026-12-10 after `SM216 DONE` at 20:03 (596 GPU minutes of the 720 cap). Every number below was read from
`gpu/sm216-rows-732.jsonl`, `gpu/sm216-rows-decisive.jsonl`, the committed rows of the shipped models (origin/sm204,
origin/sm205) and `gpu/train-sm216-*-result.json`, and was recomputed independently of `sm216_report.py` (own
bootstrap code, 2,000 draws, numpy `default_rng(0)`); every point estimate, CI and 4-class cross-entropy figure
matched `sm216-result.json` to four decimals. All results are for the instant head only: the models are Instant-Only
models and have no curve head, so there is no curve result. "%" always means the change of instant LogLoss.

## Question and rule

Does an extra pass (SM197's Instant-Only recipe) whose instant loss gives the grade-given-pass part less weight (K
times the 4-class cross-entropy plus 1 minus K times the binary LogLoss; K 1 is the stock loss, 0.5, 0.2) lower the
instant LogLoss of the two next-family Instant-Only models by at least 0.02% (free change)? An arm is GO only if it gains
(change at most -0.02% and CI upper bound below 0) on all three sets, both against its matched control and against
the shipped model, and the 4-class cross-entropy guard (at most +0.5% vs the shipped model on the 732 set at REF)
holds. The pre-registered rule is in `design.md`.

## Checks

- G1 (the matched-control rerun of SM197's Small Instant-Only pass at K 1 through the wrapper): **bitwise**, 10 of 10
  logged lines identical (`gpu/check-ctl-sm216.json`).
- The smoke ticket reproduced the committed rows of the two shipped models (max abs 0.0).
- Interim gate for the Small part: **run** (the Tiny arms tk5 and tk2 both reached -0.01% vs the Tiny control,
  `gpu/interim-tiny.json`), so the Small part ran in full.
- The line `report exit 0 (0 decided, 2 pending)` in the launcher log is a fixed legend written by
  `launch-sm216-gpu.sh` (line 210: "exit 0 = decided, 2 = pending"); only the `exit 0` is real. `gpu/report.out` has six
  verdict lines and none says pending, all 723 / 761 rule users are present, no non-finite row. So the read-out is decided.

## Tiny: next-family Tiny Instant-Only (SM204 arm I, sm204tio), instant only

Users: 723 on the 732 set (target 723), 761 decisive users (target 765, minimum 743). Shipped format of the Tiny is
T24 (`w8+lr2.16.4q8x8`). Change of instant LogLoss vs the shipped model [95% CI]:

| arm | 732 at REF | 732 at the shipped format (T24) | decisive at REF | users better / worse (732 REF) | verdict |
|---|---|---|---|---|---|
| sm204tio + extra pass, stock loss K 1 (SM216 Tiny control, tc) | +0.0024% [-0.0030, +0.0077] | +0.0020% [-0.0036, +0.0074] | +0.0080% [+0.0037, +0.0117] | 432 / 290 | NO GO (no gain) |
| sm204tio + extra pass, K 0.5 (SM216 arm Tiny k5, tk5) | -0.0203% [-0.0266, -0.0146] | -0.0210% [-0.0273, -0.0152] | -0.0107% [-0.0162, -0.0062] | 522 / 201 | NO GO (decisive set -0.0107% misses 0.02%) |
| sm204tio + extra pass, K 0.2 (SM216 arm Tiny k2, tk2) | **-0.0355% [-0.0431, -0.0281]** | **-0.0350% [-0.0427, -0.0276]** | **-0.0257% [-0.0329, -0.0199]** | 563 / 159 | **GO** |

Change vs the matched control (tc), same three sets:

| arm | 732 at REF | 732 at T24 | decisive at REF | users better / worse (732 REF) |
|---|---|---|---|---|
| tk5 | -0.0228% [-0.0251, -0.0205] | -0.0230% [-0.0253, -0.0206] | -0.0187% [-0.0210, -0.0165] | 574 / 146 |
| tk2 | -0.0379% [-0.0421, -0.0339] | -0.0370% [-0.0411, -0.0330] | -0.0337% [-0.0380, -0.0299] | 593 / 128 |

Note for tk5: against its control it gains on 732 REF and T24 but only -0.0187% on the decisive set (just short of
0.02%), and against the shipped model -0.0107% there, so it is NO GO. The control alone does nothing (it is slightly
worse on the decisive set), so the gain comes from the loss and not from the extra pass.

Grade-distribution guard (4-class cross-entropy, 732 REF, vs the shipped model; limit +0.5%): tc -0.0052%, tk5
-0.0028%, **tk2 +0.0084% [+0.0032, +0.0137]**: the guard holds with a wide margin. The grade-given-pass part alone
gets worse as expected, because it is trained at less weight: tk5 +0.0212% [+0.0147, +0.0273], tk2 +0.0610%
[+0.0525, +0.0690]. This is reported only.

Format cost (T24 vs REF, 732 set): the shipped model +0.0883%, tc +0.0879%, tk5 +0.0876%, tk2 +0.0888%: unchanged by
the loss.

Training (extra pass, 5,500 users, 2,750 steps, 222.5M reviews, seed 2025):

| arm | reviews/s | vs control (budget 0.8x) | minutes |
|---|---|---|---|
| tc | 82,507 | 1.000x | 45.0 |
| tk5 | 80,652 | 0.978x | 46.0 |
| tk2 | 81,032 | 0.982x | 45.8 |

**Verdict Tiny:** the Tiny Instant-Only with the recall-weighted extra pass, K 0.2 (SM216 arm Tiny k2, tk2) is GO
as a free change by the pre-registered rule. K 0.5 (tk5) and the stock-loss control (tc) are NO GO.

## Small: next-family Small Instant-Only (SM205, sm205sio), instant only

Shipped format of the Small is F6 (`w8+lr2.16.4q6x8`).

| arm | 732 at REF | 732 at F6 | decisive at REF | vs its control (732 REF / F6 / decisive) | verdict |
|---|---|---|---|---|---|
| sm205sio + extra pass, K 1 (SM216 Small control, sc) | +0.0046% [-0.0001, +0.0089] | +0.0058% [+0.0009, +0.0104] | +0.0085% [+0.0044, +0.0123] | n/a | NO GO |
| sm205sio + extra pass, K 0.5 (SM216 arm Small k5, sk5) | -0.0080% [-0.0132, -0.0033] | -0.0070% [-0.0121, -0.0021] | -0.0027% [-0.0073, +0.0015] | -0.0127% / -0.0128% / -0.0111% | NO GO |
| sm205sio + extra pass, K 0.2 (SM216 arm Small k2, sk2) | -0.0183% [-0.0242, -0.0127] | -0.0171% [-0.0229, -0.0115] | -0.0125% [-0.0177, -0.0076] | -0.0229% / -0.0229% / -0.0209% | NO GO |

sk2 beats its control (-0.0209% to -0.0229%) but against the shipped model it stays under the 0.02% bar on all three
sets, because the extra pass alone is slightly worse than the shipped model (sc +0.0046%). Same direction as Tiny, but
about half the size, as the capacity argument predicted. Guard (4-class cross-entropy, 732 REF vs shipped): sc
+0.0003%, sk5 +0.0022%, sk2 +0.0079%: holds. Format cost (F6 vs REF): shipped +0.0647%, sc +0.0659%, sk5 +0.0657%,
sk2 +0.0659%. Training: sc 38,707 reviews/s (64.8 min), sk5 38,688 (0.9995x, 64.9 min), sk2 38,649 (0.9985x,
64.9 min), all far above the 0.8x speed budget.

**Verdict Small:** no pick. Nothing is a candidate for the Small Instant-Only.

## Stopping rule D-1207-01 and the free-change bar

- **Stopping rule:** a go counts when it is at least -0.05% vs the shipped model on the 732 set at REF. The Tiny
  Instant-Only K 0.2 (tk2) is -0.0355% [-0.0431, -0.0281], well short of -0.05%. So **the
  GO does not count for the stopping rule** (the report prints "counts for the stopping rule: no").
- **Free-change bar** (0.02%, CI upper bound below 0, after a seed-noise check; D-1202-01 / D-1202-07): tk2 clears the
  size and CI parts on all three sets and against both references (the weakest set is the decisive one, -0.0257%
  [-0.0329, -0.0199], still below the bar at the point estimate).
  The design did **not** include a new seed-noise run. It argued that SM191 measured the training-seed noise of this
  recipe at at most 0.0075%, so the bar applies without a second seed, and every arm used the one seed 2025. The
  effect of tk2 (-0.0355%) is about 4.7 times that noise figure, and the matched control retrained in this run
  (tc) sits at +0.0024%, so the evidence is consistent with a real effect, but the noise figure is from a different
  experiment and not measured on this Tiny model.

## What a Tiny export of tk2 would need

1. A second seed of tk2 (and of tc, if the noise is to be measured on this Tiny model): one extra pass of about 46
   GPU minutes plus the three scorings (732 REF, T24, decisive, about 38 GPU minutes), so about 85 GPU minutes per
   seed and about 170 for tk2 and tc. The second tk2 seed must again be at most -0.02% on 732 REF, T24 and decisive
   with CI upper below 0; the difference between the two tk2 seeds is the seed-noise figure for this model.
2. Because the gain is -0.0355% and not -0.05%, it is a candidate only and does not stop or restart the exploration
   by itself (stopping rule not met).
3. At export, as in D-1208-02: refit the answer-time heads (they read the trunk), refit the weight of the Tiny instant
   ensemble (sm209tth two-head instant head + Tiny Instant-Only, weight 0.70; not rescored here, so the ensemble gain
   is unknown: the ensemble may keep only part of the -0.0355%), re-check the format at T24, then the fork export. Not
   done here.

GPU minutes: 596 in total (smoke 1.6, G1 8.7, Tiny about 270, Small about 316; `gpu/gpu-minutes.jsonl`).
