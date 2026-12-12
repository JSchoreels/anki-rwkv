# Recall-weighted loss on both Tiny instant models (SM217): result

Read out Sat 2026-12-12 after `SM217 DONE` at 03:53 (642 GPU minutes of the 720 cap). Every number below was read from
`gpu/sm217-rows-732.jsonl`, `gpu/sm217-rows-decisive.jsonl`, the committed rows of the shipped models (origin/sm204,
origin/sm209) and of SM216's controls (origin/sm216), the per-review dumps in `work/sm217-dump/e732` and SM214's
shipped-model dumps, and `gpu/train-sm217-*-result.json`. The members' instant and curve changes, both grade guards
and the ensemble changes (both seeds, the mean of the two seeds, four further pairs) were recomputed independently of
`sm217_report.py` (own code, 2,000 bootstrap draws, numpy `default_rng(0)`); every point estimate and every CI matched
`sm217-result.json` to four decimals. The Small arm was not recomputed independently: its numbers are the report's
(same code path as the verified Tiny arms). "%" always means the change of LogLoss.

## Verdict

**GO (seed-checked), a candidate only, and it does not count for the stopping rule D-1207-01.** The Tiny instant
ensemble of the Tiny Instant-Only with the binary recall loss (SM217 arm tk0) and the Tiny two-head with the
recall-weighted instant term, K 0.2 (SM217 arm thk2), lowers the instant LogLoss of the shipped Tiny instant ensemble
(the Tiny Instant-Only SM204 sm204tio plus the Tiny two-head SM209 sm209tth, weight 0.66, T24, 732 set) by 0.0339%
[-0.0402, -0.0279] with seed 2025, and the same recipe with seed 2026 (arms tk0b and thk2b) by 0.0356% [-0.0424, -0.0290].
The mean of the two seeds is -0.0348%, which does not reach -0.05%, so it is a free-bar go (at least 0.02%) and not
"a go of at least 0.05%". Export is a separate step for the main session.

## Checks

- The line `report exit 0 (0 decided, 2 pending)` in the launcher log is a fixed legend written by
  `launch-sm217-gpu.sh` (line 227, same as SM216's): only the `exit 0` is real. `gpu/report.out` says verdict GO
  (seed-checked), pick tk0 + thk2, counts False, and `sm217-result.json` has no pending item. All 723 / 761 rule users
  are present in every comparison, no non-finite row.
- Decisive set: 761 of 765 users scored for every model (the same four long users run out of GPU memory for every
  model, also in SM216; minimum 743). 723 of 723 on the 732 set. The ensemble uses 723 users.
- tk2's T24 rescoring reproduces SM216's committed row: max abs 0.0. All dumps equal their rows (max abs 5e-7, limit
  2e-6).
- **The Windows Update reboot (Fri 12-11 03:29) and the resume (Sat 12-12 00:08).** At the reboot, seed-a (tk0, thc,
  thk2, thk0, with all three scorings each), the pick, the training of seed b of the Instant-Only (tk0b, finished 03:02)
  and its two first scorings were finished; the T24 scoring with dump of tk0b was in progress. The resume (same
  command) printed "already complete" for tk0, thc, thk2, thk0 and tk0b, re-ran only the unfinished decisive-set
  retry passes (0.5 to 0.7 minutes each, nothing missing, nothing added), redid the pick (identical to the first
  pick) and finished tk0b's T24 scoring (722 users, then 723 on the retry). No training was cut in the middle: every
  `train-sm217-*-result.json` says `complete` with 5,500 users and 2,750 steps, and the master files date from before
  the reboot (tk0b 03:02) or after the resume (thk2b 01:18, sk0 03:05); no pass was split or repeated. Nothing is
  double-counted: the rows files hold exactly one scored row per model, set and user (723 users per label on the 732
  set); the only repeated keys are 3 (732) and 29 (decisive) users whose first line is a CUDA out-of-memory error row
  without a benchmark, followed by a retry that succeeded (or, for the four long users, never did); the report reads
  only rows with a benchmark, the last row winning. GPU minutes: 422 before the reboot, 219 after, 642 in total.
  `gpu/train-sm217-thk0b.out` (212 bytes, a DRYRUN line from the launch-time dry run) is not a training run: seed b of
  thk0 was never needed.
- Matched controls: tc is SM216's (same tree, wrapper, command, base and seed), thc is retrained here; the two-head
  wrapper at K 1 equals SM209's bit for bit (CPU proof P1a). Seed b = same recipe, seed 2026.

## Members (change of LogLoss vs the shipped model [95% CI], 732 at REF / 732 at T24 / decisive at REF)

The Tiny Instant-Only (SM204, sm204tio) and the Tiny two-head (SM209, sm209tth) are the shipped models.

**Instant-Only arms (instant head), vs the Tiny Instant-Only (SM204, sm204tio):**

| arm | 732 REF | 732 T24 | decisive REF | vs its control tc (SM216 Tiny Instant-Only with the stock loss) 732 REF / T24 / decisive | 4-class CE (limit +0.5%) | grade given pass (limit +1.0%) | verdict |
|---|---|---|---|---|---|---|---|
| Tiny Instant-Only with the recall-weighted extra pass, K 0.2 (SM216, tk2) | -0.0355% [-0.0431, -0.0281] | -0.0350% [-0.0427, -0.0276] | -0.0257% [-0.0329, -0.0199] | -0.0379% / -0.0370% / -0.0337% | +0.0084% | +0.0610% | VALID |
| Tiny Instant-Only with the binary recall loss, K 0 (SM217, tk0) | -0.0432% [-0.0517, -0.0351] | -0.0450% [-0.0539, -0.0366] | -0.0328% [-0.0415, -0.0251] | -0.0456% [-0.0515, -0.0398] / -0.0470% [-0.0530, -0.0411] / -0.0408% [-0.0473, -0.0347] | +0.1906% [+0.1758, +0.2060] | +0.4482% [+0.4158, +0.4839] | VALID |
| seed 2026 of tk0 (SM217, tk0b) | -0.0453% [-0.0538, -0.0366] | -0.0480% [-0.0570, -0.0392] | -0.0341% [-0.0424, -0.0267] | not compared | +0.1737% | +0.4155% | VALID |

K 0 gains more than K 0.2 as SM216's line suggested (-0.043% to -0.045% against -0.035%), but the grade-given-pass
part pays for it: +0.45% (limit +1.0%). Users better / worse for tk0 (732 REF): 545 / 178.

**Two-head arms (instant head and curve head), vs the Tiny two-head (SM209, sm209tth):**

| arm | head | 732 REF | 732 T24 | decisive REF | vs thc (retrained control, K 1) 732 REF / T24 / decisive |
|---|---|---|---|---|---|
| Tiny two-head with the recall-weighted extra pass, K 0.2 (SM217, thk2) | instant | -0.0082% [-0.0119, -0.0046] | -0.0071% [-0.0109, -0.0033] | -0.0046% [-0.0082, -0.0010] | -0.0105% [-0.0127, -0.0083] / -0.0109% / -0.0078% |
| same | curve | -0.0272% [-0.0444, -0.0138] | -0.0268% [-0.0441, -0.0130] | -0.0074% [-0.0125, -0.0025] | -0.0118% / -0.0115% / -0.0086% |
| Tiny two-head with the recall-weighted extra pass, K 0 (SM217, thk0) | instant | -0.0057% [-0.0099, -0.0019] | -0.0043% [-0.0084, -0.0005] | -0.0011% [-0.0047, +0.0024] | -0.0081% [-0.0122, -0.0043] / -0.0082% / -0.0043% |
| same | curve | -0.0287% [-0.0466, -0.0146] | -0.0274% [-0.0458, -0.0133] | -0.0080% [-0.0133, -0.0030] | -0.0133% / -0.0121% / -0.0091% |
| seed 2026 of thk2 (SM217, thk2b) | instant | -0.0091% [-0.0143, -0.0039] | -0.0077% [-0.0129, -0.0026] | -0.0052% [-0.0091, -0.0014] | not compared |
| same | curve | -0.0226% [-0.0413, -0.0056] | -0.0239% [-0.0430, -0.0065] | +0.0014% [-0.0097, +0.0125] | not compared |

Guards (732 REF, vs the Tiny two-head sm209tth): thk2 4-class CE +0.0234%, grade given pass +0.0588%; thk0 +0.1014% /
+0.2184%; thk2b +0.0209% / +0.0550%. All far inside +0.5% / +1.0%. The curve rule (point at most +0.02%, CI upper at
most +0.05% on all three sets) holds for every two-head arm, both seeds; the curve even improves slightly (about
-0.027% on the 732 set). Both two-head arms are VALID. The two-head instant gain
alone is tiny (-0.005% to -0.009%); thk0 is zero on the decisive set (CI crosses 0). The control thc itself moves
slightly vs sm209tth, so the K effect is the gap to thc (-0.0105% for thk2).

## Pairs: ensemble (weight 0.66, T24, 732 set, 723 users) vs the shipped ensemble (sm204tio + sm209tth)

| pair (Instant-Only + two-head) | vs shipped ensemble [95% CI] | vs its Instant-Only alone | oracle weight | verdict |
|---|---|---|---|---|
| shipped Tiny Instant-Only (SM204, sm204tio) + new two-head thk2 | -0.0039% [-0.0053, -0.0026] | -0.0948% | 0.65 | NO GO |
| sm204tio + new two-head thk0 | -0.0062% [-0.0076, -0.0049] | -0.0971% | 0.65 | NO GO |
| tk2 + shipped Tiny two-head (SM209, sm209tth) | -0.0237% [-0.0288, -0.0188] | -0.0796% | 0.70 | GO |
| tk2 + thk2 | -0.0256% [-0.0312, -0.0202] | -0.0815% | 0.70 | GO |
| tk2 + thk0 | -0.0273% [-0.0328, -0.0219] | -0.0833% | 0.65 | GO |
| tk0 + sm209tth | -0.0299% [-0.0357, -0.0242] | -0.0758% | 0.70 | GO |
| **tk0 + thk2 (the pick, seed 2025)** | **-0.0339% [-0.0402, -0.0279]** | -0.0798% [-0.0885, -0.0712] | 0.70 | **GO** |
| tk0 + thk0 | -0.0312% [-0.0377, -0.0251] | -0.0771% | 0.70 | GO |
| **tk0b + thk2b (seed 2026)** | **-0.0356% [-0.0424, -0.0290]** | -0.0785% [-0.0872, -0.0702] | 0.70 | **GO** |

The shipped ensemble itself is -0.0909% [-0.1004, -0.0813] vs its Instant-Only alone. Ensemble gain of the pick: seed
2025 -0.0339%, seed 2026 -0.0356%, mean **-0.0348%** (stopping rule needs -0.05%: not reached, "counts False"). Where the
gain comes from: most of it is the Instant-Only (tk0 with the shipped two-head already gives -0.0299%); the new two-head
adds about 0.004%. The ensemble keeps about 75% of tk0's single-model gain (-0.045%), a bit more than SM217's pre-check
(65% for K 0.2). The best weight on the 732 set moves from 0.65 to 0.70 (step 0.05); it is refit at export in any case.

## Small (optional arm ran: GPU minutes were 531 after the Tiny part, the cap allowed it)

The Small Instant-Only with the binary recall loss, K 0 (SM217, sk0, base sm205sio, one seed 2025), vs the next-family
Small Instant-Only (SM205, sm205sio) and vs SM216's Small control sc:

| vs | 732 REF | 732 F6 | decisive REF | 4-class CE (732 REF) | grade given pass (732 REF) |
|---|---|---|---|---|---|
| sm205sio | -0.0264% [-0.0330, -0.0204] | -0.0248% [-0.0317, -0.0184] | -0.0204% [-0.0263, -0.0147] | +0.0666% | +0.1732% |
| sc (stock loss) | -0.0310% [-0.0357, -0.0267] | -0.0306% [-0.0357, -0.0259] | -0.0289% [-0.0334, -0.0246] | | |

Verdict: **GO (one seed)**, a free-bar candidate that needs a second seed before any export (SM216's K 0.2 Small was
-0.018%, below the bar; K 0 clears it, narrowly on the decisive set at -0.0204%). Small has no ensemble.

## Training (extra pass, 5,500 users, 2,750 steps)

| run | seed | K | reviews/s | speed vs matched control (budget 0.8x) | minutes | peak MiB |
|---|---|---|---|---|---|---|
| tk0 | 2025 | 0 | 81,415 | 0.987x of tc (82,507) | 45.6 | 7,718 |
| tk0b | 2026 | 0 | 81,972 | 0.994x of tc | 45.3 | 7,755 |
| thc (control) | 2025 | 1 | 80,791 | 1.000x | 45.9 | 8,066 |
| thk2 | 2025 | 0.2 | 81,673 | 1.011x of thc | 45.4 | 8,071 |
| thk0 | 2025 | 0 | 80,915 | 1.002x of thc | 45.8 | 8,071 |
| thk2b | 2026 | 0.2 | 78,937 | 0.977x of thc | 47.1 | 8,103 |
| sk0 | 2025 | 0 | 38,550 | 0.996x of sc (38,707) | 65.1 | 7,942 |

Every arm is far above the 0.8x budget. Replay and the app: unchanged (same models, state and runtime), 1.0x; the
8k 10-epoch ETA is unchanged (the epoch trainer is not touched). GPU minutes: 642 of the 720 cap (422 before the
reboot, 219 after; smoke 1.1; per-model cost about 45 minutes of training plus about 40 to 55 minutes of scoring).

## Master checkpoints (sha256 of `master.pth`, not committed)

| model | path under `C:/Users/jonat/workspace/wt/sm217/work/sm217-train/` | sha256 |
|---|---|---|
| tk0 (seed 2025) | `sm217-tk0/master.pth` | `72a7230d222b61023946e63b5595bc8d6a8bad8c554d6b22fc75d2f060d4ee49` |
| thk2 (seed 2025) | `sm217-thk2/master.pth` | `2a364605f821aab90abae7ba13546e08ddcc6321ac316752acab22a4848d0628` |
| tk0b (seed 2026) | `sm217-tk0b/master.pth` | `fb453127053689ce4dce00df5c7fcb1ab14ea84f2848b1746377eebe8e2d8beb` |
| thk2b (seed 2026) | `sm217-thk2b/master.pth` | `33f946e2c2b4982826d941223ca5706f7577de57f5550e8b11ffff780343c4d6` |
| thc (control) | `sm217-thc/master.pth` | `2198cca808ba2463816e4b78b884d49951602f4771f58edd05edae679b05765e` |
| thk0 | `sm217-thk0/master.pth` | `c5e9681176e9e622a0d105a9ab3d709dc9d210772174abf2b95ace5e75ee9c2f` |
| sk0 (Small) | `sm217-sk0/master.pth` | `bc71ba0158a25a125917a25a14fd30b6c2934467c682964ea75f3495f4a7a705` |

**Which seed to export.** Seed 2026 (tk0b + thk2b): its pair gain is a little larger (-0.0356% against -0.0339%), it was
not selected out of nine pairs (seed 2025's pick carries a small winner's-curse bias), and its Instant-Only drifts
less in the grade split (grade given pass +0.4155% against +0.4482%). Its weak point is the two-head curve on the
decisive set (+0.0014% [-0.0097, +0.0125], inside the rule; seed 2025 is -0.0074%). The two seeds differ by 0.002%,
which is training noise, so either is defensible; the export step refits the answer-time head of the new two-head and
the ensemble weight (SM160's 100 training users, as in D-1208-02 / D-1210-03) and should check the curve again there.

## What this means

The recall-weighted loss on both Tiny members gives a reproducible but small ensemble gain of about 0.035%: above the
free bar (0.02%), below the stopping rule's 0.05%. The extra pass on the two-head is nearly worthless by itself; the
whole story is the Instant-Only at K 0, which trades +0.45% in the grade-given-pass part (shown as button
probabilities and used for expected answer time in the fork) for -0.045% in the instant LogLoss. The main session
decides whether that trade is worth shipping, and whether the Small K 0 arm (one seed) gets a second seed.
