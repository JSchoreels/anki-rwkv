# Tiny recall-weighted export prep (SM219): result

**Verdict: READY.** Every pre-registered criterion passes (H1, H2, H3, R1 for both keys; M1, C1, Q1, E1, E2, E3). The fork
ensemble weight for the new pair is **0.68**. The export (a separate agent) can start. GPU minutes used: **217** (cap 380,
plan about 245), all before the 07:57 stop; the resume at 08:01 used no new GPU ticket.

## The pair and why seed 2026

The pair is the one the main session chose on 12-12 from SM217: the Tiny two-head model (SM217, `sm217tth`, seed b of arm
thk2 = the Tiny two-head model of SM209 (`sm209tth`) plus a recall-weighted extra pass at K 0.2 and curve weight 2) replaces
`sm209tth`, and the Tiny Instant-Only model (SM217, `sm217tio`, seed b of arm tk0 = the Tiny Instant-Only model of SM204
(`sm204tio`) plus a binary-recall-loss extra pass at K 0) replaces `sm204tio`. SM217's seed-2026 pair against the shipped
ensemble was -0.0356% [-0.0424, -0.0290] (723 users). Each key got a new answer-time head (SM200 recipe, 1,990 of 1,991
training users; user 474 skipped for GPU memory, as for every earlier head), recalibration, a re-check of the exported
trunks and the ensemble weight fit. Procedure and criteria: `design.md`.

## Gates, from the result files

| gate | what | numbers | result |
|---|---|---|---|
| H1 `sm217tth` | grade unchanged bitwise on 5 users (rows and dumps); head beats card's last time and user median | time LogLoss 1.9094 (ablation 2.0413, card's last 2.4751, user median 2.3849); vs user median -0.4756 [-0.5030, -0.4516] (-19.9%) | pass |
| H1 `sm217tio` | same | time LogLoss 1.9025; vs user median -0.4824 [-0.5102, -0.4585] (-20.2%) | pass |
| H2 `sm217tth` vs `sm209tth` head, true grade given | LogLoss 1.90939 vs 1.90964 | -0.013% [-0.061, +0.040], 722 users; mean abs ln error 0.48532 vs 0.48518 (+0.029%) | pass (needs <= 0) |
| H2 `sm217tio` vs `sm204tio` head | 1.90250 vs 1.90392 | -0.074% [-0.120, -0.029]; mean abs ln error 0.48234 vs 0.48248 (-0.028%) | pass |
| H3 `sm217tth`, grade-weighted (app's button mix) | 1.93264 vs 1.93292 | -0.014% [-0.061, +0.037]; mean abs ln error 0.49755 vs 0.49746 (+0.019%) | pass |
| H3 `sm217tio` | 1.92608 vs 1.92739 | -0.068% [-0.112, -0.022]; mean abs ln error 0.49463 vs 0.49475 (-0.023%) | pass |
| R1 `sm217tth` recalibration | G1-G4 all yes | 2-10 s cells reliable raw / recalibrated 12 / 21 (`sm209tth` 12 / 21) | go |
| R1 `sm217tio` recalibration | G1-G4 all yes | 12 / 21 (`sm204tio` 13 / 21) | go |
| M1 fresh rows equal SM217's committed rows | max abs difference | thk2b 732 REF 723 users 0.0; thk2b 732 T24 723 users 0.0; thk2b decisive REF 761 users 0.0; tk0b 732 T24 723 users 0.0 | pass |
| C1 `sm217tth` curve vs `sm209tth` (point <= +0.02%, CI upper <= +0.05%) | | 732 REF -0.0226% [-0.0413, -0.0056]; 732 T24 -0.0239% [-0.0430, -0.0065]; decisive REF +0.0014% [-0.0097, +0.0125] (761 users) | pass |
| Q1 grade guards (4-class CE <= +0.5%, grade given pass <= +1.0%) | vs the shipped model of the same kind | `sm217tth` +0.0209% / +0.055%; `sm217tio` +0.1737% / +0.4155% | pass |
| E1 ensemble result valid | dumps vs rows, coverage, reproduction | reproduction of SM217's T24 rows 0.0 on 723 users for both trunks; weight-fit data max dump-vs-row 5.0e-7 | True |
| E2 new pair vs `sm217tio` alone (needs <= -0.05%, CI upper < 0) | w_fit 0.68 (oracle 0.68, probability average 0.69) | -0.0790% [-0.0871, -0.0710], 723 users | go |
| E3 new pair at w_fit vs shipped ensemble (`sm204tio` + `sm209tth` at 0.66) (needs <= -0.02%, CI upper < 0) | | -0.0360% [-0.0430, -0.0294] | go |

Also reported: D at 0.66 -0.0785% [-0.0872, -0.0702] and at 0.70 -0.0788% [-0.0864, -0.0712]; the new pair at 0.66 against
the shipped ensemble -0.0356% [-0.0424, -0.0290] (equal to SM217), at 0.70 -0.0358%; the new two-head alone against
`sm209tth` alone on instant -0.0077% [-0.0129, -0.0026]; the shipped ensemble against `sm204tio` alone -0.0909% (equal to SM214). Instant, two-head
vs `sm209tth`: 732 REF -0.0091%, decisive REF -0.0052% [-0.0091, -0.0014]. Instant-Only `sm217tio` vs `sm204tio`: 732 REF
-0.0453% [-0.0538, -0.0366], T24 -0.048%.

## Does the Instant-Only at K 0 still give usable grade probabilities?

Yes, by every measure inside the pre-registered guards. The Hard / Good / Easy split of the Tiny Instant-Only model
(SM217, `sm217tio`) is about 0.4% worse as a LogLoss of the split (grade given pass +0.4155% [+0.3854, +0.4458]; 4-class
cross-entropy +0.1737% [+0.1601, +0.1873]) than the shipped Tiny Instant-Only model (SM204, `sm204tio`), which is inside the
+1.0% / +0.5% guards. The direct app-side measure, H3 (answer time weighted by the model's own button probabilities),
shows no damage: -0.068% [-0.112, -0.022] against the replaced head. The two-head model (SM217, `sm217tth`) keeps its
split almost untouched (+0.0209% / +0.055%).

## Head training and recalibration

Each head: 1,990 of 1,991 training users, grade unchanged bitwise on 5 users, ablation (explicit-only) 2.0413. Later-day subset
(21,585,938 rows): `sm217tth` head 1.8948, `sm217tio` head 1.8884 (card's last 2.4691, user median 2.3652). Reliable at every S
raw: no for both (see next section). Recalibration (722 users, 96.2% of rows recalibrated): both go; Good or Easy within
4 s ECE raw / recalibrated 0.0157 / 0.0011 (`sm217tth`) and 0.0141 / 0.0009 (`sm217tio`); LogLoss 4 s recalibrated vs raw
-1.28% and -1.17%. Replaced keys: `sm209tth` 0.0158 / 0.0012 (SM214), `sm204tio` no / yes as well (SM200LO).

## The reliability flag "reliable raw False, recalibrated True"

The flag asks, for one timed event (here: Good or Easy answered within 4 s), whether the model's probability has ECE below 0.01 and a
LogLoss below both baselines with the 95% CI clear of zero; "raw" is the head's probability as it comes out, "recalibrated" is after the per-user rolling Platt scaling.
It is **not** one of the ten gates (H1, H2, H3, R1, M1, C1, Q1, E1, E2, E3): the gate is R1, which only needs the recalibration to be
better and nowhere worse (G1-G4), and the 4 s cell is just the one reported in the log line. "Raw False, recalibrated True" is the **normal state**: the Tiny
two-head model of SM197 (`sm197tth`), `sm209tth` (SM214 result: "no / yes", ECE 0.0158 -> 0.0012; `sm197tth` 0.0156 -> 0.0011) and the Tiny Instant-Only
model (SM204, `sm204tio`, SM200LO result: "no / yes") all scored the same way, and the raw "reliable at every S" is "no" for every
Tiny and Small head of SM200; they are reliable raw only from 6-8 s on, because the raw head is too confident at 2-5 s, which recalibration fixes.
The new heads match their predecessors (12 cells reliable raw and 21 of 21 recalibrated; `sm204tio` 13 raw).

## Launcher legend and the resume

The "(0 READY, 4 NEAR, 3 NOT READY, 2 inputs missing)" in the verdict line is a fixed legend of exit codes written by the
launcher's `verdict()` (line 492 of `launch-sm219-gpu.sh`: "exit 0 = READY, 4 = NEAR, 3 = NOT READY, 2 = inputs missing"); the
real outcome is the text after it ("READY: near [], fail []") and exit code 0. The same holds for "(0 valid, 3 not valid)" of the ensemble report.

The first launch stopped at 07:57 (`SM219 STOP`) because the decisive member re-check waited for 765 users and scored 761 after
3 passes; the 4 missing users are the 4 SM217 also lacks (GPU out of memory, 12 error rows = 4 users x 3 passes). Deviation
documented in `design.md` (commit b7de3e18): target = every user SM217 scored, 761. Checked here from the files, nothing lost and nothing double-counted:
`gpu-minutes.jsonl` has 21 tickets summing to 217.2 minutes (log: 217), none after 08:01; the rows files hold exactly one ok row per
user and label (732 file: 723 + 723 + 723 ok rows, plus 3 OOM error rows of pass 1 that pass 2 refilled; decisive file: 761 ok rows
+ 12 OOM error rows); the resumed run skipped finished steps (scored users 723 of 723, dumps 723 of 723) and re-ran only the
ensemble report, recalibration report, and verdict; the recalibration finished 07:57 (722 users, 3,487 and 3,521 s) before the stop.

## Notes

Pending for the export (not done here): weights are not MIT (WEIGHTS-NOTICE.md in every package); fork ensemble weight 0.68
for (`sm217tth`, `sm217tio`), keep 0.66 for (`sm209tth`, `sm204tio`). Masters (git-ignored, do not delete `wt/sm217/work/`):
`sm217-thk2b/master.pth` sha256 `33f946e2...c4d6`, `sm217-tk0b/master.pth` sha256 `fb453127...8beb` (full hashes in the export step's check).
Files: `sm219-verdict.{md,json}`, `gpu/ens-result.json`, `gpu/wfit-T24.json`, run tree `artifacts/small-model/sm219/sm219-result.{md,json}`
and `sm219-recal/sm219-recal-result.{md,json}`.
