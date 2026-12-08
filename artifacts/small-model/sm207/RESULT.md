# SM207 result: a teacher with session inputs

Read-out of the launcher report at 12-08 10:27:54 (`SM207 DONE`, exit 0, both arms decided). Numbers come from `sm207-result.json` and `sm207-result.md`. Matched recipe; the controls were not retrained in the same run (they reuse the committed rows of SM183, SM203 and SM204, with the G1 / G1c evidence). The launcher's verdicts are reported as they are.

## Verdicts

- **Arm T: NO GO (the instant head passes, the curve head is worse than the limit).**
- **Arm I2: NO GO (the gain is real but far below the 0.05% effect bar).**

## Background and the rule

Removing the session-blind teacher helped the instant head (SM203: -0.25%) but cost the curve head (+0.06% / +0.10%), also with the teacher on the curve head only (SM204 arm C: +0.0518%). The hypothesis was that the teacher's session blindness pulls the student's instant head, so the teachers were rebuilt with session inputs.

The go rule: the 95% CI upper bound is below 0 and the effect is at least 0.05% (costed). For a two-head model the curve head may not get worse than +0.02% (CI upper bound +0.05%).

## The targets

Built with the same tool, users and layout as the old ones, plus session inputs. `gpu/check-targets-*-sm207.json`: all 8,000 users, 0 bad users, same NaN pattern, verify ok. The mean absolute change against the old targets for the Big with session inputs (SM187) is 0.0048 on the curve probability and 0.0083 on the rating probability. Export time: 222.5 min for SM187 (43,624 reviews/s) and 221.4 min for the Big Instant-Only with session inputs (SM188) (43,838 reviews/s), against 213 min at 45,576 reviews/s for the show-time big model (SM91s2).

## The arms

- Arm T (SM207): six-layer Tiny two-head with session inputs, cooled down with the teacher Big with session inputs (SM187), against six-layer Tiny two-head with session inputs (SM183), whose teacher is SM91s2.
- Arm I2 (SM207): six-layer Tiny Instant-Only with session inputs, cooled down with the teacher Big Instant-Only with session inputs (SM188), against the labels-only cool-down (SM204 arm I).
- Both arms were trained twice (training_seed 2025 and 2026, rows reshuffled). The report pools both seeds.

## Arm T (two heads, 2 seeds, change vs SM183)

| set / format | users | control LogLoss | arm LogLoss | head | change | 95% CI | better / worse |
|---|---|---|---|---|---|---|---|
| 732 / REF | 723 | 0.278674 | 0.278069 | instant | -0.2172% | [-0.2783, -0.1637] | 493 / 229 |
| 732 / REF | 723 | 0.303303 | 0.303340 | curve | +0.0124% | [-0.0070, +0.0336] | 306 / 415 |
| 732 / T24 | 723 | 0.278888 | 0.278282 | instant | -0.2175% | [-0.2787, -0.1630] | 486 / 237 |
| 732 / T24 | 723 | 0.303426 | 0.303464 | curve | +0.0125% | [-0.0069, +0.0336] | 320 / 403 |
| decisive / REF | 761 | 0.279820 | 0.279216 | instant | -0.2161% | [-0.3134, -0.1482] | 537 / 224 |
| decisive / REF | 761 | 0.303466 | 0.303530 | curve | +0.0211% | [+0.0086, +0.0350] | 319 / 442 |

The instant head passes on all three sets (about -0.22%, CI upper bound below -0.14%). The curve head fails on the decisive set (+0.0211%, above the +0.02% limit, and the CI lower bound is above 0). Verdict: NO GO (instant passes, curve worse than the limit).

Seeds alone (curve change; instant is -0.215% to -0.223% in every case):

| seed | 732 REF curve | 732 T24 curve | decisive REF curve |
|---|---|---|---|
| 2025 | +0.0054% [-0.0121, +0.0269] | +0.0050% [-0.0120, +0.0254] | +0.0141% [+0.0044, +0.0228] |
| 2026 | +0.0194% [-0.0105, +0.0523] | +0.0199% [-0.0090, +0.0505] | +0.0280% [+0.0037, +0.0576] |

The seeds agree on the instant head (-0.2195% / -0.2149% on 732 REF). On the curve head they differ: seed 2025 alone would have passed (the interim read-out at 12-07 21:30 said GO), seed 2026 is worse, and the pooled result fails on the decisive set.

## Arm I2 (instant only, 2 seeds, change vs SM204 arm I)

| set / format | users | control LogLoss | arm LogLoss | change | 95% CI | better / worse |
|---|---|---|---|---|---|---|
| 732 / REF | 723 | 0.277315 | 0.277285 | -0.0108% | [-0.0193, -0.0024] | 380 / 343 |
| 732 / T24 | 723 | 0.277560 | 0.277516 | -0.0158% | [-0.0249, -0.0068] | 396 / 327 |
| decisive / REF | 761 | 0.278462 | 0.278413 | -0.0177% | [-0.0245, -0.0110] | 434 / 326 |

The CI upper bound is below 0 everywhere, but the effect (0.011% to 0.018%) is under the 0.05% bar on all three sets. Verdict: NO GO. Seeds alone: 732 REF -0.0106% (seed 2025) and -0.0110% (seed 2026); 732 T24 -0.0156% and -0.0160%; decisive REF -0.0209% and -0.0146%. The seeds agree.

## Report only

- Arm T vs the next-family two-head with one extra pass (SM197, sm197tth): 732 REF instant -0.0823% [-0.1114, -0.0570], curve +0.0225% [-0.0033, +0.0531]; decisive REF instant -0.0951%, curve +0.0222% [+0.0024, +0.0462].
- Arm T vs the labels-only cool-down (SM203): 732 REF instant +0.0330% [+0.0199, +0.0474], curve -0.0464% [-0.0717, -0.0245]; decisive REF instant +0.0306%, curve -0.0749%. So the session teacher gives back part of the instant gain and recovers part of the curve loss.
- Arm T vs the teacher on the curve head only (SM204 arm C, two seeds): 732 REF instant +0.0634% [+0.0500, +0.0785], curve -0.0394% [-0.0569, -0.0244].
- Arm I2 vs the committed six-layer Tiny Instant-Only with session inputs (SM183, teacher SM99): 732 REF -0.2093% [-0.2622, -0.1611]; decisive REF -0.2099%.
- Arm I2 vs the next-family Instant-Only with an extra pass (SM189, sm189tio): 732 REF -0.0585% [-0.0798, -0.0390]; decisive REF -0.0687% [-0.1065, -0.0423].
- Format cost T24 vs REF (732 set): arm T instant +0.0765%, curve +0.0408%; arm I2 instant +0.0833%; the same size as the controls (SM183 two-head +0.0768% / +0.0407%, SM183 Instant-Only +0.0870%).
- Update stream (same rows and updates as SM183): identical in all 22,078 updates for the compared passes; the loss differs in every update. The second pass of arm I2 (seed 2025) resumed from a snapshot, so its per-update log was not compared.
- 128+ answers: the report prints no breakdown ("-") for these rows.

## Costs (none in the app)

Training reviews/s per pass (SM183 two-head reference 64,866 / 64,479; Instant-Only 64,833 / 64,853), all 581,942,724 reviews, peak memory about 4,224 to 4,228 MiB (same as SM183):

| pass | minutes | reviews/s | ratio vs SM183 |
|---|---|---|---|
| T seed 2025 pass 1 | 150.4 | 64,475 | 0.994 |
| T seed 2025 pass 2 | 151.1 | 64,182 | 0.995 |
| T seed 2026 pass 1 | 150.4 | 64,498 | 0.994 |
| T seed 2026 pass 2 | 150.6 | 64,422 | 0.999 |
| I2 seed 2025 pass 1 | 150.5 | 64,453 | 0.994 |
| I2 seed 2025 pass 2 | 61.3 + resumed rest (interrupted) | 64,396 on the resumed part | 0.993 |
| I2 seed 2026 pass 1 | 149.8 | 64,758 | 0.999 |
| I2 seed 2026 pass 2 | 150.4 | 64,506 | 0.995 |

GPU minutes in total: 1,713.6 (cap 1,980). Exports 222.5 + 221.4 min; the targets take about 5.8 GB of disk each (git-ignored).

## The reboot interruption

An unclean PC reboot at 12-07 14:22 stopped the launcher during pass 2 of arm I2 (seed 2025), which had started at 12:51. The launcher was relaunched at 21:29 and resumed from the last 400-user snapshot (finished steps and scored users kept). Pass 2 of arm I2 is therefore split across two attempts (61.3 GPU minutes before the stop); its final `training_seconds` and reviews/s above cover the resumed part only for the speed row. The wait for the idle GPU after the resume was also reported again in the log ("gate passed" at 21:29). No result was dropped: all users scored (723 users on 732, 761 of 765 on decisive, same as the controls' scoring pass).

## Next step

Neither arm is a GO, so nothing changes for the next family: the Tiny two-head keeps its current cool-down and the Tiny Instant-Only keeps the labels-only cool-down. Arm T failed on the curve head (instant is clearly better, -0.22%); arm I2 failed on size (a real but tiny -0.01% to -0.02%).
