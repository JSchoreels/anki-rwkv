# Session-aware teacher plus curve-weighted extra pass on Small (SM210): result

Branch `sm210`. The launcher log ends `SM210 DONE` (Thu 12-10 05:45:27, 800.2 GPU minutes of the 840 cap). Numbers come from `sm210-result.json` / `sm210-result.md` (`sm210_report.py`). All changes are in "%" of LogLoss against the rule control, with a 95% paired-user bootstrap interval; negative is better.

## Verdict

**Small two-head with the session-aware teacher plus the extra pass at curve weight 2 (SM210 arm X2, one seed): NO GO.** The verdict is decided (`rule.x2.sets.*.pending` is false on all three sets, no non-finite rows; the "(0 decided, 2 pending)" text on the `report exit` line is a fixed legend). Instant gains on all three sets, but the curve head is worse than its limit on both 732-user sets. The stopping rule D-1207-01 flag does not apply (it is only written for a GO). The next family keeps the next-family Small two-head (SM195 th-ctl, SM197's `sth`).

## The question

On Tiny, the session-aware teacher, Big with session inputs (SM187), plus the extra pass at curve weight 2 (SM209 arm X2) beat the next-family Tiny two-head by about 0.09% on instant with the curve unchanged (GO: instant -0.0897%, curve -0.0028% on the 732 set at REF). Does the same recipe beat the next-family Small two-head (SM195 th-ctl, SM197's `sth`)?

## The arm

Small two-head with the session-aware teacher plus the extra pass at curve weight 2 (SM210 arm X2): the Small two-head with session inputs (SM185) cool-down recipe, run with the teacher Big with session inputs (SM187) (SM207 arm T for Small), then the extra pass of SM195 th-ctl with the curve loss weighted twice. One seed only: two seeds did not fit in 14 GPU hours.

## The control

The rule control is SM195 th-ctl's committed rows (`gpu/control` = `sth`). G1 (`gpu/check-ctl-sm210.json`) reran SM195 th-ctl's extra pass on its first 1,000 users and came out "near", not bitwise: all 10 logged lines have the same phase, users, steps and learning rates, 8 of 10 are identical, phase A is identical (deviation 0.0), the first difference is at 700 users (loss 0.49906 vs 0.49907) and the largest deviation is 1e-5. A partial rerun cannot be scored, so the committed rows are the control either way (design.md "G1").

## The rule

An arm is GO if one head gains (change <= -0.02% and CI upper bound below 0) on all three sets (732 users at REF, 732 users at F6, decisive users at REF) and the other head is no worse on all three (change <= +0.02% and CI upper bound <= +0.05%). A gain that costs the other head beyond its limit is a NO GO. The D-1207-01 flag: a GO counts for the stopping rule if the gaining head changes by -0.05% or more on the 732 set at REF. F6 is Small's shipped state format and replaces SM209's T24.

## Table (control: `sth`)

Users: 723 on the 732 sets, 761 on the decisive set.

| set / format | head | control LogLoss | arm LogLoss | change | 95% CI | better / worse |
|---|---|---|---|---|---|---|
| 732 REF | instant | 0.276632 | 0.276528 | -0.0374% | [-0.0550, -0.0212] | 361 / 361 |
| 732 REF | curve | 0.301824 | 0.301895 | +0.0235% | [-0.0062, +0.0646] | 351 / 369 |
| 732 F6 | instant | 0.276792 | 0.276684 | -0.0388% | [-0.0567, -0.0225] | 376 / 346 |
| 732 F6 | curve | 0.301926 | 0.301994 | +0.0224% | [-0.0099, +0.0670] | 357 / 362 |
| decisive REF | instant | 0.277803 | 0.277702 | -0.0366% | [-0.0706, -0.0130] | 376 / 385 |
| decisive REF | curve | 0.302056 | 0.301995 | -0.0200% | [-0.0378, -0.0050] | 364 / 396 |

## Why Small failed where Tiny passed

Instant passes the gain test on all three sets (about -0.037% to -0.039%, every CI upper bound below 0), so the instant head is not the problem. It is a smaller gain than Tiny's about -0.09%, but the bar is only -0.02%. The failure is the curve head on the two 732-user sets: +0.0235% at REF and +0.0224% at F6, both above the +0.02% limit, and their CI upper bounds (+0.0646% and +0.0670%) are above the +0.05% limit. On the decisive set the curve actually gains (-0.0200%, CI [-0.0378, -0.0050]) and passes. On Tiny the curve was flat (-0.0028% on 732 REF, +0.0052% on decisive) and well inside the limits, so Tiny passed. For Small the curve overshoots its limit by only a hair (0.0035% on the point estimate at REF), and the 732-set intervals are wide and straddle 0, so this is a marginal miss rather than a clear harm.

Raw effect of the session-aware teacher on Small (report only, X2 vs SM185 without the extra pass): instant -0.2044% [-0.2596, -0.1563] on 732 REF, curve +0.0053% [-0.0460, +0.0870]. For comparison, the next-family Small two-head (`sth`) vs SM185 is instant -0.1671% [-0.2064, -0.1329], curve -0.0183% [-0.0597, +0.0299]. So the session-aware teacher adds about 0.04% on instant on top of what the extra pass already gave Small, and on curve it gives up the small gain (about 0.02%) that `sth` has, which is exactly the +0.02% gap seen above. Small's own extra pass already captured most of the instant gain that the teacher brings to Tiny.

**One seed only.** The curve miss is +0.0235% against a limit of +0.02%, with a CI that includes 0 and whose upper bound exceeds +0.05%. A second seed could move this either way; Tiny's X2 was a two-seed mean and each seed passed alone. So the NO GO is a weak negative: it says this single run does not pass, not that the recipe is worse than `sth` on curve. The instant gain (CI upper bounds all below 0) is more firmly established, but it is small. Per design.md the verdict stands as recorded.

## Report only

- X2 vs Small two-head with session inputs (SM185): 732 REF instant -0.2044% [-0.2596, -0.1563], curve +0.0053% [-0.0460, +0.0870]; 732 F6 instant -0.2032%, curve +0.0027%; decisive REF instant -0.1921% [-0.2658, -0.1397], curve -0.0275% [-0.0536, -0.0047].
- Format cost F6 vs REF (732 set): X2 instant +0.0565%, curve +0.0327%; `sth` instant +0.0579%, curve +0.0338%; SM185 instant +0.0552%, curve +0.0353%. Same as the control, so the format choice does not change the verdict.
- Cards with 128+ answers: the rows do not carry this field; not reported.
- Versus SM209 arm X2 on Tiny (GO): instant -0.0897% and curve -0.0028% on the 732 set at REF; Small gets instant -0.0374% and curve +0.0235%.

## Missing users

The decisive set has 761 of 765 users: users 7562, 7625, 7775 and 9526 (the 4 longest users, out of memory in every pass, as in SM195 to SM209) have no finite row for X2, and the control rows lack the same 4 users. The 732 sets have 723 users. All are above the minimums (720 and 743).

## Costs

None in the app (same parameters, state and compute). Training:

| step | reviews/s | minutes | peak memory | vs reference |
|---|---|---|---|---|
| cool-down pass 1 | 28,583 | 339.3 | 7,442 MiB | 0.993x of SM185's 28,777 (337 min) |
| cool-down pass 2 | 28,631 | 338.8 | 7,454 MiB | 0.998x of SM185's 28,684 (338 min) |
| extra pass (curve weight 2) | 38,596 | 65.0 (3,900.6 s) | 8,119 MiB | 1.046x of SM195 th-ctl's 36,894 (68.0 min, 8,119 MiB) |

GPU minutes in total: 800.2 (cap 840).

## Next step

NO GO. The next family keeps `sth` for Small; Tiny's SM209 arm X2 can still ship alone. Failing set and head: the curve head on both 732-user sets (REF and F6). If a retry is wanted, a second seed of X2 (about 12 GPU hours for the two cool-downs) is the cheapest way to see whether the curve miss is noise; it would need the main session's decision.
