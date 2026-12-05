# Labels-only cool-down (SM203): result

**Credit.** The idea comes from 7huig (GitHub issue #2). Nothing from the issue was run; it was read as data only.

## Question and premise correction

The question was whether removing the teacher (distillation) term from the cool-down helps. The brief's first premise was wrong in one place: the extra pass of six-layer Tiny two-head with session inputs + one extra pass (SM197) already trained with hard labels and no teacher. The teacher exists only in the cool-down of six-layer Tiny two-head with session inputs (SM183), where it mixes the targets 50/50 throughout. So two comparisons were run. Arm A is the labels-only cool-down (SM203) against six-layer Tiny two-head with session inputs (SM183). Arm D is the labels-only cool-down plus one extra pass (SM203) against six-layer Tiny two-head with session inputs + one extra pass (SM183, SM197).

## Rule (pre-registered in design.md)

This is a free change. It needs an instant change of at most -0.02% with the CI upper bound below 0 on the 732-user set at REF, the 732-user set at T24 and the decisive users at REF. The curve head must also change by at most +0.02% with a CI upper bound of at most +0.05% on the same three sets. A labels-only win that costs curve beyond that limit is a NO GO. CIs come from a paired user bootstrap. This is a matched recipe, and the control was not retrained in the same run. The check that the run tree reproduces six-layer Tiny two-head with session inputs (SM183) passed (G1, `gpu/check-ctl-sm203.json`): the retrained teacher cool-down matched SM183's 400-user snapshot bit for bit over 1,189 updates, with all 210 master tensors and 368 optimizer tensors equal. One seed only (2025). The near-bar check returned "second seed not due".

## Verdict

**Arm A: NO GO.** The instant head passes clearly, but the curve head of the labels-only cool-down (SM203) is worse than the limit on all three sets.
**Arm D: NO GO.** Same reason. The teacher stays in the cool-down of six-layer Tiny two-head with session inputs (SM183).

The log line "0 decided, 2 pending" is a hard-coded string. The report exit code is 0, every set has the full user count (723 of 723 on the 732 set, 761 of 765 on the decisive set, the same four users missing for all models), and the list of non-finite users is empty. Both verdicts are decided.

## Full table (change vs control, negative is better; 1 seed)

Arm A: labels-only cool-down (SM203) vs six-layer Tiny two-head with session inputs (SM183).

| set / format | users | head | control LogLoss | arm LogLoss | change | 95% CI | better / worse |
|---|---|---|---|---|---|---|---|
| 732 set, REF | 723 | instant | 0.278674 | 0.277977 | -0.2501% | [-0.3227, -0.1858] | 476 / 246 |
| 732 set, REF | 723 | curve | 0.303303 | 0.303481 | +0.0588% | [+0.0327, +0.0884] | 263 / 460 |
| 732 set, T24 | 723 | instant | 0.278888 | 0.278178 | -0.2548% | [-0.3274, -0.1902] | 490 / 233 |
| 732 set, T24 | 723 | curve | 0.303426 | 0.303606 | +0.0592% | [+0.0334, +0.0870] | 265 / 458 |
| decisive users, REF | 761 | instant | 0.279820 | 0.279130 | -0.2466% | [-0.3625, -0.1638] | 499 / 262 |
| decisive users, REF | 761 | curve | 0.303466 | 0.303758 | +0.0960% | [+0.0749, +0.1169] | 226 / 534 |

Arm D: labels-only cool-down + one extra pass (SM203) vs six-layer Tiny two-head with session inputs + one extra pass (SM183, SM197).

| set / format | users | head | control LogLoss | arm LogLoss | change | 95% CI | better / worse |
|---|---|---|---|---|---|---|---|
| 732 set, REF | 723 | instant | 0.278298 | 0.277988 | -0.1114% | [-0.1533, -0.0755] | 432 / 290 |
| 732 set, REF | 723 | curve | 0.303272 | 0.303467 | +0.0645% | [+0.0382, +0.0926] | 267 / 454 |
| 732 set, T24 | 723 | instant | 0.278519 | 0.278196 | -0.1157% | [-0.1572, -0.0799] | 444 / 277 |
| 732 set, T24 | 723 | curve | 0.303406 | 0.303594 | +0.0621% | [+0.0357, +0.0887] | 270 / 453 |
| decisive users, REF | 761 | instant | 0.279481 | 0.279149 | -0.1188% | [-0.1955, -0.0657] | 456 / 305 |
| decisive users, REF | 761 | curve | 0.303463 | 0.303754 | +0.0961% | [+0.0781, +0.1140] | 223 / 537 |

The instant head passes the bar in both arms. The curve head fails in both arms: the point changes are +0.059% to +0.096%, against a limit of +0.02%, and every CI upper bound (+0.087% to +0.117%) is above the +0.05% limit.

## Report only

- The labels-only cool-down (SM203) vs six-layer Tiny two-head with session inputs + one extra pass (SM183, SM197): 732 set at REF instant -0.1153% [-0.1556, -0.0806], curve +0.0689% [+0.0343, +0.1126]; at T24 instant -0.1224%, curve +0.0658%; decisive users instant -0.1257%, curve +0.0971%.
- The extra pass on top of the labels-only cool-down (SM203) vs the labels-only cool-down alone (SM203): 732 set at REF instant +0.0039% [-0.0018, +0.0096], curve -0.0044% [-0.0333, +0.0218]. The extra pass adds nothing after a labels-only cool-down, while it gave about -0.135% instant after the teacher cool-down (SM197). The labels-only cool-down already takes most of that gain.
- The labels-only cool-down + one extra pass (SM203) vs six-layer Tiny two-head with session inputs (SM183): 732 set at REF instant -0.2462% [-0.3202, -0.1810], curve +0.0544% [+0.0185, +0.0943].
- Format cost (T24 vs REF, instant, 732 set): the labels-only cool-down (SM203) +0.0721%, with the extra pass +0.0749%, SM183 +0.0768%, SM197 +0.0792%. Dropping the teacher does not change the format cost.
- 128+ answers: not available. The scored rows carry no prior-answer buckets, so that column is empty in the report.
- Update-stream check: both labels-only passes use the same update stream as six-layer Tiny two-head with session inputs (SM183) on all 22,078 updates (only the losses differ: mean loss 0.8345 vs 0.8379 in pass 1 and 0.8272 vs 0.8324 in pass 2, as expected without the teacher term). "Teacher in result" is false for both passes.

## Where the curve cost sits

The report has no per-bucket or per-horizon breakdown for the curve head, and no GPU analysis was run to make one. What it does show is that the loss is broad, not a few users. Only 263 of 723 users improve on the 732 set at REF (460 get worse), and only 226 of 761 on the decisive users (534 worse), where the cost is larger (+0.096%). The curve cost is spread across most users and is slightly larger on the decisive set.

## Prior and the issue's numbers

The prior was against this change. Small data scaling (SM176) found that teacher-free training was 0.21% worse on Small, the same direction as the curve cost seen here. Issue #2 reported -0.759% [-0.924, -0.623] instant and -0.007% curve. Our instant gain is smaller (-0.250% in arm A), and our curve head got worse where theirs stayed flat. The start differed: they began from the already cooled-down release model and added two more passes (a second cool-down), while we reran the cool-down itself from the same starting point as six-layer Tiny two-head with session inputs (SM183). Their gain is therefore not explained by dropping the teacher alone.

## Costs

None in the app (same model size and runtime). Training speed: the labels-only cool-down (SM203) ran at 65,443 reviews/s (pass 1) and 65,306 reviews/s (pass 2), against 64,866 and 64,479 reviews/s with the teacher in six-layer Tiny two-head with session inputs (SM183). The ratios are 1.009 and 1.013, so removing the teacher saves only about 1% of time (148.7 and 149.2 minutes against 150 each). The extra pass ran at 81,670 reviews/s against 81,589 for SM197, with peak memory 8,066 MiB in both; the cool-down peak was 4,223 MiB. GPU minutes: 429.4 in total (cool-down passes 148.7 + 149.2, extra pass 45.5, scoring about 75, smokes and control check about 10.5).

## Next step

Both comparisons are NO GO, so the teacher stays in the cool-down. The instant gain is real (-0.25% for the labels-only cool-down (SM203) vs six-layer Tiny two-head with session inputs (SM183)), but it comes with a curve cost beyond the limit. A mixed setting (a smaller teacher weight) would be a new, separate test.
