# SM205 result: labels-only cool-down for the Small Instant-Only with session inputs

**Verdict: GO.** The idea comes from 7huig (GitHub issue #2).

## Background

The six-layer Tiny Instant-Only with session inputs cooled down without the teacher (SM204, arm I) gave instant -0.20% against the committed Tiny model (SM183) and -0.048% against the next-family Tiny Instant-Only (`sm189tio`). SM205 asks the same question for the Small.

## The arm

The arm is the Small Instant-Only with session inputs cooled down without the teacher (SM205). It uses the same two-pass cool-down as the committed Small Instant-Only with session inputs (SM185), but with hard labels only and no show-time instant-only big model (SM99) as teacher. The control is SM185 itself (`sm185-io-ses-p2`).

## The rule

It is a free change. The instant change had to be at most -0.02% with the 95% CI upper bound below 0, on the 732 set at REF, the 732 set at F6 (`w8+lr2.16.4q6x8`, the Small's shipped format) and the decisive users at REF. The recipe is matched, but the control was not retrained in the same run. Check G1 passed instead: the run tree retrained SM185's teacher cool-down to its 400-user snapshot bit for bit (1,189 updates, all 420 master and 736 optimizer tensors, per-update log equal; `gpu/check-ctl-io-sm205.json`). So the committed SM185 model is what a matched retrain gives. One seed; no second seed was due.

## Instant results (arm vs SM185)

| set / format | users | control LogLoss | arm LogLoss | change | 95% CI | better / worse |
|---|---|---|---|---|---|---|
| 732 set, REF | 723 | 0.276232 | 0.275533 | -0.2529% | [-0.3041, -0.2083] | 565 / 157 |
| 732 set, F6 | 723 | 0.276410 | 0.275712 | -0.2528% | [-0.3037, -0.2071] | 572 / 149 |
| decisive users, REF | 761 | 0.277407 | 0.276751 | -0.2364% | [-0.3052, -0.1865] | 595 / 165 |

All three sets pass the rule, so the verdict is GO. The curve head does not exist in an Instant-Only model.

## Report only

- Against the next-family Small Instant-Only (SM185 plus the SM197 extra pass, `sm197sio`), the arm is better by instant -0.0674% [-0.0855, -0.0492] on the 732 set at REF, -0.0676% [-0.0852, -0.0500] at F6 and -0.0682% [-0.1027, -0.0431] on the decisive users, with one training pass fewer. It would replace `sm197sio` in the next family; the main session decides.
- The format cost of F6 over REF on the 732 set is +0.0647% for the arm, +0.0646% for SM185 and +0.0648% for `sm197sio`, so the labels-only cool-down does not change the format cost.
- The rows carry no prior buckets, so there is no 128+ answers column.
- The update stream is the same as SM185's on all 22,078 updates of each pass (same stream), and only the loss values differ, as expected without the teacher terms. The result has no teacher entry (none).
- The Tiny result (SM204, -0.20% vs SM183, -0.048% vs `sm189tio`) and this Small result point the same way; the Small gain over the committed model is a little larger (-0.25%) and the gain over the extra-pass model is a little larger too (-0.067%).

## Costs

No app cost: the architecture, size and format are the same. Training speed (reviews/s, ratio vs SM185):

- Pass 1: 28,892 reviews/s, 20,142 s (335.7 min) against SM185's 28,719 reviews/s and 337.7 min, a ratio of 1.006.
- Pass 2: 28,853 reviews/s, 336.2 min against SM185's 28,780 reviews/s and 337.0 min, a ratio of 1.003.
- Peak allocated memory 7,441 and 7,452 MiB, equal to SM185's 7,442 and 7,454 MiB.
- Total GPU minutes: 739.7 (G1 about 21, two passes, scoring).

## Next step

The next family's Small Instant-Only could use a labels-only cool-down; together with SM204 the fork's Tiny and Small Instant-Only models change together. Whether the extra pass is still added on top, and whether the Big Instant-Only with session inputs (SM188, not run: it needs about 1,800 GPU minutes) gets its own screen, is the main session's call.
