# The teacher only where it helps (SM204): result

Idea source: 7huig (GitHub issue #2). Background: the labels-only cool-down (SM203) gave instant -0.25% but curve +0.06% / +0.10%. SM204 asks whether the teacher can be removed from the cool-down only where it does not help, instead of everywhere.

## Verdicts

- **Arm I: GO.** The labels-only cool-down of the six-layer Tiny Instant-Only with session inputs (SM204 arm I) beats the six-layer Tiny Instant-Only with session inputs (SM183) by about -0.20% on all three sets.
- **Arm C: NO GO.** The six-layer Tiny two-head with session inputs, with the teacher on the curve head only (SM204 arm C), gains about -0.28% instant, but its curve is about +0.05% worse than the six-layer Tiny two-head with session inputs (SM183), beyond the pre-registered limit.

## The arms

- **Arm I:** the six-layer Tiny Instant-Only with session inputs, cooled down without the teacher (SM204 arm I), against the six-layer Tiny Instant-Only with session inputs (SM183).
- **Arm C:** the six-layer Tiny two-head with session inputs, with the teacher (SM91s2) on the curve head only and the instant head on hard labels (SM204 arm C), against the six-layer Tiny two-head with session inputs (SM183).
- Both arms are matched recipes: the control is the committed SM183 model, not retrained in the same run. The controls were checked as described below.

## The rule (free change, pre-registered)

- The instant change must be at most -0.02%, with the 95% CI upper bound below 0, on the 732 set at REF, the 732 set at T24 and the decisive users at REF.
- Arm C must also keep the curve at most +0.02%, with the 95% CI upper bound at most +0.05%, on the same three.

## Control reproduction

- **G1 passed** (`gpu/check-ctl-io-sm204.json`, 12-05 14:45): the run tree `wt/sm179-run` retrained the SM183 Instant-Only teacher cool-down to its 400-user snapshot bit for bit (1,189 updates, all 210 master and 368 optimizer tensors, per-update log equal).
- **G1c passed** (`gpu/check-ctl-th-sm204.json`, 12-05 20:32): the default path of `wt/sm204-run` (teacher on both heads) reproduced the SM183 two-head pass 1 at its 400-user snapshot bit for bit (1,189 updates, 210 master and 368 optimizer tensors).
- The scorer smoke (`gpu/check-gpu-sm204.json`) reproduced the committed SM183 rows exactly (max difference 0.0), and the CPU proofs P0-P5 were all OK.
- The update stream is the same as SM183's on every update in every pass; only the losses differ.

## Arm I: instant table (1 seed)

| set / format | users | seeds | control LogLoss | arm LogLoss | change | 95% CI | better / worse |
|---|---|---|---|---|---|---|---|
| 732 set, REF | 723 | 1 | 0.277866 | 0.277315 | -0.1985% | [-0.2544, -0.1477] | 479 / 243 |
| 732 set, T24 | 723 | 1 | 0.278108 | 0.277560 | -0.1972% | [-0.2534, -0.1459] | 476 / 247 |
| decisive users, REF | 761 | 1 | 0.278998 | 0.278462 | -0.1922% | [-0.2711, -0.1355] | 490 / 271 |

All three CI upper bounds are below 0 and the change is below -0.02%: GO.

## Arm C: both-heads table (2 seeds)

| set / format | users | seeds | head | control LogLoss | arm LogLoss | change | 95% CI | better / worse |
|---|---|---|---|---|---|---|---|---|
| 732 set, REF | 723 | 2 | instant | 0.278674 | 0.277893 | -0.2804% | [-0.3557, -0.2158] | 545 / 178 |
| 732 set, REF | 723 | 2 | curve | 0.303303 | 0.303460 | +0.0518% | [+0.0271, +0.0821] | 266 / 457 |
| 732 set, T24 | 723 | 2 | instant | 0.278888 | 0.278113 | -0.2779% | [-0.3525, -0.2131] | 540 / 183 |
| 732 set, T24 | 723 | 2 | curve | 0.303426 | 0.303592 | +0.0547% | [+0.0308, +0.0839] | 260 / 463 |
| decisive users, REF | 761 | 2 | instant | 0.279820 | 0.279030 | -0.2826% | [-0.4005, -0.1989] | 580 / 181 |
| decisive users, REF | 761 | 2 | curve | 0.303466 | 0.303640 | +0.0573% | [+0.0419, +0.0758] | 245 / 515 |

The instant head passes on all three. The curve head is worse than the limit on all three (more than +0.02%, and the CI upper bound above +0.05% on the 732 sets and the decisive users): NO GO. The first seed was near the bar, so a second seed (training seed 2026) was run; the table is the combined result of the two seeds. The two seeds alone are not reported separately in `sm204-result.json`.

## Report only

- **Arm I against the next-family Tiny Instant-Only.** The six-layer Tiny Instant-Only with session inputs, labels-only cool-down (SM204 arm I), against the six-layer Tiny Instant-Only with session inputs plus one extra pass (SM183, SM189; `sm189tio`), instant: 732 set at REF -0.0477% [-0.0708, -0.0261]; 732 set at T24 -0.0460% [-0.0688, -0.0246]; decisive users at REF -0.0510% [-0.0885, -0.0234]. Arm I is better by about -0.048% with fewer training passes (two cool-down passes without the extra pass). It would replace `sm189tio` in the next family; the main session decides.
- **Arm C against the labels-only cool-down (SM203).** The six-layer Tiny two-head with session inputs, teacher on the curve head only (SM204 arm C), against the six-layer Tiny two-head with session inputs, labels-only cool-down (SM203):
  - 732 set at REF: instant -0.0304% [-0.0369, -0.0241], curve -0.0070% [-0.0300, +0.0164];
  - 732 set at T24: instant -0.0232% [-0.0299, -0.0170], curve -0.0046% [-0.0275, +0.0179];
  - decisive users at REF: instant -0.0360% [-0.0432, -0.0294], curve -0.0386% [-0.0597, -0.0168].
  On the 732 set the teacher on the curve head recovers almost no curve (-0.007% at REF, the CI crosses 0) while it gains a little instant (-0.03%). On the decisive users the curve gain is -0.039% with a CI below 0, so it is small but not zero there. As an observation, not a proven cause: the curve loss of a labels-only cool-down does not seem to come from removing the teacher on the curve head itself.
- **Arm C against the next-family two-head.** Against the six-layer Tiny two-head with session inputs plus one extra pass (SM183, SM197; `sm197tth`): 732 set at REF instant -0.1456% [-0.1872, -0.1107], curve +0.0619% [+0.0307, +0.1001]; 732 set at T24 instant -0.1455%, curve +0.0613%; decisive users at REF instant -0.1617%, curve +0.0584%.
- **Format cost, T24 against REF (732 set).** Arm I instant +0.0883%; Instant-Only (SM183) +0.0870%; `sm189tio` +0.0865%; arm C instant +0.0793%, curve +0.0436%; two-head (SM183) instant +0.0768%, curve +0.0407%. The cost of the T24 format is the same as for the controls.
- **128+ answers:** the rows do not carry prior buckets, so not available.
- **Teacher entry in the training result:** none for arm I; `heads: curve` (teacher SM91s2, alpha 0.9, decay alpha 0.5, replay) for arm C.

## Costs

- None in the app.
- Training speed against SM183 (reviews/s, ratio): arm I pass 1 65,174 (1.0053), pass 2 65,171 (1.0049); arm C seed 1 pass 1 64,399 (0.9928), pass 2 64,322 (0.9976); arm C seed 2 pass 1 64,468 (0.9939), pass 2 64,460 (0.9997). Each pass took about 149-151 minutes, so there is no training cost.
- Peak allocated memory is about 4,225 MiB for every pass, the same as SM183.
- GPU minutes: 1,036 in total (hard cap 1,620).

## Next step

- Arm I is GO: the next family's Tiny Instant-Only could use the labels-only cool-down (SM204 arm I) in place of `sm189tio`. The main session decides.
- Arm C is NO GO because the curve head failed (about +0.05% worse); the instant head passed. The next family's Tiny two-head should not switch to the teacher on the curve only.
