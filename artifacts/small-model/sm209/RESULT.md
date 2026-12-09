# Curve-weighted extra pass on the session-teacher Tiny (SM209): result

Branch `sm209`. Launcher log ends `SM209 DONE` (Wed 12-09 16:04:31, 500.9 GPU minutes of the 720 cap). Numbers come from `sm209-result.json` / `sm209-result.md` (`sm209_report.py`). All changes are in "%" of LogLoss against the rule control, with a 95% paired-user bootstrap interval; negative is better.

## Verdicts

- **Tiny two-head with the session-aware teacher plus the extra pass at curve weight 2 (SM209 arm X2): GO (instant). Counts for the stopping rule D-1207-01: yes** (instant -0.0897% on the 732 set at REF, past the -0.05% bar). It is the candidate for the next family.
- **The same with the extra pass at curve weight 1 (SM209 arm X1): GO (instant). Counts for the stopping rule: yes** (instant -0.0964%).
- **The next-family path with the curve weight 2 extra pass (SM209 arm C2): NO GO.** Instant gets worse by about +0.012% on every set while the curve gains about -0.009% to -0.013%; neither head passes its bar.

## The question

The Tiny two-head cooled down with the session-aware teacher, Big with session inputs (SM187) (SM207 arm T), beat the next-family Tiny two-head (SM197, `sm197tth`) on instant by about 0.08-0.10% but missed the curve limit by a hair (+0.022%). This screen asked: does it pass once it gets the same extra pass (SM209 arm X1)? Does it pass with the curve weighted twice during that pass (SM209 arm X2)? And does the curve weight alone move the next family's own path (SM209 arm C2)?

## The arms

- Tiny two-head with the session-aware teacher plus SM197's extra pass (SM209 arm X1): SM207 arm T, both seeds, plus the extra pass at curve weight 1.
- The same at curve weight 2 (SM209 arm X2).
- Six-layer Tiny two-head with session inputs (SM183) plus the extra pass at curve weight 2 (SM209 arm C2), one seed.

## The control

- **G1 (`gpu/check-ctl-sm209.json`): "near", not bitwise.** The retrained control `c1` (SM183 + SM197's extra pass, seed 2025, same recipe and code commit `7b7a86c7`) is complete (5,500 users, 2,750 steps), has the same structure as SM197's log (55 lines each, 34 identical, phase and learning rates the same), phase-A losses are identical (max deviation 0.0), and its master differs in sha256 (first difference in phase B at 600 users: loss 0.52263 vs 0.52264).
- **The rule used `c1`** (`gpu/control` = `c1`), the matched retrained control, as design.md prescribes for "near". `c1` vs the committed `sm197tth` rows (report only): instant +0.0001% [-0.0005, +0.0006], curve +0.0003% [-0.0005, +0.0012] on the 732 set at REF; decisive instant -0.0002%, curve +0.0002%. So the control is, for practical purposes, the same model as `sm197tth`.

## The rule

An arm is GO if one head gains (change <= -0.02% with the CI upper bound below 0) on all three sets (732 users at REF, 732 users at T24, decisive users at REF) and the other head is no worse on all three (change <= +0.02%, CI upper bound <= +0.05%). A gain that costs the other head beyond its limit is a NO GO. The D-1207-01 flag: a GO counts for the stopping rule if the gaining head changes by -0.05% or more on the 732 set at REF.

## Tables (control: `c1`)

Users: 723 on the 732 sets, 761 on the decisive set (see the section on missing users).

**Tiny two-head with the session-aware teacher plus the extra pass at curve weight 2 (SM209 arm X2, two-seed mean): GO (instant), flag yes**

| set / format | head | control LogLoss | arm LogLoss | change | 95% CI | better / worse |
|---|---|---|---|---|---|---|
| 732 REF | instant | 0.278298 | 0.278049 | -0.0897% | [-0.1222, -0.0620] | 434 / 289 |
| 732 REF | curve | 0.303273 | 0.303264 | -0.0028% | [-0.0221, +0.0148] | 351 / 371 |
| 732 T24 | instant | 0.278519 | 0.278272 | -0.0886% | [-0.1208, -0.0610] | 427 / 296 |
| 732 T24 | curve | 0.303406 | 0.303397 | -0.0030% | [-0.0223, +0.0138] | 350 / 371 |
| decisive REF | instant | 0.279481 | 0.279198 | -0.1014% | [-0.1638, -0.0590] | 472 / 289 |
| decisive REF | curve | 0.303464 | 0.303479 | +0.0052% | [-0.0067, +0.0192] | 358 / 402 |

**Tiny two-head with the session-aware teacher plus the extra pass at curve weight 1 (SM209 arm X1, two-seed mean): GO (instant), flag yes**

| set / format | head | control LogLoss | arm LogLoss | change | 95% CI | better / worse |
|---|---|---|---|---|---|---|
| 732 REF | instant | 0.278298 | 0.278030 | -0.0964% | [-0.1309, -0.0684] | 456 / 267 |
| 732 REF | curve | 0.303273 | 0.303293 | +0.0065% | [-0.0141, +0.0260] | 341 / 380 |
| 732 T24 | instant | 0.278519 | 0.278255 | -0.0948% | [-0.1289, -0.0667] | 448 / 275 |
| 732 T24 | curve | 0.303406 | 0.303426 | +0.0067% | [-0.0141, +0.0254] | 329 / 393 |
| decisive REF | instant | 0.279481 | 0.279179 | -0.1080% | [-0.1707, -0.0648] | 490 / 271 |
| decisive REF | curve | 0.303464 | 0.303507 | +0.0142% | [+0.0020, +0.0283] | 344 / 417 |

X1's decisive curve (+0.0142%, CI upper +0.0283%) is inside the limits (<= +0.02% and <= +0.05%) but is the weakest cell of either X arm; X2 sits at +0.0052%.

**Six-layer Tiny two-head with session inputs (SM183) plus the extra pass at curve weight 2 (SM209 arm C2, one seed): NO GO**

| set / format | head | control LogLoss | arm LogLoss | change | 95% CI | better / worse |
|---|---|---|---|---|---|---|
| 732 REF | instant | 0.278298 | 0.278331 | +0.0117% | [+0.0080, +0.0157] | 213 / 503 |
| 732 REF | curve | 0.303273 | 0.303235 | -0.0123% | [-0.0164, -0.0087] | 437 / 284 |
| 732 T24 | instant | 0.278519 | 0.278549 | +0.0108% | [+0.0073, +0.0149] | 226 / 492 |
| 732 T24 | curve | 0.303406 | 0.303367 | -0.0129% | [-0.0168, -0.0093] | 437 / 281 |
| decisive REF | instant | 0.279481 | 0.279518 | +0.0133% | [+0.0093, +0.0189] | 234 / 521 |
| decisive REF | curve | 0.303464 | 0.303438 | -0.0086% | [-0.0113, -0.0060] | 480 / 280 |

On the next family's own path the curve weight 2 moves the curve by about -0.009% to -0.013% (a real but small shift, CI excludes 0) and costs instant about +0.012%. Neither head reaches the -0.02% gain bar, so there is no GO.

## Each X seed alone (the rule uses the two-seed mean; this checks that neither seed carries it)

Every cell below passes the rule on its own for both X arms and both seeds: the gaining head (instant) is <= -0.02% with CI upper below 0 on all three sets, and the other head (curve) is <= +0.02% with CI upper <= +0.05% on all three sets. So each X2 seed and each X1 seed would be GO (instant) alone.

| arm / seed | instant 732 REF | instant 732 T24 | instant decisive | curve 732 REF | curve 732 T24 | curve decisive (CI) | alone |
|---|---|---|---|---|---|---|---|
| X2 seed a | -0.0937% | -0.0961% | -0.1039% | -0.0083% | -0.0097% | +0.0052% [-0.0057, +0.0144] | pass |
| X2 seed b | -0.0856% | -0.0810% | -0.0989% | +0.0026% | +0.0037% | +0.0052% [-0.0191, +0.0350] | pass |
| X1 seed a | -0.1030% | -0.1043% | -0.1137% | -0.0005% | -0.0011% | +0.0147% [+0.0056, +0.0231] | pass |
| X1 seed b | -0.0899% | -0.0853% | -0.1023% | +0.0134% | +0.0145% | +0.0138% [-0.0104, +0.0428] | pass |

(Closest calls: the curve CI upper bound is +0.0479% for X1 seed b and +0.0350% for X2 seed b on the 732 REF set, both under the +0.05% limit; X1 seed a has the highest curve point change, +0.0147% on the decisive set.)

## Report only

- X1 vs the Tiny two-head with the session-aware teacher (SM207 arm T): instant -0.0141% [-0.0221, -0.0066], curve -0.0157% [-0.0450, +0.0167] (732 REF). X2 vs the same: instant -0.0073% [-0.0140, -0.0010], curve -0.0250% [-0.0533, +0.0050]. The extra pass helps the session-teacher model a little on instant and, with weight 2, a little on the curve.
- X2 vs X1: instant +0.0068% [+0.0048, +0.0089], curve -0.0093% [-0.0135, -0.0054] (732 REF). The curve weight 2 trades about 0.007% of instant for about 0.009% of curve.
- X1 / X2 vs the six-layer Tiny two-head with session inputs (SM183): instant -0.2312% / -0.2244%, curve -0.0033% / -0.0126% (732 REF). C2 vs SM183: instant -0.1232%, curve -0.0221%.
- Versus the committed next-family Tiny two-head (SM197, `sm197tth`): X1 instant -0.0964%, curve +0.0068%; X2 instant -0.0896%, curve -0.0025%; C2 instant +0.0118%, curve -0.0120% (732 REF), essentially identical to the `c1` comparison.
- Format cost T24 vs REF (732 set): X1 instant +0.0810%, curve +0.0441%; X2 +0.0805% / +0.0437%; C2 +0.0785% / +0.0434%; `sm197tth` +0.0792% / +0.0442%. The format cost is the same for every model.
- Cards with 128+ answers: the scorer rows carry no per-card split in this run (the report's column is empty), so this was not measured.

## The four decisive users missing from every row, and "2 pending"

- **What "2 pending" was.** It is not a result. The launcher line is `report exit $? (0 decided, 2 pending): ...` and the text in parentheses is a fixed legend written by the script (`launch-sm209-gpu.sh` line 200), not a count. The number after `report exit` is the exit code of `sm209_report.py`: 0 means no arm is PENDING, 2 would mean at least one is. The exit code was 0, and in `sm209-result.json` every arm's `pending` is false on every set and seed (`rule_users` 723 / 723 / 761, `nonfinite_users` empty). All three arms (X2, X1, C2) are decided.
- **Why the decisive set has 761 of 765 users.** Four users (7562, 7625, 7775, 9526) ran out of GPU memory in the scorer ("CUDA out of memory") on the first pass at cap 0.8 and again on the second pass at cap 0.92, so the launcher logged "no progress in the last pass, 761 users; moving on". They are the longest users (user 7625 alone has 549,123 reviews). The report only keeps users with a finite row on every compared model, and its minimum for the decisive set is 743, so 761 is accepted.
- **Control rows lack the same four.** In `gpu/sm209-rows-decisive.jsonl` all six models (the control `c1`, X1 and X2 with both seeds, C2) hold error rows (OOM, no benchmark) for exactly these four users and finite rows for the other 761. So every comparison above is made on the same 761 users, and the result is not biased by an arm having a different user set. These four are the largest users, so the decisive set slightly under-represents very long collections; They were not retried (no launcher rerun, as instructed).

## Costs

Nothing in the app. Training (extra pass, 5,500 users, 2,750 steps, 222.5M reviews each; SM197 `sm197tth` reference 81,589 reviews/s, 45.5 min, 8,066 MiB):

| run | reviews/s | minutes | peak MiB | speed ratio vs SM197 |
|---|---|---|---|---|
| `c1` (control) | 81,758 | 45.4 | 8,066 | 1.0021 |
| X1 seed a | 81,141 | 45.7 | 8,066 | 0.9945 |
| X1 seed b | 81,513 | 45.5 | 8,066 | 0.9991 |
| X2 seed a | 81,645 | 45.4 | 8,066 | 1.0007 |
| X2 seed b | 82,069 | 45.2 | 8,066 | 1.0059 |
| C2 | 81,604 | 45.4 | 8,066 | 1.0002 |

The curve weight costs no speed or memory (ratios 0.995-1.006, within noise). Total GPU minutes: 500.9 (of the 720 cap).

## Next step

An arm is GO, so the report's candidate for the next family is the Tiny two-head with the session-aware teacher plus the extra pass at curve weight 2 (SM209 arm X2, two seeds). It replaces `sm197tth` as the next family's Tiny two-head. Its export needs an answer-time head refit and a new Tiny instant ensemble weight (as D-1208-02). Small would need the same screen: a Small two-head cool-down with the SM187 teacher first (about 640 GPU minutes). X1 is the alternative if the curve must not move at all in the other direction: it gains slightly more instant (-0.096% vs -0.090%) but its decisive curve is +0.014% (CI above 0), while X2's curve is flat. The pre-registered pick (best instant + curve sum on the 732 set at REF) chose X2.
