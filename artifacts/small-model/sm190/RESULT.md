# Five-layer Tiny with write-back (SM190): result

Run Tue 2026-12-01 23:38 to Wed 2026-12-02 08:07 (509 GPU minutes). Branch `sm190`, run tree `sm190-run` = `9ed021a8`. The write-back idea was suggested by Logic (Anki RWKV Discord), who also suggested dropping the last layer step once the writers are in; the writer code is SM189's port of their code. Design and pre-registered rule: `design.md`. Tables: `sm190-result.md`, `sm190-result.json`.

## Verdict: NO GO

The five-layer Tiny Instant-Only with session inputs and write-back (SM190) is clearly worse than today's six-layer Tiny Instant-Only with session inputs (SM183) on all three primary read-outs, so the write-back cannot ship on a five-layer model under the pre-registered rule (the CI upper bound had to be at most +0.05% on all three). The five-layer model without writers is not enough either, and the release-base arm is worse as well.

## Question

With the write-back writers in, can the six-layer Tiny drop its last layer step (deck:1) and still be at least as accurate as today's six-layer Tiny? The five-layer Tiny is `w64-c1-d1p1u1`; it is the trained six-layer checkpoint with the 30 tensors of deck:1 (19,725 values) left out, and the same continued-training recipe as SM189 (5,000 gate users, 81,920 reviews per user, seed 2025, recipe hash `7d4de840d380ce7e`, same as SM189's four trainings). The six-layer models are SM189's, reused read-only after the reuse check passed.

## Cost (what the cut saves)

| model | trunk parameters | writer parameters | total | multiply-adds per query + update pair (about) |
|---|---|---|---|---|
| six-layer Tiny Instant-Only with session inputs (SM183), no writers | 185,825 | 0 | 185,825 | 355,100 |
| six-layer Tiny with session inputs and write-back (SM189) | 185,825 | 85,136 | 270,961 | 439,100 |
| five-layer Tiny with session inputs and write-back (SM190) | 166,100 | 85,136 | 251,236 | 401,700 |
| five-layer Tiny with session inputs, no writers (SM190) | 166,100 | 0 | 166,100 | 317,700 |

The cut saves 19,725 parameters (10.7% of the trunk) and about 10.5% of the trunk compute. The five-layer package with writers would have been 7.3% smaller and about 8.5% cheaper per review than SM189's six-layer package with writers, but still 35% larger than today's six-layer Tiny.

## The rule, in plain sentences

The change is the instant-head LogLoss, summed over users weighted by reviews, as a percentage against the comparison model, with a paired user bootstrap (2,000 draws) for the 95% CI. The primary comparison is the five-layer model with writers against the six-layer control without writers (today's Tiny). GO needed the CI upper bound at most +0.05% on all three read-outs (732 set REF, decisive users REF, 732 set T24). The rule is much stricter than the user's Tiny budgets (Tiny up to +1% vs Small, 11-18; total at most +1% vs Big at int8, 11-23): a NO GO here does not mean the five-layer model is outside those budgets, it means the cut costs more than the 0.05% allowed relative to today's Tiny.

## Primary read-outs: five-layer Tiny with write-back (SM190) vs six-layer Tiny control (SM183 recipe, SM189 control)

| read-out | users | control LogLoss | five-layer + writers LogLoss | instant change | 95% CI | 128+ answers (report only) |
|---|---|---|---|---|---|---|
| 732 set, REF | 720 | 0.275332 | 0.276001 | +0.243% | [+0.215, +0.274] | +0.548% |
| decisive users, REF | 757 | 0.277413 | 0.278084 | +0.242% | [+0.210, +0.276] | +0.081% |
| 732 set, T24 | 720 | 0.275564 | 0.276385 | +0.298% | [+0.268, +0.330] | +0.539% |

All three CI lower bounds are above +0.2%, so the five-layer model with writers is worse than today's six-layer Tiny by about 0.24% to 0.30%, well outside the +0.05% bound.

## Price of the cut when the writers are in (five-layer + writers vs six-layer + writers (SM189))

| read-out | users | six-layer + writers LogLoss | five-layer + writers LogLoss | change | 95% CI |
|---|---|---|---|---|---|
| 732 set, REF | 720 | 0.275083 | 0.276001 | +0.334% | [+0.304, +0.366] |
| decisive users, REF | 757 | 0.277195 | 0.278084 | +0.321% | [+0.288, +0.354] |
| 732 set, T24 | 720 | 0.275404 | 0.276385 | +0.356% | [+0.326, +0.389] |

So dropping deck:1 costs about +0.32% to +0.36% when the writers are in, against a saving of 7.3% of parameters and about 8.5% of compute per review. The cost is similar across gap bins (+0.23% to +0.54% from short to very long gaps; the largest for gaps of 4096+ answers) and the within-user AUC falls from 0.84875 to 0.8474.

## Five-layer without writers vs the six-layer control ("five-layer without writers enough" flag: False)

| read-out | users | control LogLoss | five-layer, no writers LogLoss | change | 95% CI |
|---|---|---|---|---|---|
| 732 set, REF | 723 | 0.277447 | 0.278414 | +0.348% | [+0.317, +0.384] |
| decisive users, REF | 761 | 0.278604 | 0.27957 | +0.347% | [+0.311, +0.387] |
| 732 set, T24 | 723 | 0.277687 | 0.278677 | +0.356% | [+0.324, +0.392] |

The cut alone costs +0.35% without writers, so the cheapest Tiny (five layers, no writers, 10.7% fewer parameters) is not free either.

## Writers' gain on five layers (five-layer + writers vs five-layer without writers), next to SM189's -0.090% on six layers

| read-out | users | change | 95% CI | SM189 on six layers |
|---|---|---|---|---|
| 732 set, REF | 720 | -0.105% | [-0.121, -0.093] | -0.090% |
| decisive users, REF | 757 | -0.096% | [-0.108, -0.085] | -0.079% |
| 732 set, T24 | 720 | -0.059% | [-0.068, -0.050] | -0.058% |

The writers help the five-layer model as much as (slightly more than) the six-layer model, so the write-back gain is unchanged, but it is too small to pay for the +0.35% of the cut.

## Arm A (release base, six-layer Tiny Instant-Only (SM130) cut to five layers, 732 set): worse

| comparison | read-out | change | 95% CI |
|---|---|---|---|
| five-layer + writers vs six-layer control | REF | +0.213% | [+0.185, +0.245] |
| five-layer + writers vs six-layer control | T24 | +0.268% | [+0.238, +0.301] |
| five-layer + writers vs six-layer + writers | REF | +0.313% | [+0.284, +0.346] |
| five-layer + writers vs six-layer + writers | T24 | +0.335% | [+0.303, +0.370] |
| five-layer, no writers vs six-layer control | REF | +0.327% | [+0.297, +0.359] |
| five-layer, no writers vs six-layer control | T24 | +0.332% | [+0.301, +0.367] |

Arm A tells the same story as arm B.

## Training (all complete, 5,500 users, 2,750 steps, 222,527,100 reviews each)

| model | reviews/s | training minutes | peak GPU memory (MiB) |
|---|---|---|---|
| five-layer with session inputs and write-back (SM190) | 41,042 | 90.4 | 8,803 |
| five-layer with session inputs, no writers (SM190) | 88,399 | 42.0 | 6,535 |
| five-layer release base with write-back (SM190, arm A) | 42,057 | 88.2 | 8,799 |
| five-layer release base, no writers (SM190, arm A) | 93,747 | 39.6 | 6,527 |
| six-layer with session inputs and write-back (SM189, reference) | 40,697 | 91.1 | 9,977 |
| six-layer with session inputs, no writers (SM189, reference) | 83,407 | 44.5 | 7,715 |

Dropping deck:1 makes training about 6% faster without writers and about 1% faster with writers, and saves about 1.2 GB of peak memory. GPU minutes used by SM190: 509.

## Report only

Within-user AUC: five-layer + writers 0.8474 vs six-layer control 0.84831 (-0.0996%) on the 732 set; 0.84787 vs 0.84881 (-0.113%) on the decisive users. Gap bins, per set, are in `sm190-result.md` (all positive, +0.19% to +0.38%, largest for 4096+).

## Doubts and next step

Only phase B (5,000 users) could adapt the trunk to the missing deck:1; a longer or warmer trunk schedule, or folding the cut into a from-scratch cool-down, is the one follow-up that could change this, but this screen gives no reason to expect the 0.24% gap to close for free.
