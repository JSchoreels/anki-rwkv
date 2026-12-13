# Mixed-weight Tiny confirmation (SM223)

Registered 13 December 2026 after the [first seed](https://github.com/JSchoreels/anki-rwkv/blob/2fc1aabe94ce07f9c1e8d86f8daf4327ba0b1d5f/artifacts/small-model/sm222/sm222-result.md) passed every test. This is a separate, bounded repeat of [the original screen](https://github.com/JSchoreels/anki-rwkv/blob/7c8e6d86be875eed45129e77871efbaa640ed9fd/artifacts/small-model/sm222/design.md) under the standing continuation decision (D-1213-01). No wider validation, new cohorts, private profiles, weight search, export, fork change or release. Keep the final test sealed.

## Fixed recipe

Only the two candidate cool-down passes change training seed, from 2025 to 2026. Preserve the starting master, training users, order and second-pass shuffle seed 2. A new per-chunk seed changes random inputs and dropout. This tests seed sensitivity with a fixed starting checkpoint. The frozen comparator and matched control-smoke paths retain the original cool-down seed 2025.

- Tiny Instant-Only, session inputs, BF16 with FP32 master, one 32,768-review chunk, strided carry. Fresh Muon continued through pass 2, one continuous decay. K = 0.2 (20% CE4, 80% recall BCE) for both passes. Curve weight 0. Each pass covers 8,000 users, 581,942,724 presentations, 505,739,554 Instant labels and 22,078 updates.
- The recall-only extra pass keeps seed 2026, 5,500 users, 222,996,818 presentations, 186,745,172 Instant labels and 2,750 updates. Use the same byte-identical wrapper as recall-weighted Tiny (SM217). This extra pass is unchanged across candidates.
- The controls remain next-family Tiny Instant-Only (SM217 tk0b), Tiny two-head (SM217 thk2b) and stock Tiny Instant-Only (SM204 io-lo). Keep the T24 logit mixture fixed at 0.68 Instant-Only and 0.32 two-head. Use the registered show-time neighbour inputs and e2s-query split-existing scoring. The optional pre-extra-pass comparison cannot alter the decision.

## Checks and decision

Use the original checks in a fresh namespace. Require matching clean pinned trainers, starts, update histories and control hashes, disjoint cohorts, and reproduction of reference fixtures. Cross-tree stock CPU and the GPU control snapshot use seed 2025. The six CPU mixture updates and independent K=1 comparison both use 2026. Verify each batch seed, direct BCE and CE4 calculations, gradients and finite weights. Require scratch GPU checks for the recorded switch and seed, stock 400-user snapshot parity, longest-user extra pass, and T24 row and dump reproduction. Check pass-2 optimizer lineage, both result seeds, chunk seeds, training exposure and extra pass lineage. Stop on failed checks.

Require complete finite matched coverage for all 723 of 732 standard reference users at REF and T24, 761 of 765 decisive REF users and 723 T24 ensemble users. Verify identical T24 review IDs and labels and dump LogLoss within 2e-6 of rows. Incomplete evidence is pending. Use 100 × (candidate summed loss / control summed loss − 1), paired user bootstrap with 2,000 draws and NumPy default_rng(0), 95% percentile intervals, original four-decimal comparisons. Report user means as well. Curve remains outside this Instant-Only screen.

The second seed must pass independently. Against next-family Tiny (SM217), each of the three individual Instant changes and the fixed T24 pair must be ≤ −0.02% with upper bound below zero. Against stock Tiny (SM204) on standard REF, four-class loss may rise at most 0.5%, conditional grade loss at most 1.0%. No pooling to rescue a miss. A full pass confirms the recipe for integration review. Apply the exploration rule (D-1207-01) only when all checks pass and the pair improves by at least 0.05%. Record both seed results regardless of outcome.

## Resources

Estimate 505 GPU minutes including checks, both passes, extra pass and scoring. Cap 570 including retries. Retain the queue, quiet windows, 0.8 GPU allocation (0.92 only on a scoring memory retry), 6 GB CPU process limit, snapshot and stop rules from the original protocol. Report raw training time, presentations/s, memory and total GPU minutes separately. No speed promotion.

Pinned trainer revisions are 5bacb65424d4a5b2c7995c5e2138ad1836fb797c for cool-down, cd22075923ab092adec4abf06cac141b235c0b1e for stock inputs and 7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090 for extra pass and scoring. The source harness is the [first-seed protocol](https://github.com/JSchoreels/anki-rwkv/tree/2fc1aabe94ce07f9c1e8d86f8daf4327ba0b1d5f/artifacts/small-model/sm222). The launcher records its own committed revision before the first ticket.
