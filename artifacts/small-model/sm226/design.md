# Filtered Tiny recipe comparison (SM226)

Registered on 16 December before any GPU ticket. Under the matched comparison decision (D-1216-03), estimate 850 GPU minutes and cap all attempts at 1,000 minutes, including proofs, extra passes and scoring. One preselected seed. Stop and investigate any failed check.

## Question

Does keeping 20% of the grade loss in the two cool-down passes still improve Instant after the same recall-only extra pass, on the newly required fixed training inputs (DQ08)? This establishes a matched reference for later comparisons. It cannot isolate the effect of removing reviews. The common initial checkpoint and the fixed two-head partner predate the change. Earlier performance numbers cannot replace the fresh control.

## Training

Use the revised exclusion (f82e4ad6e9f6698891ccac664285f429edc24bfd) on both public exports with the dq08-v2 suffix. Verify the partition hashes and filtered worker paths before features. Preserve original scoring data. The pinned mixture trainer (5bacb65424d4a5b2c7995c5e2138ad1836fb797c) and extra-pass and scoring code (7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090) must remain clean. Both arms use the padded Tiny start with SHA-256 9f85072659ae0ea3da56a3193ef210f56ad40f94e03f68cc50200bcd62613b91.

Run the four-grade control first with K=1 and then the candidate with K=0.2, using K times four-grade cross-entropy plus (1−K) times binary recall loss. Both use seed 2026, hard labels, Curve off, session inputs, BF16 computation and FP32 master, strided carry, one 32,768-review chunk, fresh Muon continued into pass two, shuffle seed 2 and a continuous decay. Each pass covers 8,000 public histories, 579,586,000 nominal reviews, 579,585,986 after the existing trim, 1,159,171,972 over two passes and 22,006 updates per pass. Verify offsets 905,198, 927,204 and 949,210. Rebuild targets and schedules. Compare actual masks, counts, order, learning rates, chunk seeds and exposure.

Apply the same recall-only extra pass (K=0) from each cool-down endpoint, seed 2026, first 500 then 5,000 visits, capped at 81,920 reviews per visit, two visits per update. Require 222,996,818 reviews and 2,750 updates. Verify CPU default versus K=1, independent mixed loss and gradients over six updates, GPU default parity, distinct candidate hashes and exact checkpoint continuation. Require the longest-user extra-pass smoke and reproduction of reference scores and dumps before full training.

## Decision rule

Use the [confirmation protocol](https://github.com/JSchoreels/anki-rwkv/blob/d53c532f88f1822eee3ca47d1ac58976c3ea56a1/artifacts/small-model/sm223/design.md). Score both pre-extra endpoints on standard REF and both finals on standard REF, decisive REF and standard eight-bit factors (T24). Use the same frozen two-head Tiny (SM217 thk2b) partner at 0.32 and Instant-Only at 0.68 for both pairs. Require all 723 standard and 761 decisive targets, matched counts, finite metrics, identical review IDs and labels and dump LogLoss agreement within 0.000002. Use summed loss ratios minus one in percent, paired resampling of whole users with 2,000 draws and NumPy default_rng(0), percentile 95% limits and the original four-decimal comparisons. Report user means, review-weighted results, timing, throughput and uncertainty. Curve is outside this Instant-Only trial.

Require at least 0.02% lower final Instant loss with the upper limit below zero on all three member checks and the fixed pair against the fresh stock-plus-extra control. Require final standard REF four-grade and conditional costs at most +0.5% and +1% against fresh pre-extra stock. Keep the original historical reference checks against next-family Tiny (SM217) and stock Tiny (SM204) as additional safeguards. Show the prior best mixed pair separately. Missing evidence is pending, a missed gate stops advancement and a pass permits review only. No credit for beating an earlier stock baseline again. The exploration rule (D-1207-01) requires a qualifying GO of at least 0.05% against the best same-size standard-pool result. No seed selection, weight search, deployment, broader validation or sealed-test use.
