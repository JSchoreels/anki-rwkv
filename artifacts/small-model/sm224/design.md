# Separate recall and grade gradients (SM224)

Registered before the first GPU ticket. Under the approved accuracy priority (ACC-SPLIT), estimate one comparison at about 900 GPU minutes with a 1,000-minute budget including proofs, retries and required diagnostics. Account for all attempts. No change to deployment, sealed test, donor data or current defaults.

## Question and control

Can the same forward objective preserve the distribution among passing grades better? Keep seed 2026 fixed across the newly filtered ordinary arm and the split arm. This holds the most recent confirmation recipe fixed across the data change. A suggestion to use the first seed by convention arrived after this seed was selected. Neither historical arm substitutes for the matched control. No search or pooling.

Each arm begins with the same padded Tiny Instant-Only master. Repeat two passes on 8,000 public histories, learning rate continuous over 1,162,885,448 reviews, second shuffle 2, fresh then continued Muon optimizer, BF16 computation and FP32 master. Use hard labels, Curve off and 20% grade weight. With the switch on, distribute the total passing-logit gradient equally across Hard, Good and Easy, adding back only the grade-conditional component. Preserve the Again gradient, masking and forward value. Keep the final recall-only pass unchanged on 500 then 5,000 users with seed 2026. Score each cool-down end and both final models.

## Fail closed

Prepare both first passes from fresh templates using the fixed exclusion (DQ08) in main (5b5863ea), including the matching session-time export. Check the actual protocol before each pass. Build second passes only from the corresponding complete first pass, verify optimizer and master hashes and row order. No preprocessing cache. Require 581,442,724 training reviews and 22,063 updates per pass. Check update counts, seeds, exposure, recomputed labels and schedule across arms. Verify spawned worker inputs before truncation and 222,996,818 reviews in the extra pass. Use the original unfiltered scoring inputs.

The standalone analytical checks covered 4,056 rows per mode. Six real CPU updates verified stock parity with the switch off and identical first loss with changed gradients when enabled. Before full training require a filtered original trainer vs disabled parameter hash match, a changed enabled hash and exact enabled reproduction from a saved one-user checkpoint on the same pair of users. Also require the longest-user extra-pass smoke and reproduction of reference scores and T24 dumps. Halt on failure. Review interrupted attempts before accepting totals.

## Decision rule

Use the paired procedure from Mixed-weight Tiny confirmation (SM223, d53c532f). Compare summed Instant LogLoss as 100 × (candidate/reference − 1). Bootstrap whole users 2,000 times with NumPy default_rng(0), percentile 95% limits, four decimal places. Require all 723 standard REF and T24 users, 761 decisive REF users and 723 fixed pairs, finite matched scores and counts, matched dump review IDs and labels, tolerance 0.000002. Use only the previous fixed Tiny two-head partner (SM217) at Instant-Only weight 0.68. Missing evidence is pending.

1. Against the ordinary filtered arm, after the extra pass on standard REF require conditional grade loss ≤ −0.05% with upper bound below zero and four-grade cross-entropy ≤ 0% change. Report both pre-extra effects separately.
2. Against that same arm require post-extra change ≤ 0% and upper bound below +0.02% on standard REF, decisive REF, standard T24 and the fixed pair. An interval crossing zero gives no evidence of improvement.
3. Against next-family Tiny (SM217) require the split arm to improve each of those four by at least 0.02% with upper bound below zero. Against stock Tiny (SM204) require standard REF four-grade loss ≤ +0.5% and conditional grade loss ≤ +1%. Show the ordinary arm separately.
4. Any miss bars promotion. A pass warrants review only. Report user and weighted means, timing, throughput, memory, and GPU minutes per step. Only a ≥0.05% standard-pair gain over the best same-size pair with all applicable checks qualifies for exploration credit. No credit for grade relief alone.
