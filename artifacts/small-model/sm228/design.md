# Full Tiny update timing (SM228)

The [filtered Tiny comparison (SM226)](https://github.com/JSchoreels/anki-rwkv/blob/164ceed28849de5b962b81250e2d2fec668c91c0/artifacts/small-model/sm226/sm226-result.md) recorded whole steps. Between-step gaps accounted for 1.53–1.77% of elapsed training per ordinary pass. Full chunks account for 77.29–77.45% of recorded step time. Identify where to investigate next. No change to training arithmetic, candidate, counted speed round, evaluation, release or retained model for deployment.

## Scope and preflight

Under the timing decision (D-1216-06), one timing ticket estimated at two GPU minutes, cap five including overhead. The first seven complete histories of the mixed first pass provide 25 updates covering 690,115 training reviews and 642,510 Instant labels. Discard the first two updates for phase shares. Report four fresh full chunks, 14 carried full chunks and five remaining partial steps separately. Require the same dominant phase by total time in both full groups to nominate a follow-up. No whole-pass extrapolation.

Use the original trainer (5bacb654), same starting master, fresh optimizer, seed 2026, 32,768-review chunks, BF16 with FP32 masters, session features, strided carry, 20% grade weight, original schedule across 1,159,171,972 reviews and both filtered exports (DQ08 v2). No evaluation. Verified initial master and parameter hashes, rates and boundaries. Two fresh CPU processes loaded the seven-history prefix via the original and instrumented trees, checked both filtered paths and matched the packed tensors and ordered masks byte for byte. Preparation uses one thread for the CPU check. Saved historical updates have counts only. There is no historical row-level mask proof or reference master at update 25.

## Measurement

Initialize six CUDA event markers per step before the first update. Use original start and end events. Read intervals only after synchronization. Report preparation inside the update, reset and downcast, carry plus forward and loss, backward including joins, gradient transfer with clipping and rate assignment, optimizer and residual in order. Intervals include any host submission stalls. Do not add concurrent transfer or host times. Require finite nonnegative intervals and an absolute reconciliation error below 0.01 ms per step. Report training seconds and reviews per second for this run, with historical whole-step event spans for context only. Historical accuracy throughput is ineligible as a speed control.

Stop on any update mismatch in key, seed, rate, loss, gradient norm or counts. No automatic retries. This diagnostic can identify a costly interval. It cannot demonstrate a speedup or a quality improvement.
