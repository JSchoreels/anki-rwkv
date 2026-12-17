# Prospective Small scheduling head (SM230-HEAD)

Design only, December 17. The [matched comparison](result.md) rejects using current Small (SM205) unchanged at the previous answer. This design keeps the live path intact and proposes a separate forecast conditional on a supplied known candidate.

## State boundary

The [reference batch model](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090/rwkv/model/srs_model.py#L218-L239) projects the query features before recurrent processing. Reusing the final query embedding would let presentation features reach scheduling. Instead, read the [borrowed pre-query state](https://github.com/JSchoreels/anki/blob/7b0f2dcd39e54594483816ebce10b86f70fbc268/rslib/src/rwkv/engine.rs#L1178-L1192) after the last completed update. The [five state references](https://github.com/JSchoreels/anki/blob/7b0f2dcd39e54594483816ebce10b86f70fbc268/rslib/src/rwkv/engine.rs#L5232-L5240) are card, deck, note, preset and global. The [time shift](https://github.com/JSchoreels/anki/blob/7b0f2dcd39e54594483816ebce10b86f70fbc268/rslib/src/rwkv/engine.rs#L8067-L8073) is a possible compact input. Whether an efficient, read-only path can expose it for all codecs is unverified.

## Smallest comparison to consider

Use the last available layer's 64 time-shift values for each stream, five missing-state indicators, log elapsed seconds since the candidate's last answer at the boundary, and three optional cadence inputs. Require a known card and two completed timestamps. Use zeros for unavailable stream vectors with an explicit mask. The cadence arm uses the last completed inter-answer interval, the mean of at most ten completed intervals, both log-transformed, and the number available divided by ten. The control zeros the same three columns. Both arms exclude the current gap, next duration, grade, clock advance and future pool membership. Completed answer intervals include thinking time.

A 329 to 16 to 1 network with biases and a sigmoid output would have 5,297 parameters (21,188 bytes at float32) and 5,280 multiply-accumulates per candidate excluding state decoding and nonlinearities. The [synthetic interface check](prequery-contract.py) passed 64 paired prefixes. Inputs were invariant to inaccessible future fields and the input structures stayed unchanged. Altering the preceding completed interval affected only the cadence arm. This tests an interface with fabricated vectors. It cannot certify native state extraction, unchanged live scores, update parity or throughput.

## Conditions before fitting

Use only approved, filtered training histories with fresh state provenance. Record the frozen backbone, preprocessing, chronology, metadata availability and split identities. Exclude all evaluation histories and protected cohorts from fitting and cadence selection. Build rows only from completed prefixes and known candidates. The next recorded card selects the outcome for training, never the input pool. Target the observed binary next answer on that card. A comparison cannot estimate outcomes for unpresented alternatives. Require an audited training-only feature extractor, reproducible prefix and restore behavior, and bitwise unchanged live and answer-update paths before a fit. The existing public comparison provides no training samples or clearance to train.

Before considering release, require a paired improvement over prior Small (SM113) at the boundary with upper confidence bound below zero and at most 0.005 deterioration in absolute bias and ten-bin calibration error. Check discrimination, fixed-pool stability, native latency and invalidation on input changes. Do not select or deploy based on these synthetic checks. No fit or device work was performed.
