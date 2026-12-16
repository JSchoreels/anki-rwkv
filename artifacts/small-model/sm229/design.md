# Small query-gap sensitivity (SM229)

Jonathan requested a GPU benchmark on December 16. Test only the immediate recall output of Small Instant-only (SM205), six-bit state (F6), on the established three public smoke users in the held-out pool of 732. Use all 6,790 benchmark events. No model selection, training or tuning.

Compare observed query inputs against previous-answer gaps fixed at 0, 0.2, 0.5, 1, 2, 2.5, 3, 5, 10, 30, 60 and 120 seconds. Only the gap column of skipped queries changes. Preserve the remaining clocks, five other session inputs and true answer updates. The pinned scorer, master digest, reference commit and normalization are in score.py.

Require identical benchmark keys, full finite coverage, baseline LogLoss within 0.0002 per user for both heads, skipped query updates and bitwise unchanged ahead predictions and ratings. Stop on any failure. Report pooled LogLoss and mean recall, mean absolute change from zero, both directions across 85% relative to zero and unique events crossing anywhere. Treat as descriptive sensitivity on recorded reviews. No inference about scheduling accuracy, causation, queue counts or workload. No best-gap selection.

One GPU ticket, three minutes expected, ten minutes maximum. Stop for evidence review before expanding, comparing families, changing other clocks, fitting past-only gap distributions or training a scheduling head. Leave production and the app unchanged.
