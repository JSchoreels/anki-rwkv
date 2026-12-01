# obezag's RWKV4Anki v2o changes: tracking against our results

Source: obezag's Discord thread (Anki RWKV server, 2026-12-01, "Alright, third time's the charm..."), describing the
v2o model of RWKV4Anki. The user asked (2026-12-02) to keep obezag's own experiment IDs so that our results can be
reported back to him per ID once we have them. His numbers are LogLoss changes against his own v1 (about 4.9k training
users, 5k evaluation users, end-to-start, surviving cards only; noise threshold from two seeds). Negative = better.

When we test one of these, put our experiment as "plain name (ID)" and its result in the last two columns, and keep
his ID unchanged in the first column.

| obezag ID | Change | His result | Ours today | Our experiment | Our result |
|---|---|---|---|---|---|
| v1-xa | Drop curve heads (instant-only model) | -0.22% LogLoss, RMSE(bins) +5.6% worse | | | |
| v2-xa | Leak-free end-to-start clock (start = end - duration; gaps hidden unless > 5 min; time since review at card, note, deck, preset, user) | -0.13% | | | |
| v2-xab | Delay from card creation to first review | -0.025% (about -1% on first reviews of cards created < 1 h ago) | | | |
| v2-xabc | Rebuilt "duration hit the timeout limit" flag (after the answer) | no gain above noise | | | |
| v2-xabd | Rebuilt sibling-index flag (creation order, sibling count, trust flag) | -0.019% overall, -0.078% on multi-card notes | | | |
| v2-xabdf | Batch and premade-deck flags (note creation times about 1 ms apart; card vs deck creation vs first review) | -0.025% overall, -0.8% on early reviews | | | |
| v2-xabdfg | Deleted cards kept in training but without loss | +0.95% (worse), dropped | | | |
| v2-xabdfh | Reconstruction of presets, decks and notes for deleted cards | -0.52% on deleted cards, none on surviving | | | |
| v2-xabdfhi | "Was this card reset?" flag (pre-reset history not used) | -0.022%, -0.2% on reset cards | | | |
| v2-xabdfhij | "Untracked filtered reviews since the last tracked review" flag | below noise overall, -0.2% on flagged reviews | | | |
| v2-xabdfhijk | Remove the review-type input (learn, relearn, review, filtered) | +0.017% (worse), kept for flexibility | | | |
| v2-xabdfhijklmn | Card history summaries: last successful interval, longest successful interval, distinct study days | -0.041%, helped interday reviews most | | | |
| (training) | 8.9k training users instead of 4.9k, evaluated on 1k | -0.334% | | | |
| (training) | 15 base epochs instead of 10 | -0.034% | | | |
| v2o (final) | All of the above, end-to-start, on his final 1k evaluation users | -1.44% on surviving cards, better for 96.3% of users | | | |

There is no experiment "e" in his list (he skipped the letter).
