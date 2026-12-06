# obezag's RWKV4Anki v2o changes: tracking against our results

Source: obezag's Discord thread (Anki RWKV server, 2026-12-01, "Alright, third time's the charm..."), describing the
v2o model of RWKV4Anki. The user asked (2026-12-02) to keep obezag's own experiment IDs so that our results can be
reported back to him per ID once we have them. His numbers are LogLoss changes against his own v1 (about 4.9k training
users, 5k evaluation users, end-to-start, surviving cards only; noise threshold from two seeds). Negative = better.

When we test one of these, put our experiment as "plain name (ID)" and its result in the last two columns, and keep
his ID unchanged in the first column.

| obezag ID | Change | His result | Ours today | Our experiment | Our result |
|---|---|---|---|---|---|
| v1-xa | Drop curve heads (instant-only model) | -0.22% LogLoss, RMSE(bins) +5.6% worse | yes: Instant-Only models ship in every size (Big Instant-Only with session inputs (SM188), Small Instant-Only with session inputs (SM185)) | | |
| v2-xa | Leak-free end-to-start clock (start = end - duration; gaps hidden unless > 5 min; time since review at card, note, deck, preset, user) | -0.13% | partial: end-to-start intervals for the card stream and show-time inputs; session inputs (SM179) add the gap since the previous review; no per-note, per-deck or per-user clock, no 5-minute hiding | obezag's free inputs (SM193), arm X: time since the note's, deck's and preset's last answer at show time, gaps under 5 min clamped; free bar 0.02% | no go: -0.0086% [-0.0114, -0.0060] (732 set), -0.0101% (decisive), -0.0075% (T24); real but at seed-noise size, under the 0.02% bar |
| v2-xab | Delay from card creation to first review | -0.025% (about -1% on first reviews of cards created < 1 h ago) | no: the real-timestamp inputs (SM37) were dropped on 10-28 without a run; needs the "-id" data (card id = creation time) | obezag's creation-time inputs (SM194), arm C: delay from creation to first show (free bar 0.02%) | no go: -0.0075% [-0.0105, -0.0048] (732 set, with the batch flag), -0.0068% (decisive), -0.0076% (T24); about a third of the 0.02% bar |
| v2-xabc | Rebuilt "duration hit the timeout limit" flag (after the answer) | no gain above noise | no; the show-time error sensitivity test (SM100) found timeout recomputation moves results by about 0.002% | | |
| v2-xabd | Rebuilt sibling-index flag (creation order, sibling count, trust flag) | -0.019% overall, -0.078% on multi-card notes | no: siblings only analysed in "What makes cards stick" (SM79); creation order needs the "-id" data | obezag's creation-time inputs (SM194), arm S: siblings created so far, creation rank, one-event flag (free bar 0.02%) | no go: -0.0051% [-0.0089, -0.0013] (732 set), -0.0047% (decisive), -0.0053% (T24) |
| v2-xabdf | Batch and premade-deck flags (note creation times about 1 ms apart; card vs deck creation vs first review) | -0.025% overall, -0.8% on early reviews | no: same as v2-xab (real-timestamp inputs (SM37) dropped); deck creation time from deck ids in the "-id" data | obezag's creation-time inputs (SM194), arm C: batch flag (notes within 10 ms); premade-deck part left out (final deck ids leak later moves) | no go (batch part, inside the v2-xab arm: -0.0075%); premade-deck part not testable leak-free on this dataset |
| v2-xabdfg | Deleted cards kept in training but without loss | +0.95% (worse), dropped | no (agrees): deleted-card inputs leaked future information; leak-free retrain (SM72) | | |
| v2-xabdfh | Reconstruction of presets, decks and notes for deleted cards | -0.52% on deleted cards, none on surviving | partial: deleted-card leak check (SM71) and leak-free retrain (SM72); no reconstruction; Anki never scores deleted cards | | |
| v2-xabdfhi | "Was this card reset?" flag (pre-reset history not used) | -0.022%, -0.2% on reset cards | no; first check whether a reset is visible in the 10k data | | |
| v2-xabdfhij | "Untracked filtered reviews since the last tracked review" flag | below noise overall, -0.2% on flagged reviews | no; the data has no "untracked" marker | | |
| v2-xabdfhijk | Remove the review-type input (learn, relearn, review, filtered) | +0.017% (worse), kept for flexibility | Small and Tiny: yes, already removed (input 22 zeroed in training and in the app, `zero_features: [22]`); Big (SM187, SM188): still read on after-answer rows (never at prediction time) | Does Big read the review type (SM206): reliance of SM187/SM188 on input 22, report only (queued 12-06) | | |
| v2-xabdfhijklmn | Card history summaries: last successful interval, longest successful interval, distinct study days | -0.041%, helped interday reviews most | no: long-history summary inputs (SM27) idea never run | obezag's free inputs (SM193), arm H: last and longest successful interval, distinct study days; costed bar 0.05% (about 10 bytes per card in the fork) | no go: +0.0020% [+0.0010, +0.0031] (732 set), +0.0018% (decisive), +0.0029% (T24): slightly worse |
| (training) | 8.9k training users instead of 4.9k, evaluated on 1k | -0.334% | planned: 100k-user retrain idea (SM61) and the donation campaign; we already train on about 8k users | | |
| (training) | 15 base epochs instead of 10 | -0.034% | yes: Small trains 20-25 epochs plus a cool-down (SM72, SM63) | | |
| v2o (final) | All of the above, end-to-start, on his final 1k evaluation users | -1.44% on surviving cards, better for 96.3% of users | | | |

There is no experiment "e" in his list (he skipped the letter).

"Ours today" filled 12-02 from a read-only comparison of our code and factory results. Screens planned (in this order): per-note, per-deck and per-user time since last review at show time (v2-xa extension); card history summaries (v2-xabdfhijklmn); creation timestamps with sibling index and batch flag (v2-xab + v2-xabd + v2-xabdf, needs the "-id" data). Free changes are judged at the 0.02% bar after the seed-noise check (decision D-1202-01).
