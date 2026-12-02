# obezag's creation-time inputs (SM194) and the DQ07 scoring check: result

Read out on Wed 2026-12-02 after `SM194 DONE` at 20:15. GPU used: 206 minutes in total, from one launcher.

## Verdicts

- **Creation-time inputs (SM194, obezag's v2-xab and the batch part of v2-xabdf): NO GO at the 0.02% bar.** The best of its four read-outs is -0.0075%, far from the required -0.02%. It would not pass the 0.05% bar either.
- **Sibling inputs (SM194, obezag's v2-xabd): NO GO at the 0.02% bar.** The best read-out is -0.0072%. It would not pass 0.05% either.
- **DQ07 (deleted-card note collision in the scorer): no fix needed.** Scoring with int64 id codes changes LogLoss by -0.0015% [-0.0034, +0.0006], inside the 0.02% band.

### Why the report says PENDING and why that does not change the verdicts

`sm194_report.py` exited with code 2 and wrote PENDING for both arms. This is a technicality, not a broken run. The identity check is clean (no problems), no row is non-finite, and the other three read-outs of each arm are complete (723, 761 and 723 users). Only the new read-out on existing cards has 708 users, while the pre-registered minimum is 720 users (`MIN_USERS["732"]`, taken from the all-reviews read-out). The missing 15 users of the 732 set are users whose cards are all deleted: their existing-card subset has size 0 in every scoring, so they can never count in that read-out. A rerun of the launcher cannot add them, because the scorers already produced their rows. (A 16th row, user 3735, failed with an error in each arm scoring and is also outside the 723.) The threshold was simply copied from the all-reviews read-out and was unreachable for the existing-cards read-out. I left the rule and the report unchanged, so the committed json still says PENDING. Because every point value is between -0.0047% and -0.0076%, about a third of the 0.02% bar, the decision is NO GO whatever the user count is.

## The question

obezag's research reported gains from inputs that describe how and when a card came into the collection (v2-xab: the delay from card creation to its first show; v2-xabdf: the same plus whether the deck was a premade one; v2-xabd: the other cards of the same note). Do those inputs improve our six-layer Tiny Instant-Only with session inputs (SM183), retrained by the write-back screen's control recipe (SM189), seed 2025, by at least 0.02% (free inputs, because the fork already holds card ids and note ids at show time and can read them as creation times)?

## The -id join check

The creation times come from the second export (the -id parquet files). `sm194_join.py` and `join-check.json` show that all 10,000 users join exactly. Revlogs join by the shared parquet row index (for 5,804 users the -id rows are stored in another order), rating, state and duration are identical on every row, card ids are one to one, the cards tables are row-aligned, note and deck pairs are one to one, and the deleted cards (26.8% of all reviews) are the same set. The -id export recomputes the day offset, elapsed days and elapsed seconds from show times, so only its ids are used.

## The inputs

Both arms train with SM189's control command unchanged (seed 2025, 5,000 gate users, 5,500 training users, 222,527,100 reviews), plus extra input columns after the six session columns. Nothing from review k's answer or a later review enters (proof C2, 0 mismatches), and the cards table is cut to creation times at or before the show time.

- **The same with creation-time inputs (SM194)**, 4 columns: the log delay from card creation to the card's first show (v2-xab), a flag for an invalid creation time, the log gap in milliseconds to the nearest other note created before the show, and a batch flag (gap at most 10 ms; the batch part of v2-xabdf). Plus 512 parameters over 185,825.
- **The same with sibling inputs (SM194)**, 3 columns (v2-xabd): the log number of the note's cards created so far, the card's creation rank among them, and a flag that all of them were created within 1 second. Plus 384 parameters.
- **Matched control:** SM189's control rows, reused read-only. With the flags off, the new run tree reproduces SM189's batches bit for bit and its scores exactly.

### Why the premade-deck part (of v2-xabdf) was left out

The deck in the dataset is the card's final deck, not its deck at review time. On 200 training users, the deck was created after the review for 16% of existing-card reviews (the card was moved later into a newer deck) and 86% of deleted-card reviews. A deck creation time or a premade-deck flag would therefore carry later moves and deletions into the inputs, which is a leak. The statistics showed this before any training and the deck inputs were removed.

## The rule

An arm is GO when the change is at most -0.02% with the upper end of its 95% paired-bootstrap CI below 0 on all four read-outs: the 732 set at REF, the decisive users at REF, the 732 set at T24 (the three of the earlier free inputs screen (SM193)), and the existing cards of the 732 set at REF (new here, because the app only scores existing cards and deleted cards are where these inputs are least faithful).

## The tables (change in LogLoss, instant head, negative is better)

| arm | read-out | users | control LogLoss | arm LogLoss | change | 95% CI |
|---|---|---|---|---|---|---|
| creation-time inputs (SM194) | 732 set, REF | 723 | 0.277447 | 0.277426 | -0.0075% | [-0.0105, -0.0048] |
| creation-time inputs (SM194) | decisive users, REF | 761 | 0.278604 | 0.278585 | -0.0068% | [-0.0095, -0.0041] |
| creation-time inputs (SM194) | 732 set, T24 | 723 | 0.277687 | 0.277666 | -0.0076% | [-0.0105, -0.0049] |
| creation-time inputs (SM194) | existing cards, 732 set, REF | 708 | 0.271824 | 0.271809 | -0.0055% | [-0.0088, -0.0024] |
| sibling inputs (SM194) | 732 set, REF | 723 | 0.277447 | 0.277433 | -0.0051% | [-0.0089, -0.0013] |
| sibling inputs (SM194) | decisive users, REF | 761 | 0.278604 | 0.278591 | -0.0047% | [-0.0083, -0.0011] |
| sibling inputs (SM194) | 732 set, T24 | 723 | 0.277687 | 0.277673 | -0.0053% | [-0.0092, -0.0014] |
| sibling inputs (SM194) | existing cards, 732 set, REF | 708 | 0.271824 | 0.271804 | -0.0072% | [-0.0120, -0.0024] |

The CIs are below 0, so the gains are real but tiny: seed noise alone is 0.0075% (SM191), so the changes are about one seed-noise unit.

Report-only, deleted cards of the 732 set at REF (617 users): creation-time inputs -0.0144% [-0.0199, -0.0086], sibling inputs +0.0020% [0.0000, +0.0040]. The creation-time gain is larger on deleted cards, which is the unfaithful part of the data (their batch flag is 43% versus 23% on existing cards, because the siblings of deleted multi-card notes become one-card notes 1 ms apart), and it is not available to the app.

Report-only, answers 128 and more (732 set, REF): creation-time inputs -0.0008% [-0.0165, +0.0396], sibling inputs -0.0027% [-0.0107, +0.0107]. Nothing measurable.

Report-only, gap bins (creation-time inputs vs control, 732 set at REF): the change is -0.0008% for gaps of 1-15, -0.0012% for 16-63, -0.0090% for 64-511, -0.0115% for 512-4095 and -0.0085% for 4096 and more. Siblings: -0.0014%, -0.0026%, -0.0041%, -0.0054%, -0.0095%. The gain, small as it is, sits on long gaps and not on first or early reviews.

Format cost of the T24 state format against REF on the 732 set is +0.0865% for the control, +0.0865% for creation-time inputs and +0.0863% for sibling inputs, so the inputs do not change it.

## DQ07: the deleted-card note collision in scoring

The scorer builds the deleted cards' placeholder note id in a float64 column, so it is rounded to steps of 64 and consecutive deleted cards share a note stream (user 4: 362 deleted cards in 19 groups). The model was trained with this collision. SM189's control model rescored on the 732 set at REF:

| scoring | all reviews (723 users) | existing cards (708) | deleted cards (617) |
|---|---|---|---|
| int64 id codes (streams unchanged) | -0.0015% [-0.0034, +0.0006] | -0.0012% [-0.0033, +0.0011] | -0.0024% [-0.0054, +0.0008] |
| one note state per deleted card | +0.0310% [+0.0163, +0.0468] | +0.0107% [+0.0055, +0.0167] | +0.1006% [+0.0454, +0.1506] |

Verdict: no fix is needed for the scorer, because using int64 id codes is within 0.02% and its CI includes 0. Giving every deleted card its own note state is worse, because the model learned the grouped streams. The fork cannot have this collision: every card the app scores has a real note, and the fork keeps ids as `i64`. Nothing in the fork changes.

## Why these inputs add little on our base

Creation delay, batch creation and sibling structure describe slow, per-card facts. On our base the model already sees the show-time intervals and the session inputs (position in the study session, time since the last answer), which carry the same information for most reviews: whether a card is brand new, freshly added or studied in a burst. What is left is the delay between creation and first study for cards that the intervals already place in time, and the number of siblings of a note, which only matters for the few percent of cards whose siblings were also studied recently. These are small effects next to the show-time intervals and the session inputs, which is what the measured gain of about a third of the bar shows.

## Training speed, memory and cost

| model | training reviews/s | training seconds | peak memory |
|---|---|---|---|
| control (SM189) | 83,407 | 2,668 | 7,715 MiB |
| creation-time inputs (SM194) | 78,868 | 2,822 | 7,718 MiB |
| sibling inputs (SM194) | 76,844 | 2,896 | 7,716 MiB |

The inputs cost 5% and 8% of training speed (extra input columns in the data loader). Total GPU: 206 minutes.
