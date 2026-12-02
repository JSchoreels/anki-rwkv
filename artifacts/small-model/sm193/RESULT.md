# obezag's free inputs: wider clock and card history summaries (SM193): result

Finished Wed 2026-12-02 16:12 (`SM193 DONE`, report exit 0). GPU minutes: 178 (the 5-hour budget was not reached). Both arms are NO GO. The design is in `design.md`; the full tables are in `sm193-result.md` and `sm193-result.json`.

## Question

obezag (RWKV4Anki v2o) reports gains from inputs that cost nothing to store. Two of them are not yet in our models. Does either input group make six-layer Tiny Instant-Only with session inputs (SM183) better by at least the bar of its cost class, when it is retrained with the same recipe and seed as the write-back screen's control (SM189)? His IDs are kept as he wrote them.

## Arms, inputs and bars

- **The same with the wider clock inputs (SM193), obezag's v2-xa extension.** Six new columns: the time since the last answer of the same note, of the same deck and of the same preset, each at show time and end-to-start (gaps under 5 minutes are clamped to 5 minutes), plus one "no earlier review" flag for each. The card clock (our interval inputs) and the user clock (the gap since the previous review, from the session inputs (SM179)) already exist, so they were not added. Bar: **0.02%**, because the fork needs only a few bytes per deck or preset, and the note clock can be read with one indexed revlog query, as the fork already does for a card's latest row. If the fork stored the note clock instead, it would cost about 8 bytes per note, so the report also says whether the arm passes 0.05%.
- **The same with card history summaries (SM193), obezag's v2-xabdfhijklmn.** Four new columns: the card's last successful interval, its longest successful interval, its number of distinct study days, and a "no successful interval yet" flag. Bar: **0.05%**, because the fork stores none of this per card today and would need about 10 new bytes per card.
- **Control:** six-layer Tiny Instant-Only with session inputs (SM183), retrained by the write-back screen's control recipe (SM189), seed 2025. It was reused read-only, and the new run tree reproduces its rows exactly with the flags off.

## Rule

An arm is GO only if, on all three read-outs (the 732 set at the reference format, the decisive users at the reference format, and the 732 set at the shipped T24 format), the instant LogLoss change against the control is at most minus its bar and the upper end of its paired-bootstrap 95% CI is below 0. Otherwise it is NO GO. Both the point value and the CI are required, because a single-pair CI can exclude 0 at about 0.005%.

## Verdicts

- **The same with the wider clock inputs (SM193, obezag's v2-xa extension): NO GO at the 0.02% bar.** All three CIs are below 0, but the gains (0.0075% to 0.0101%) are less than half of the bar, and about the size of the seed noise (0.0075%, from the seed-noise check (SM191)). It would not pass 0.05% either.
- **The same with card history summaries (SM193, obezag's v2-xabdfhijklmn): NO GO at the 0.05% bar.** It is slightly worse than the control on all three read-outs (about +0.002%), and the CIs are above 0. It would not pass 0.02% either.

## The six comparisons (instant LogLoss, against the control)

| arm | set / format | users | control LogLoss | arm LogLoss | difference | 95% CI | 128+ answers |
|---|---|---|---|---|---|---|---|
| wider clock inputs (SM193) | 732 set, reference | 723 | 0.277447 | 0.277423 | -0.0086% | [-0.0114, -0.0060] | -0.009% |
| wider clock inputs (SM193) | decisive users, reference | 761 | 0.278604 | 0.278576 | -0.0101% | [-0.0126, -0.0077] | -0.009% |
| wider clock inputs (SM193) | 732 set, T24 | 723 | 0.277687 | 0.277667 | -0.0075% | [-0.0103, -0.0048] | +0.008% |
| card history summaries (SM193) | 732 set, reference | 723 | 0.277447 | 0.277453 | +0.0020% | [+0.0010, +0.0031] | +0.010% |
| card history summaries (SM193) | decisive users, reference | 761 | 0.278604 | 0.278609 | +0.0018% | [+0.0010, +0.0025] | +0.004% |
| card history summaries (SM193) | 732 set, T24 | 723 | 0.277687 | 0.277695 | +0.0029% | [+0.0018, +0.0040] | +0.012% |

## Report-only results

- **Format cost (T24 versus reference, 732 set):** control +0.0865% [+0.0790, +0.0948]; wider clock inputs +0.0877% [+0.0801, +0.0960]; card history summaries +0.0874% [+0.0798, +0.0958]. The new inputs do not change how well the T24 format holds.
- **Gap bins (the reviews since the card's previous review):** the wider clock inputs gain more where the gap is long. On the 732 set the change is -0.0002% for gaps of 1-15, -0.0011% for 16-63, -0.0080% for 64-511, -0.0097% for 512-4,095 and -0.0165% for 4,096 and more (the last three have CIs below 0). The card history summaries are slightly worse in every bin, most for gaps of 512-4,095 (+0.0038%). All of these are far below the bars.
- **Training:** the control (SM189) ran at 83,407 reviews/s for 44.5 minutes and 7,715 MiB peak. The wider clock inputs ran at 77,630 reviews/s for 47.8 minutes (7,724 MiB), 6.9% slower. The card history summaries ran at 79,823 reviews/s for 46.5 minutes (7,718 MiB), 4.3% slower. Each arm trained on the same 5,500 users and 222,527,100 reviews. Parameters grew from 185,825 to 186,593 (clock) and 186,337 (history).
- **GPU minutes:** 178 in total (smoke 1.5, clock training 47.8, history training 46.5, the rest scoring).

## Why these inputs likely add little here

- **Our base already has most of what obezag's v1 base lacked.** `design.md` notes that his gains were measured on his own v1 model, without our session inputs and without our show-time interval inputs. We already have the card clock (the interval inputs at show time) and the user clock (the gap since the previous review of any card, from the session inputs (SM179)). So the part of his v2-xa gain that comes from knowing how long ago things were studied is already in our model. What is left for the wider clock inputs is only the note, deck and preset clocks. The gap bins fit this: the small gain sits in the long-gap bins, and short gaps gain nothing.
- **The note clock is mostly the card's own interval.** Most notes have one card, so for them the note clock repeats what the card inputs already say (design.md, "Doubts"). Within a session, deck and preset gaps are a few seconds and are already carried by the user gap, and the clamp to 5 minutes removes them on purpose.
- **The card history summaries overlap with the model's own memory.** The recurrent state of each card already remembers its past intervals and ratings, so the last and longest successful intervals and the study-day count are mostly things it can derive itself. The result is a slightly worse score, not a better one.
- **The new weights start at zero and train only in phase B.** To keep the recipe identical to the control, the new input weights of the first layer are zero at step 0, stay frozen in phase A, and learn only in phase B at the trunk learning rate (1.4e-4, cosine decay). A slow learner may under-use new inputs under this recipe (the new columns are only 768 and 512 weights out of about 186,000). So a NO GO means "not shown at this recipe". A follow-up could give the new columns their own learning rate, with a matched control, but with gains this far under the bars we do not expect it to change the verdict.

## Side finding (not part of the rule)

In the fork's Python bridge, `pylib/rsbridge/lib.rs` passes `show_millis: None` for every review input, and the engine gives session inputs zeros when `show_millis` is missing. The session inputs (SM179) therefore appear to be zeros in the app today, and clock inputs would need the show time as well. This is left to the main session.
