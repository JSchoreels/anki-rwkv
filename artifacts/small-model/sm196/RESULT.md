# Do donated reviews train as well as the 10k dataset? (SM196)

Result of 2026-12-03. This is a data-quality screen only: no release and no go/no-go on shipping. The model trained on donations is a screen artifact and is never uploaded or published.

**Verdict: donations train as well.** Training on donated reviews costs +0.028% instant LogLoss on the 732-user set (95% interval [+0.018%, +0.039%]), against a bound of +0.05%. All three read-outs agree, so the overall line is "donations train as well". It is not "better", and it is not "worse".

## The question

The donation campaign has collected about 3,760 donors with reviews and about 437 million unique reviews. The MIT-licensed model will train only on donations. Before that, we asked whether donated reviews are as useful for training as the reviews of the 10k dataset, review for review, or whether they need filtering.

## The two arms

Both arms use the same recipe, the same seed (2025), the same 1,375 steps and exactly 109,511,913 training reviews. The base is the six-layer Tiny Instant-Only model with session inputs (SM183), continued by the write-back screen's control recipe (SM189).

- Arm A: the six-layer Tiny Instant-Only model with session inputs (SM183), continued by SM189's control recipe on 2,500 users of the 10k dataset (250 of them in phase A), seed 2025 (SM196 arm A, tag a-10k).
- Arm D: the same model, recipe and steps, trained on donated reviews. Each of the 2,500 slots is filled by one size-matched donor, truncated to the slot's review count (SM196 arm D, tag d-don).
- For reference only, the same recipe on all 5,000 gate users (SM189's control, b-ctl). It cannot be matched in size, because only about 3,180 donors are eligible.

How the donors were built and sampled: duplicates were removed within and across donors; each donor was built with the dataset builder's own rules; and card, note, deck and preset ids were remapped to dense order-preserving ranks, as in the 10k export (raw Anki ids would have changed how deleted-card placeholder notes group). Slots were filled in decreasing review count with a random unused eligible donor whose size is within x1.25 of the slot user's own, widened step by step. Matching the size keeps the share of complete histories similar in both arms.

Leak exclusion: a donor is excluded if any review matches an evaluation user's review on (answer time in ms, rating, duration). This strict rule excluded 576 of 3,761 donors. Most of these matches are chance (shifting by one day flags almost as many); roughly 60 to 80 donors are real overlaps. An earlier independent audit found five evaluation users who overlap donations, and all five are caught. The built rows of the 2,500 planned donors have zero matches.

Differences between the data (aggregates): donor histories are younger (median 429 days against 1,034), with fewer learning steps, fewer Easy answers and shorter durations. Only 1.2% of donor reviews belong to deleted cards, against 26.8% in the 10k dataset.

## The rule

For each read-out, the change in instant LogLoss of arm D against arm A is measured with a paired user bootstrap (2,000 draws, seed 0, 95% interval). "Better" means at most -0.05% with the interval below 0. "As well" means the interval's upper bound is at most +0.05%. "Worse" is anything else. The overall line is the weakest of the three read-outs.

## The three read-outs

| read-out | users | arm A LogLoss | arm D LogLoss | instant difference | 95% interval | users with 128+ answers |
|---|---|---|---|---|---|---|
| 732 set, reference format | 723 | 0.27749 | 0.277567 | +0.028% | [+0.018%, +0.039%] | +0.054% |
| decisive users, reference format | 761 | 0.278632 | 0.278705 | +0.026% | [+0.018%, +0.036%] | +0.058% |
| 732 set, T24 format | 723 | 0.277725 | 0.27781 | +0.030% | [+0.021%, +0.041%] | +0.051% |

Overall: donations train as well. The users with 128 or more answers on a card sit at about +0.05% to +0.06%, slightly above the others; that column is for information and is not part of the rule.

## Where the small penalty comes from (report only)

The penalty is not spread evenly. On the 732 set in the reference format it is +0.018% on existing cards (708 users, interval [+0.006%, +0.030%]) and +0.063% on deleted cards (617 users, interval [+0.047%, +0.083%]).

This fits the data. The evaluation users have 26.8% of their reviews on deleted cards, while donors have only 1.2%, because the revlog-only copies of partial-deck uploads drop the rows of deleted cards. So arm D has seen very little of the kind of history it is then graded on most harshly. Donor histories are also younger (median 429 days against 1,034), so there is less long-run behaviour to learn from.

## The timezone gap

Campaign uploads lack the `localOffset` and `rollover` fields: the fork's exporter does not copy them (see `docs/DONATIONS_DATASET.md` on main). For 2,195 of the 2,500 donors the UTC offset therefore comes from `creationOffset`, and for 179 it falls back to UTC. Without the true local day boundary, on average about 2.5% of a donor's reviews land on the wrong day. This may cost a little of the penalty too. This screen cannot separate it from the deleted-card effect, but fixing the export is cheap and would remove the doubt.

## The bias that favours the donations

The 10k gate users that make up arm A are among the base model's own 8,000 training users, so arm A repeats data the base has already seen, while arm D's data is new to it. This favours arm D. That is why "as well" is the honest reading and not "better": if donations had come out better, novelty alone could explain it. As it is, they come out slightly worse even with this advantage, so the small penalty is probably real, and probably a little understated.

## Other doubts

- Selection: the strict leak rule and the size matching pick donors (about 85% of donors are eligible), so the sample is not all donations.
- Truncation: each donor contributes its first reviews up to the slot's count.
- Half the training size of SM189's control: differences may be smaller or larger at 5,000 users.

## What halving the data costs (report only)

Against SM189's control on all 5,000 gate users (b-ctl), on the 732 set in the reference format:

- arm A (10k data, 2,500 users) is +0.015% worse (interval [+0.009%, +0.022%]); on the decisive users +0.010%;
- arm D (donations, 2,500 users) is +0.043% worse (interval [+0.034%, +0.053%]); on the decisive users +0.036%.

So halving the 10k data alone costs +0.015%, about half of the +0.028% that switching to donations adds on top. Both are small.

## Format cost, T24 against the reference format (report only)

On the 732 set, the T24 format costs +0.085% for arm A and +0.088% for arm D, so the format cost is the same for both kinds of data.

## Training-loss breakdowns (report only)

These come from the per-slot training loss of arm D against arm A (2,250 slots with a log; the overall gap is +0.40% in training loss, with a median paired change of -1.28%, so a minority of slots drives the mean). They are noisy and cut from one run each, so they are hints for filters, not results.

- By source: the campaign donors, which are 2,163 of the 2,250 slots, are +0.25%. The other 87 slots come from three small outside groups and are worse: +1.2%, +2.8% and +13.8% in the three groups (of 44, 16 and 27 slots), so the one worth looking at is the 27-slot group, which holds the most unusual histories.
- By donor size: donors of 200k reviews or more are better than the matched 10k users (-2.6%, 232 slots). Donors of 10k to 50k reviews (+0.9%, 965 slots), 50k to 200k (+1.1%, 788 slots) and under 10k (+0.8%, 265 slots) are slightly worse. Large donors lose nothing.
- By research export: the 163 slots whose donor also gave a research export are better (-2.0%) than the 2,087 collection-only slots (+0.6%).
- By slot size: the slots of 40k to 81,919 reviews are the worst (+3.3%, 385 slots); the capped slots of 81,920 reviews are better (-1.2%, 542 slots); the smaller slots are about +0.7% to +0.9%.

## Training speed and GPU time

| arm | training reviews per second | training time | peak memory |
|---|---|---|---|
| a-10k | 82,149 | 1,333 s | 7,585 MiB |
| d-don | 84,792 | 1,292 s | 7,917 MiB |

Total GPU time of SM196: 120 minutes (smoke 1, training 22 and 22, scoring about 74), well inside the 360-minute budget. Both arms trained from the same commit of the run tree, with the plan hash checked.
