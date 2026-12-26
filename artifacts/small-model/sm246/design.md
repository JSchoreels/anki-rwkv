# Tiny trained from zero: public against donated reviews, scored on both kinds of users (SM246)

Written on 2026-12-26 before any score of these models. Asked by Jonathan the same night. No release: weights are for this test only.

**Question.** How does a Tiny trained from zero on donated reviews compare with one trained on the public dataset, on public users and on donors? Do models trained on public data predict donors worse, and does it depend on the scheduler?

**Training.** Tiny Instant model (`w64-c1-d2p1u1`), random start, no teacher, no session inputs, stock loss. SM199's trainer and SM196's matched sets: 2,500 public users or 2,500 donors, 99,603,332 reviews per pass on each side, five passes, seeds 2025 and 2026. Same user slots, order, sizes and batch seeds; only the data differs.

**Evaluation users,** each history up to 200,000 reviews, never trained on by the four models:
- *Public:* the 723-user set.
- *Donors:* a random 700 of the donors that no training run used (grouped with today's files), plus the 118 others that uploaded from the fork, used only for the scheduler split. Donors sharing 10 or more reviews with one public training user or training donor are removed.

**Metric.** Instant LogLoss over every review the model can be asked about, pooled over reviews, with a bootstrap over users. LogLoss of two user groups is not comparable by itself, so the results are differences between models on the same reviews.

**Read-outs.**
1. *Main:* donated-trained against public-trained, on each group, averaged over the two seeds. "About equal" if the change is within 0.10%, which is about twice the seed noise seen in SM199 (0.03-0.05%). One seed is only a preview.
2. *Home advantage:* the change on donors minus the change on public users.
3. Today's Tiny, the new Tiny (SM243) and the new Small (SM242), all trained on public data, on both groups: calibration, and distance to the short runs.
4. *By scheduler,* donors only. The scheduler that set the interval is read from the ease field of the card's previous answer: 1300 or more = SM-2, 100 to 1100 = FSRS, 0 = learning steps or unknown. RWKV writes the same values as FSRS, and the campaign exports do not keep the RWKV switch (checked on 60 fork uploads), so RWKV reviews cannot be labelled. Stand-in: FSRS-range reviews of the last 30 days from donors that uploaded from the fork, against the same from other donors. Some of the first group use RWKV, others FSRS.

**Limits.** Short runs, far from full training. Training donors come from December 3 and were matched in size to public users. Public reviews carry no ease field, so the scheduler split exists only for donors.

**Amended on 2026-12-26 at 11:10, after the first pair was read and before the second.** The RWKV switch does exist in the fork's original uploads (`other["jschoreels.rwkv"]` of each preset). Our revlog-only cleaning drops it, which is why the check above missed it. `labels.py` reads it from the archived originals. New split, with the older stand-in kept: FSRS-range reviews of the donor's last 30 days, with RWKV on or off in the card's preset at the newest upload. It still does not record when RWKV was switched on.
