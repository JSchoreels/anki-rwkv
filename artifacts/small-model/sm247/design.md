# MIT Tiny, first version (SM247)

Written on 2026-12-26 before the data was split and before any training. Approved by Jonathan the same day (D-1226-03): train the MIT family, Tiny first, then Small. Nothing is released or uploaded without his OK.

**What makes it MIT.** Random start, no teacher, only campaign donations. The public dataset is used to compare, never to train, choose or stop.

**Data.** One frozen copy of the campaign donations (December 26, 11:05). Other donation sources are left out until their terms are confirmed.
- One false "donor" of 972 files was split by shared reviews (754 parts). Its parts are only used for training.
- Dropped: invalid values; under 100 reviews; recall under 30% or over 99.5% on 500 or more spaced reviews; more than half of the answers without a time (1,000 or more reviews); over 20,000 reviews in a day.
- 700 test donors and 300 stopping donors, drawn at random from histories of 200 to 200,000 reviews (stopping: up to 120,000). None shares 10 or more reviews with another donor or with a public training user.
- Donors sharing 10 or more reviews with a public evaluation user are not trained on.
- Donors who join later form a second test group of about 2,000, not touched until a release decision.

**Training.** SM174's recipe from zero: Tiny with both heads (`w64-c1-d2p1u1`), show-time inputs, no session inputs, 2,048-review windows, 16 lanes, learning rate 7e-4. At most three full passes, then one pass with the rate falling to 0. After each full pass, the stopping donors are scored (mean of curve and instant LogLoss). Training stops early if the gain is under 0.05%; the final pass starts from the best one.

**Read-out,** pooled LogLoss with a bootstrap over users, both heads:
1. MIT Tiny against today's Anki Tiny two-head model (sm130th) on the 700 test donors. Expected from SM174: 1 to 2% worse, because the training is short.
2. The same on 678 public users.
3. RWKV on or off, and SM-2 or FSRS, on the test donors.

There is no pass or fail bar. The result decides whether the long training is worth its two to three days. MIT Small follows with the same data and rules.

**Amended on 2026-12-26 at 19:52, by Jonathan: about 15 constant passes before any cooldown.** `long.py` continues MIT Tiny from pass 3 (not from its short cooldown), then MIT Small from pass 1. Each pass is scored on the 300 stopping donors. A size stops early only after four passes without a new best. The cooldown is a separate step, decided on these results. The test donors are not scored again before that.

**Learning-curve record, asked by Jonathan on 2026-12-26.** `history.py` keeps every epoch's model, its per-user losses and one line in `history.jsonl` (donors, reviews seen, updates, scores). When a size has all its epochs, they are also scored on the 700 test donors and the 678 public users. Those scores are only for comparing with later trainings on more donors, never for choosing an epoch: that uses the stopping donors. The 1,000 held-out donors must stay out of every later MIT training.

**Amended on 2026-12-27 at 11:45, before the long cooldown.** It starts from epoch 15, the last one, not from epoch 11, the best on the stopping donors (Jonathan's question). The two are level there: mean 0.34207 against 0.34204, curve -0.138% [-0.378, +0.090], instant +0.166% [+0.051, +0.324]. Single epochs swing by up to 0.5% at the constant rate, so the "best" one is partly luck, and epoch 15 has seen 3.1 billion more reviews. The test donors played no part in this choice.
