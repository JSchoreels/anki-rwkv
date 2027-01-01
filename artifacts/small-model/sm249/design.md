# MIT Big, first epochs (SM249)

Written on 2026-12-30, before any training. Asked by Jonathan the same day: no Anki model may teach the MIT family, because the public dataset's terms do not allow an MIT licence, so start epochs of MIT Big.

**What makes it MIT.** Random start, no teacher, only the frozen campaign donations of December 26 (the same 8,526 donors and 785.8 million reviews as MIT Tiny and MIT Small, SM247). No public-dataset model takes part in training, choosing or stopping. The 1,000 held-out donors stay out.

**Model.** Anki Big's architecture (`fork`, 2,762,884 parameters), both heads, show-time inputs, no session inputs.

**Training.** SM247's constant epochs: learning rate 7e-4, 2,048-review windows, carried state. 8 lanes instead of 16, because Big needs about eight times Small's memory per review. Histories whose state table exceeds 768 MiB keep it in main memory, as in Big's earlier epochs.

**Order.**
1. Probe: the same 10 to 14 million reviews with two sets of speed options (Small's and Big's old ones), including the longest history. The faster one that finishes under 13.2 GB reserved is used.
2. Up to 5 constant epochs, no cooldown. Expected 15 to 19 hours each before the probe; about 9 hours as measured by it (24,000 reviews/s). Each one is scored on the 300 stopping donors and kept in the learning-curve record.

**Read-out.** After each epoch: LogLoss of both heads on the stopping donors, next to the same epoch of MIT Tiny and MIT Small. If MIT Big is not ahead of MIT Small by epoch 3, stop and tell Jonathan: a teacher that is no better cannot help. After epoch 5: Jonathan decides on more epochs, the cooldown and the teacher step.

**Amended on 2026-12-30 at 13:49, after epoch 1 crashed at 29.5M reviews.** A prediction became invalid (not a number), the GPU stopped and Windows reset the driver. Saved weights were valid and the last losses calm. But on the same donors in the same order, MIT Big's training loss had drifted from level with MIT Small to 2%, 7% and 11% worse. The rate of 7e-4 comes from the smaller models with twice the batch. Before epoch 1 restarts from zero: the first 340 donors (crash donor included) at 3.5e-4, 7e-4 (does the crash repeat?) and 1.75e-4, the two new rates with a 200-update warmup. The lowest mean LogLoss on the 300 stopping donors is used. The crashed attempt is kept as `e1-crashed`. Later crashes resume from the snapshot at most twice.

**Result of the rate tests, 2026-12-30 at 14:58.** Learning rate 1.75e-4 is used; epoch 1 restarted from zero.

| Constant learning rate | RWKV-Curve LogLoss | RWKV-Instant LogLoss |
|---|---|---|
| 7e-4 | crashed | crashed |
| 3.5e-4 | 0.402786 | 0.376687 |
| 1.75e-4 | 0.399728 | 0.370524 |
| MIT Small after 400 donors, for reference | 0.389476 | 0.377429 |

(300 stopping donors, 6.9M reviews; MIT Big after 340 donors, so MIT Small had seen more.)

**The crash is in the training, not the GPU.** The repeat at 7e-4 stopped at the same place, and all 1,988 recorded updates have the same loss and gradient norm as the first attempt. The exact operation that produced the invalid value was not traced. Limits: 1.75e-4 was the lowest rate tried, and a test this short favours low rates, so a rate between 1.75e-4 and 3.5e-4 may be better over full epochs.

**Second stop, 2026-12-30 at 16:25, fixed at 16:28.** After 1,364 donors, one batch had no review to score and the trainer refused it. The cuts that prevent this had been made for MIT Small's 16 stretches per batch and were reused by mistake for MIT Big's 8. `windows8.py` rescanned all 8,526 donors: 8 need their last few reviews cut (767 reviews in all). For the rest of epoch 1, 7 donors are cut (640 reviews); the eighth had already been trained without a problem. Later epochs use all 8 cuts. Epoch 1 resumed from the snapshot at 1,300 donors with the same learning rate and no second warmup.

`big.py` also now accepts a resumed epoch: the trainer's result covers only the donors after the snapshot, so `whole()` checks that both parts add up and writes the totals. Tested on a copy of the folder before the restart.

**Early sign (training loss, not LogLoss on held-out donors):** on the same donors in the same order, MIT Big is 2.3% to 3.0% below MIT Small over donors 680 to 1,360. At 7e-4 it had fallen behind.

**Amended on 2026-12-30 at 18:05, by Jonathan: 10 epochs instead of 5** (D-1230-06), about as many as the original big model. The launcher already running stops after epoch 5; `more.py` then starts `big.py` again, which skips the finished epochs. The stop rule from epoch 3 stays. Anki Big's two released models are scored on the same users with `anki_big.py`, for comparison only.

**Amended on 2027-01-01, by Jonathan: on to 15 or 20 epochs while it still improves** (D-0101-01). At least 10 epochs, at most 20. From epoch 10 on, training ends after four epochs in a row without a new best mean of the two LogLosses on the stopping donors, the rule MIT Tiny and MIT Small had. The check against MIT Small stays where MIT Small has the same epoch (up to 10). The launcher already running stops after epoch 10; `more.py` then starts `big.py` again.
