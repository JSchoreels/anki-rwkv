# Decision log (complete)

The working record behind [DECISIONS.md](DECISIONS.md). Newest first. Each entry: who decided, the decision, why,
evidence (experiment, branch, commit), scope, how to undo it, and status. "You" = Jonathan; "Agent" = an obvious
call the agent took alone (allowed since 11-24: obvious decisions need no approval, but every one is logged here).

What still needs Jonathan, always: releases, tags, release assets, Hugging Face uploads, the fork release build,
any software install, anything touching the private Anki profile, and any real trade-off
(accuracy vs size or speed beyond the agreed budgets, scope changes to a release).

Conventions: every model as "plain name (ID)"; costs are LogLoss changes in %, CI upper bounds are 95% paired user
bootstrap; "732 set" = the standard 732-user evaluation pool (722 to 723 rule users).

---

### D-0101-01 - Train MIT Big for 15 to 20 epochs while it still improves (You)

Jonathan, January 1: "if we can still grind it out we can go to 15 20". This extends the 10 epochs of D-1230-06.

- **Limits:** at least 10 epochs, at most 20. Epoch 10 is due on the afternoon of January 3, epoch 15 on January 5 and epoch 20 on January 7.
- **When it ends earlier (Agent):** from epoch 10 on, after four epochs in a row without a new best average of the two LogLosses on the 300 stopping donors. MIT Tiny and MIT Small had the same rule. Single epochs swing at a constant learning rate, so one worse epoch is not a reason to stop.
- **Unchanged:** the check against MIT Small, which has scores up to epoch 10. The cooldown is decided after the last epoch.
- **Epoch 6 (January 2, 01:34):** 9 h 35 min at 22,789 reviews/s. LogLoss 0.3479 and 0.3308, the best so far: 0.26% and 0.21% better than epoch 4, 0.63% and 0.54% better than MIT Small after its sixth epoch, and 0.55% and 0.67% behind the finished Anki Big.
- **Epoch 7 (January 2, 11:09):** 9 h 32 min at 22,881 reviews/s. LogLoss 0.3476 and 0.3309, level with epoch 6 (0.09% better, within the noise, and 0.03% worse). It is 0.97% and 0.60% better than MIT Small after its seventh epoch, and 0.46% and 0.70% behind the finished Anki Big.
- **Epoch 8 (January 2, 20:45):** 9 h 34 min at 22,810 reviews/s. LogLoss 0.3495 and 0.3311: 0.55% worse than epoch 7 on RWKV-Curve, level on RWKV-Instant (0.06% worse, within the noise). MIT Small and MIT Tiny also got worse at their epoch 8. It is 1.22% and 0.69% better than MIT Small after its eighth epoch, and 1.01% and 0.76% behind the finished Anki Big. Epoch 7 stays the best.
- **Later as a result:** the cooldown and the start-of-day recall forecast scoring, which wait for the GPU.
- **Undo:** create `gpu/STOP` in the experiment folder to stop after the current epoch.

### D-1231-01 - Merge donors strictly, never by study time (You)

Expertium noticed that the private dataset had 11,057 donors and the campaign page 10,436. The page was wrong. Jonathan asked for a much stricter rule.

- **Old rule:** files were one donor if they shared 10% of their review times, or if at least half of the smaller file's 10-minute study periods were also in the other file.
- **What was wrong:** of 1,340 pairs joined only by study time, 1,320 had answered cards within 5 seconds of each other at least 30 times, so they are two people. One chain held 1,149 files. Of 1,838 pairs joined by shared review times, 190 matched on other cards: some files store whole seconds, which match a busy history by accident.
- **New rule:** the same donor ID (stable across uploads from the add-on), or at least 95% of the smaller file's reviews in the other file, for the same cards.
- **Why 95% and not 99% (Agent):** among pairs with the same donor ID, 91% overlap by 95% or more, and 82% by 99% or more, because people delete cards between uploads. 99% would add only 34 donors.
- **Effect on December 31:** 11,659 donors with reviews on the page, 11,414 of them through the add-on. The page's history was recalculated from the first day. Review totals barely change.
- **Test donors stay protected (Agent):** a new donor who shares 10% or more with a held-out donor is counted, but gets the role `left_out` in the private dataset, never training.
- **Undo:** `SAME_SHARE` in `scripts/donor_inventory.py`; then `scripts/update_donations_site.py --rebuild-history`.

### D-1230-06 - Train MIT Big for 10 epochs, not 5 (You)

Jonathan wants MIT Big (SM249) to get about as many epochs as the previous big model.

- **Reference:** the documented recipe of the original big model is about 10 epochs with a constant rate after the warmup, then 2 with a falling rate. Anki Big adds two of our own epochs to those weights. MIT Big's epochs hold about twice the reviews of ours (786 million against 370 million).
- **Unchanged:** training stops if MIT Big is not ahead of MIT Small from epoch 3 on. The cooldown is decided after the last epoch.
- **Worth a later test (Agent):** the original recipe reached a rate of 7e-4 over 20,000 warmup updates. Ours crashed at that rate after a 5-update warmup, and MIT Big now trains at 1.75e-4. If its scores level off, a higher rate with a long warmup is the first thing to try.
- **Epoch 1 (December 31, 01:03):** 9 h 43 min at 22,449 reviews/s. On the 300 stopping donors, LogLoss is 0.3548 (RWKV-Curve) and 0.3364 (RWKV-Instant). MIT Small had 0.3624 and 0.3405 after its first epoch. The finished Anki Big has 0.3460 and 0.3286.
- **Epoch 2 (December 31, 11:03):** 9 h 32 min at 22,886 reviews/s. LogLoss 0.3495 and 0.3333, against 0.3518 and 0.3359 for MIT Small after its second epoch.
- **Epoch 3 crashed once (December 31, 19:14):** the computer ran out of virtual memory while the donation page's hourly recount ran next to training. It resumed by itself from its snapshot a minute later. The recount peaked near 15 GB while it removed copies shared between donors, and training itself needs 27 to 29 GB. `scripts/review_dedup.py` now keeps the matching pairs in temporary files and handles a few donors at a time: 3.9 GB at full size, with identical results on 2,438 donors (294 million reviews).
- **Epoch 3 (December 31, 20:48):** 9 h 36 min at 22,737 reviews/s. LogLoss 0.3493 and 0.3327, against 0.3520 and 0.3343 for MIT Small after its third epoch: 0.77% and 0.48% better, both intervals clear of zero, so MIT Big continues. RWKV-Curve hardly moved since epoch 2 (0.06% better, interval includes zero). MIT Small and MIT Tiny also stood still between epochs 2 and 3.
- **Epoch 4 (January 1, 06:23):** 9 h 33 min at 22,851 reviews/s, no crash. LogLoss 0.3488 and 0.3315, against 0.3523 and 0.3336 for MIT Small after its fourth epoch: 0.99% and 0.63% better, so MIT Big continues. It gained 0.14% and 0.36% over epoch 3 and is 0.81% and 0.88% behind the finished Anki Big.
- **Epoch 5 (January 1, 15:57):** 9 h 32 min at 22,903 reviews/s. LogLoss 0.3494 and 0.3320, 0.17% and 0.15% worse than epoch 4. Predictions are on average 2.0% and 1.2% too low. MIT Small (0.3530 and 0.3338) and MIT Tiny also scored slightly worse after their fifth epoch. MIT Big is 1.02% and 0.54% better than MIT Small, so it continues to epoch 10.
- **Undo:** create `gpu/STOP` in the experiment folder to stop after the current epoch.

### D-1230-05 - Next MIT model milestones: 20k, 50k and 100k users (You)

The campaign page's "Milestones: MIT models" had all three milestones reached (2,000, 7,000 and 10,000 users). Jonathan set the next ones at 20,000, 50,000 and 100,000 users.

- **Agent:** each keeps the 2,000 test users of milestones 2 and 3 (18,000 / 48,000 / 98,000 train). Review targets are users x the 10k dataset's mean, as before. No accuracy estimate: the 10k dataset has too few users to measure one.
- **Where:** `goals_block` in `scripts/publish_donations_page.py`. The MIT training dataset milestones are unchanged.
- **Undo:** revert the commit.

### D-1230-04 - Two Hugging Face datasets, private and public (You)

Jonathan created both in the `open-spaced-repetition` organization on 2026-12-30.

- **`anki-revlogs-private`:** the training data, visible to members of the organization only. Jonathan's reading of the app's promise: "Never shared outside that organization". It has no public licence, but an internal notice: training and evaluation only, no copying outside. First content: the frozen donations of December 26 that the MIT family trains on (10,281 campaign donors, review logs without names or text), with the donor splits.
- **`anki-revlogs-public`:** every upload whose donor consented to publication, under the MIT License, built with `scripts/dx_export.py` (new IDs, no dates).
- **Changes:** this replaces the earlier rule that training-only uploads never go to Hugging Face. They still never go to the public dataset (D-1202-02).
- **Automatic (asked by Jonathan the same day):** a scheduled task runs `scripts/push_datasets.py daily` at 04:30. New and changed donors go to the private dataset every day. A new public version goes out on Sundays if at least 50 more files have consent and every privacy check passes. The agent chose the times and limits. Guide: `docs/HF_DATASETS.md`.
- **Hourly since December 31 (asked by Jonathan):** the private dataset is now updated every hour instead of once a day, so its donor count stays level with the campaign page. A run with nothing new uploads nothing. The public version stays weekly.
- **First public version (December 30, 19:11):** `dx-a-20261230`, 1,903 donors, 172.4 million reviews, 67.6 million cards. All 2,211 source files have public consent, and the privacy scan found nothing. 15 donors with a rare history were left out.
- **Corrected public version (December 31, 00:42, asked by Jonathan):** `dx-a-20261231`, 1,918 donors, 174.0 million reviews, 68.1 million cards. It leaves out 69,559 reviews that also stand in the history of someone without public consent.
- **What those reviews are (checked afterwards):** about 45,300, in 29 collections, are real copies: same time and same card in the histories of two people. The data does not always show whose they were. The other 24,300 matched by accident, because some collections store times in whole seconds. From the next version, such times count only when the card is the same too.
- **First version deleted (December 31, asked by Jonathan):** `dx-a-20261230` and the public dataset's earlier history were permanently removed from Hugging Face, with the 5,526 stored files only they used (2.7 GB). Hugging Face showed 0 downloads. Checked without a login: 60 of 60 sampled old data files are refused, 150 of 150 sampled current files download. The old file list (totals and checksums, no reviews) still opens for someone who knows the full commit ID. The private dataset was not touched.
- **Undo:** delete the files from the private repo. A public release is permanent.

### D-1230-03 - Test the learning rate before MIT Big's epochs (Agent)

MIT Big's first epoch (SM249) crashed after 21 minutes and 29.5M reviews: a prediction became invalid, the GPU stopped and Windows reset the driver.

- **What was normal:** the last losses and gradients were calm and the saved weights valid.
- **What was not:** on the same donors in the same order, its training loss went from level with MIT Small's to 2%, 7% and 11% worse.
- **Decision:** do not resume. First train on the first 340 donors at 3.5e-4, 7e-4 and 1.75e-4 (about 25 minutes each), score the 300 stopping donors, and start epoch 1 again from zero at the best rate. The repeat at 7e-4 shows whether the crash comes back.
- **Result (14:58):** 7e-4 crashed at the same place, with all 1,988 recorded updates identical, so the cause is the training and not the GPU or its overclock. On the stopping donors, 1.75e-4 gave LogLoss 0.3997 (RWKV-Curve) and 0.3705 (RWKV-Instant), against 0.4028 and 0.3767 at 3.5e-4. Epoch 1 restarted from zero at 1.75e-4.
- **Not settled:** which operation produced the invalid value, and whether a rate between 1.75e-4 and 3.5e-4 is better over full epochs.
- **Evidence:** branch `sm234-read`, `artifacts/small-model/sm249/design.md`. The crashed attempt is kept.
- **Undo:** nothing to undo; about 20 minutes of training lost.

### D-1230-02 - MIT Small's RWKV-Instant is slightly behind Anki Small on donors (Agent)

SM248, donations only, no teacher: four epochs from MIT Small's epoch 10 with RWKV-Curve's loss off, then the long cooldown with 20% weight on the choice between Hard, Good and Easy. LogLoss change of RWKV-Instant, plus = MIT Small worse:

- **Against Anki Small's RWKV-Instant** (`sm242io`): 700 test donors +0.145% [0.110, 0.183]; 678 public users +0.816% [0.755, 0.878].
- **What the separate model brings** over MIT Small's two-head model: donors -0.361% [-0.390, -0.333]; public users -0.563% [-0.611, -0.519].
- **Decision:** keep it as MIT Small's RWKV-Instant. No export or release. Still to do: answer-time prediction, four-grade loss, due-count checks. MIT Big (SM249) goes first on the GPU.
- **Evidence:** branch `sm234-read`, `artifacts/small-model/sm248/readout.py`.
- **Undo:** nothing in Anki changed.

### D-1230-01 - Train MIT Big, and never teach the MIT family with an Anki model (You)

Jonathan turned down a 21-hour test that would have used today's Anki Big as teacher for MIT Small. Anki Big learned from the public dataset, for which we have no MIT licence, so an MIT model taught by it might not be MIT either.

- **Rule:** every model that trains, teaches or starts an MIT model must itself come from donations only. Anki models are used to compare, never to teach.
- **Decision:** start MIT Big (SM249): random start, no teacher, the same 8,526 donors as MIT Tiny and MIT Small, up to 5 constant epochs without a cooldown, 15 to 19 hours each. MIT Big may later teach MIT Small and MIT Tiny.
- **Check:** after each epoch, the 300 stopping donors. Training stops if MIT Big is not ahead of MIT Small by epoch 3.
- **Evidence:** branch `sm234-read`, `artifacts/small-model/sm249/design.md`.
- **Undo:** create `artifacts/small-model/sm249/gpu/STOP`; the finished epochs stay usable.
- **Status:** epoch 1 started on December 30 at 13:24. The speed test, with the longest history (3.5M reviews) included, ran at 24,000 reviews/s with 13.0 GB reserved: about 9 hours per epoch, not 15 to 19.

### D-1229-02 - Test whether tired or careless stretches can be detected (You)

Jonathan asked whether a model could notice that someone is suddenly tired or no longer trying, and agreed to a test on donated histories. 660 donors, 22.0M saved question-time predictions of today's Anki Small, CPU only, rules fixed before the results.

- **Detector:** 20 answers in a row in one session with far fewer recalled than predicted (z at most -3), split by the person's own usual pace; and 19 of 20 times the same passing button at 0.4 times the usual answer time.
- **No more common than chance:** 14,679 bad stretches against 18,759 when outcomes are drawn from the model's own predictions.
- **Failed cards later:** in fast bad stretches +0.99% recalled [-0.13, 2.17] against the person's other failed cards, in slow ones +0.03% [-0.86, 0.96]. Not established.
- **Passed cards after clicking through:** -0.35% [-0.56, -0.15]. Real, too small to act on.
- **Decision:** closed for scheduling and training. Together with the closed streak test (D-1223-09), the model already accounts for how a session is going.
- **Evidence:** branch `sm234-read`, `artifacts/small-model/slump/`.
- **Undo:** nothing changed.

### D-1229-01 - MIT Small is slightly behind Anki Small on donors (Agent)

SM247, donations only, no teacher: six constant epochs, then the two-epoch long cooldown. LogLoss change of the two-head model, plus = MIT Small worse:

- **Against Anki Small** (`sm118`): 700 test donors curve +0.078% [0.013, 0.142], instant +0.219% [0.178, 0.265]; 678 public users curve +1.050% [0.867, 1.273], instant +0.983% [0.906, 1.065].
- **Against MIT Tiny after its cooldown:** donors curve -0.106% [-0.143, -0.065], instant -0.191% [-0.211, -0.172]; public users -0.260% and -0.367%.
- **Not settled:** why MIT Small gains less over its Anki counterpart than MIT Tiny did. MIT Small's cooldown started after 6 epochs, MIT Tiny's after 15; Small's stopping rule ended it early. Untested.
- **Interruption:** the chain stopped at 06:09 between the two passes on a short Windows lock during a folder rename. Pass 1 was intact, pass 2 started at 06:15 from it. Renames now retry for two minutes.
- **Decision:** continue with MIT Small's RWKV-Instant model as designed (SM248). No export or release.
- **Evidence:** branch `sm234-read`, `artifacts/small-model/sm247/report.py small mit-small-e6-cool`.
- **Undo:** nothing in Anki changed. All checkpoints are kept in `mit-history/20261226`.

### D-1228-03 - MIT Tiny's RWKV-Instant is nearly level with Anki Tiny (Agent)

SM248, donations only, no teacher: four epochs from MIT Tiny's epoch 15 with RWKV-Curve's loss off, then the long cooldown with 20% weight on the choice between Hard, Good and Easy. LogLoss change of RWKV-Instant, plus = MIT Tiny worse:

- **As the app uses it** (0.74 RWKV-Instant model + 0.26 two-head model on the logit, MIT pair against Anki pair): 700 test donors +0.070% [0.038, 0.104]; 678 public users +0.773% [0.707, 0.837].
- **RWKV-Instant model alone** (against `sm243io`): donors +0.060% [0.028, 0.095]; public users +0.784% [0.718, 0.850].
- **What the separate model brings** over MIT Tiny's two-head model: donors -0.248% [-0.267, -0.229]; public users -0.391% [-0.427, -0.358].
- **The blend** adds 0.011% on donors and 0.035% on public users over the RWKV-Instant model alone. The 0.74 weight was chosen for the Anki pair and was not retuned.
- **Decision:** keep this model as MIT Tiny's RWKV-Instant and continue with MIT Small as planned. No export or release. Still to do: answer-time prediction, four-grade loss, due-count checks.
- **Evidence:** branch `sm234-read`, `artifacts/small-model/sm248/readout.py`.
- **Undo:** nothing in Anki changed. All epochs are kept in `mit-history/20261226`.

### D-1228-02 - MIT Small's long cooldown starts from epoch 6 (Agent)

SM247, MIT Small on donations only: constant-rate training stopped after epoch 10, four epochs without a new best. The rule written in `sm248/design.md` before the scores: start the cooldown from the last epoch, unless the best one is better with the whole 95% interval of the curve and instant mean below 0 on the 300 stopping donors.

- **Result:** epoch 6 against epoch 10, mean -0.159% [-0.285, -0.027] (curve -0.245% [-0.466, -0.011], instant -0.069% [-0.133, -0.001]). So epoch 6.
- **Check, not used for the choice:** 700 test donors, curve -0.313% [-0.431, -0.199], instant -0.048% [-0.089, -0.009]. 678 public users: level.
- **Kept as designed:** MIT Small's RWKV-Instant model (SM248) starts from the last epoch, 10, and gets four more constant epochs. The rule was not changed after seeing scores.
- **Against MIT Tiny,** best epochs before the cooldown, test donors: curve -0.122% [-0.211, -0.033], instant -0.139% [-0.171, -0.109].
- **Evidence:** branch `sm234-read`, `artifacts/small-model/sm247/history.jsonl`.
- **Undo:** before the cooldown starts, write another epoch in `sm248/gpu/small-start.txt`. All ten checkpoints are kept.

### D-1228-01 - MIT RWKV-Instant models for Tiny, then Small (You)

Jonathan: do MIT Tiny's own RWKV-Instant model and Small's too, one then the other, no hurry; the MIT family ideally ready in one to two weeks.

- **Recipe (SM248):** from the last constant epoch of the MIT two-head model, four constant epochs without RWKV-Curve's loss, then the two-epoch long cooldown with 20% weight on the choice between Hard, Good and Easy. Donations only, no teacher. Design committed before training.
- **GPU order (Agent):** MIT Small's constant epochs finish first, then MIT Tiny RWKV-Instant, MIT Small's long cooldown, MIT Small RWKV-Instant. About December 30, late evening.
- **Not decided:** whether the family includes MIT Big. It would need most of the first two weeks of January's GPU time.
- **Undo:** create `sm248/gpu/STOP` in the `sm234-read` branch's folder; every step resumes. No release or change in Anki.

### D-1227-03 - MIT Tiny matches Anki Tiny on donors (Agent)

SM247, MIT Tiny after 15 constant epochs and the two-epoch long cooldown (tag `mit-tiny-e15-cool`), against today's Anki Tiny two-head model (sm130th). LogLoss change, 95% paired user bootstrap; minus is better:

| Reviews | RWKV-Curve | RWKV-Instant |
| --- | --- | --- |
| 700 test donors | **-0.145%** [-0.206, -0.087] | +0.035% [+0.000, +0.073] |
| Their FSRS reviews | -0.189% [-0.245, -0.132] | -0.011% [-0.044, +0.022] |
| Their SM-2 reviews | +0.098% [-0.177, +0.377] | +0.293% [+0.158, +0.423] |
| 678 public users | +0.846% [+0.656, +1.096] | +0.804% [+0.730, +0.880] |

- **Cooldown gain over epoch 15, test donors:** curve -0.983%, instant -0.894%. The short run's one-epoch cooldown model is 0.85% and 0.89% behind this one.
- **Limits:** the app's Tiny RWKV-Instant is a blend of two models, better than the single model compared here. MIT Tiny has no RWKV-Instant-only model and no answer-time head yet. Only 22 test donors have recent reviews with RWKV on.
- **Next:** MIT Small continues with epoch 3 (up to 15), then its own long cooldown. No release, nothing in the app.
- **Kept:** checkpoint and per-user losses in the local MIT history folder; report in `sm247/gpu/report-tiny-e15-cool.json`.

### D-1227-02 - The long cooldown starts from epoch 15 (You)

Jonathan asked why not epoch 15. The rule was to start from the best epoch on the stopping donors (11), but 11 and 15 are level: mean 0.34204 and 0.34207. Single epochs swing by up to 0.5% while the learning rate is constant, so a tie should go to the epoch with more training. Epoch 15 has seen 11.8 billion reviews, 3.1 billion more. Launched on December 27 at 11:20: two epochs, 32,768-review stretches, no teacher, taking turns with MIT Small. The rule for MIT Small will be the same: the last epoch, unless an earlier one is clearly better.

### D-1227-01 - MIT Tiny levels off after about 10 epochs (Agent)

SM247, 15 constant epochs, 11.8 billion donated reviews. Mean of curve and instant LogLoss on the 300 stopping donors, [every epoch in history.jsonl](https://github.com/JSchoreels/anki-rwkv/blob/sm234-read/artifacts/small-model/sm247/history.jsonl):

| Epoch | 1 | 2 | 3 | 6 | 10 | 11 | 12 | 15 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mean | 0.35178 | 0.34512 | 0.34430 | 0.34255 | 0.34206 | **0.34204** | 0.34217 | 0.34207 |

- **Epoch 11 against epoch 3:** curve -0.614% [-0.888, -0.308], instant -0.704% [-0.809, -0.609].
- **Epoch 15 against epoch 11:** curve -0.138% [-0.378, +0.090], instant +0.166% [+0.051, +0.324]. No overall difference.
- **Next, waiting for Jonathan:** the release cooldown without a teacher, from epoch 11 (the best on the stopping donors, as the rules say). Two epochs on 32,768-review stretches, about 7 GPU hours. `cooldown.py` is ready; only the teacher differs from the release recipe.
- **MIT Small** continues with epoch 2. All 15 Tiny epochs will also be scored on the test donors and public users for the learning-curve record, not to choose an epoch.

### D-1226-07 - 15 epochs before any cooldown (You)

Jonathan: a cooldown is wasted if more epochs follow it, so train about 15 epochs first.

- **MIT Tiny** continues from epoch 3, the state before its short cooldown. The short-cooldown model stays as a reference only.
- **MIT Small** keeps the epoch that was running and skips the planned short cooldown.
- **After each epoch** the 300 stopping donors are scored. A size stops early only after four epochs without a new best.
- **Cooldown:** a separate decision once the epochs are done, planned as two epochs on long stretches of history.

### D-1226-06 - First MIT Tiny (Agent)

SM247, [rules committed before the split and the training](https://github.com/JSchoreels/anki-rwkv/blob/f33cb987/artifacts/small-model/sm247/design.md). Random start, no teacher, 8,526 campaign donors, three passes at a constant rate and one falling to 0: 3.14 billion reviews in 256 minutes, about 205,000 reviews/s. LogLoss against today's Anki Tiny two-head model (sm130th):

| Scored on | RWKV-Curve | RWKV-Instant |
| --- | --- | --- |
| 700 test donors | +0.711% [0.625, 0.800] | +0.933% [0.864, 1.008] |
| Their FSRS reviews | +0.632% [0.551, 0.717] | +0.857% [0.793, 0.927] |
| Their SM-2 reviews | +1.190% [0.857, 1.589] | +1.466% [1.265, 1.691] |
| 678 public users | +2.065% [1.761, 2.468] | +2.017% [1.891, 2.148] |

- **Expected 1 to 2% behind;** on donors it is closer than that.
- **Stopping donors after each pass** (mean of both heads): 0.35178, 0.34512, 0.34430. The last gain is all on RWKV-Instant; RWKV-Curve stopped improving at pass 2.
- **Not compared:** the app's blended RWKV-Instant for Tiny, which is better than sm130th alone. Only 22 test donors have recent reviews with RWKV on, too few for a firm split.
- **Next:** MIT Small with the same data and rules, started at 18:47.

### D-1226-05 - Donated data fits today's users better than public data (Agent)

SM246, answering D-1226-01. Instant LogLoss of Tiny trained from zero on donated reviews, against the same training on public reviews, mean of two seeds:

| Scored on | Change [95% interval] | Seed 2025, seed 2026 |
| --- | --- | --- |
| 528 random donors | -0.163% [-0.208, -0.118] | -0.165%, -0.161% |
| 678 public users | +0.573% [0.503, 0.644] | +0.561%, +0.586% |
| Donors, FSRS reviews | -0.280% [-0.322, -0.239] | -0.281%, -0.280% |
| Donors, SM-2 reviews | +0.075% [-0.051, 0.205] | +0.053%, +0.097% |
| Last 30 days, RWKV on (67 donors) | -0.413% [-0.515, -0.292] | -0.456%, -0.369% |
| Last 30 days, RWKV off | -0.251% [-0.329, -0.179] | -0.252%, -0.250% |

- **Rule:** a change within 0.10% would have been "about equal". Neither group is.
- **Deleted cards** explain part of the public loss: +1.241% on cards deleted since, +0.345% on cards that still exist. This split and the RWKV split were added after the first pair.
- **Limits:** RWKV on or off is the setting at the newest upload, not a record per review. Runs are short. Donors were drawn from those without shared reviews.
- **Consequence:** accuracy on public users alone understates what donated data brings to the app. MIT models are judged on both groups, with donors first.

### D-1226-04 - RWKV use can be read from existing uploads (Agent)

Jonathan asked for a way to recognise RWKV reviews without changing review-log entries and without new uploads.

- **Preset switch.** The fork writes its settings into each preset's `other` JSON (`jschoreels.rwkv`, `jschoreels.fsrs`). `revlog_only_rules.preset_other` drops both, although the rules document says the fork's preset fields are kept. The archived originals still hold them. Of 126 test donors that uploaded from the fork, 84 have RWKV-Instant on and 21 RWKV-Curve.
- **Per card.** RWKV-Curve stores its own S90 in `s` and leaves FSRS's state in `s_int` and `s_fast`. With the preset's FSRS-7 parameters, `s` can be recomputed. In RWKV-Curve presets, 75% of cards reviewed in the last 30 days do not match FSRS, against 11.5% in other presets. It only covers a card's last answer, and other causes exist, so it is a sign, not proof.
- **Still unknown:** when RWKV was switched on, and donors who upload through the FSRS Helper add-on, which clears these settings.
- **Proposed, waiting for Jonathan:** keep the two setting groups in the cleaning rules, and let the fork remember in the preset when RWKV was switched on or off.

### D-1226-03 - The MIT family comes first (You)

- **Names:** MIT Tiny, Small and Big are trained only on donations. Anki Tiny, Small and Big are trained on the public dataset. Mixed Tiny, Small and Big use both.
- **Anki Tiny:** sm243io is the default on Anki fork main since commit [f917e4c51](https://github.com/JSchoreels/anki/commit/f917e4c51), with its two known drawbacks in the release notes. 3,754 Python RWKV tests pass. No release.
- **MIT training starts,** Tiny first, then Small. Jonathan left the test-set size open: 2,000 donors now, or 700 now and 2,000 from later donors. Agent's choice: 700 test donors and 300 for choosing when to stop, now; donors who arrive later form a second, untouched test group.
- **No teacher at first.** A teacher must itself be MIT. In SM174 a teacher gained 0.24% (curve) and 0.27% (instant) at 8,000 users, so MIT Big is not needed to start.
- **Frozen copy:** 9,528 campaign donors, 1.02 billion reviews, December 26 at 11:05. Other sources are left out until their terms are confirmed.

### D-1226-02 - Small with nearby cards misses its calibration rule (Agent)

SM244, one seed, two passes, 723 users, against SM242-MIX (the same model without the input).

| Rule | Result | Pass |
| --- | --- | --- |
| Question time at least 0.05% lower | -0.0994% [-0.1156, -0.0842] | yes |
| Previous answer no higher | -0.1510% [-0.1712, -0.1321] | yes |
| Four-grade loss, grade given pass | -0.075%, -0.045% | yes |
| Calibration error at most 0.0005 higher | +0.0011 at question time, +0.0006 at the previous answer | **no** |
| Idle due counts | 255 users changed, 257 without the input | yes |

**The rule says close it, so it is closed.** The miss may be luck of the run: SM242's second seed has a calibration error of 0.00168 at question time, above this model's 0.00129, while the seed used as control has 0.00024. That was looked up after the result, so it does not change the verdict. It is a reason to ask Jonathan for a second seed (about 11 hours plus 1.8 hours of scoring), judged against SM242's second seed under the same rules. The app would also need a lookup of neighbouring cards, whose cost is not measured.

### D-1226-01 - Public against donated data, from zero (You)

Jonathan asked for a comparison based on training from scratch, with time until 18:00 or 21:00, scored on both old and new data, and split by scheduler where possible. SM246, [rules committed before any score](https://github.com/JSchoreels/anki-rwkv/blob/a58fa071/artifacts/small-model/sm246/design.md).

- **Training:** Tiny from a random start, no teacher and no session inputs, on SM196's matched sets: 2,500 public users or 2,500 donors, 99.6 million reviews per pass on each side, five passes, two seeds.
- **Scoring:** 678 public users and 624 donors with histories up to 200,000 reviews. None was used in these four trainings. 141 of 818 donors were dropped for sharing reviews with training data.
- **Scheduler:** the ease field separates SM-2 (1300 or more) from FSRS (100 to 1100): 18% and 76% of the donors' reviews. RWKV writes the same values as FSRS and the exports do not keep the RWKV switch, so RWKV reviews cannot be labelled.
- **Not covered:** a full-length MIT model. The question of preparing all donations for that is still open.

### D-1225-05 - Tiny passes its last two checks (Agent)

SM243-GAPS, about 180 GPU minutes, under [rules committed first](https://github.com/JSchoreels/anki-rwkv/blob/c517aa8f/artifacts/small-model/sm243/design-gaps.md). The new pair (sm243io at 0.74 with sm130th) against today's (sm130io at 0.69 with sm130th), Instant LogLoss:

- **Previous answer, 723 users:** -0.1150% [-0.1268, -0.1040].
- **Question time, 761 other users:** -0.1158% [-0.1258, -0.1064]. Calibration error +0.0001, limit 0.0005.

**Still open.** The answer-time head misses its own limit (+0.108%, limit 0.1%, interval including 0), so the switch to Tiny as a default waits for Jonathan, who was asked on December 25. The fork change is written and tested (`sm245/tiny_switch.py`). The nearby-cards run (SM244) resumed at 23:22.

### D-1225-04 - The new Small is on Anki fork main (Agent)

Pushed under D-1225-03 as [fork commit 11c6c9e7c](https://github.com/JSchoreels/anki/commit/11c6c9e7c), after merging the changes that reached main during the day.

- **Tests on the merged code:** 523 Rust RWKV tests pass in each feature set, and 3,752 Python RWKV tests pass on Windows. Not tested on macOS.
- **Answer-time head for Small:** +0.055% [-0.032, +0.181] against sm113's, inside the 0.1% limit. Grades unchanged bit for bit.
- **Due-count stability,** the check added to the fork the same day: the first two histories suggested larger moves after one answer, so 20 more donated histories were run. Over all 22, waiting moves nothing. After one answer, mean recall moves 0.6 points more [-0.1, +1.5] and due cards 0.6% of cards less [-2.7, +1.5]. The one-answer limit was set on one collection and is exceeded on 6 of 22 histories by sm113 and 7 by sm242io.

**Tiny (sm243io) is bundled but not selected.** Its head is +0.108% [-0.031, +0.214] against sm130io's, over the limit set beforehand, and SM243-GAPS is still running. After ten answers it also moves due cards by 1.5% of cards more [0.3, 2.9] than sm130io. Jonathan decides whether to accept these. To undo Small, set `RWKV_SMALL_INSTANT_MODEL` back to `sm113`.

### D-1225-03 - Push the new Small and Tiny to Anki fork main (You)

Jonathan: "push those new models to main". In the Anki fork, `sm242io` (SM242) replaces `sm113` as Small's Instant model and `sm243io` (SM243) replaces `sm130io` for Tiny, blended with `sm130th` at 0.74. The two-head models, and so RWKV-Curve, stay as they are. Big is unchanged.

**How.** Both are the first seeds, converted to 92 inputs by removing the masked session columns, which are all zero. Export parity is within 1.5e-6. Each gets a new answer-time head on the GPU, about 65 minutes. The nearby-cards run (SM244) pauses after its first pass to make room, then resumes. [Requirements before a push](https://github.com/JSchoreels/anki-rwkv/blob/409e8708/artifacts/small-model/sm245/design.md).

**Order.** Small becomes the default once its head and the Rust tests pass. Tiny follows when its two remaining checks also pass (previous answer, larger user set). The approval covers the push to fork main, not a release, tag or Hugging Face upload. To undo, point the two sizes back to `sm113` and `sm130io`, which stay bundled.

### D-1225-02 - The new Tiny pair is confirmed (Agent)

The second seed (SM243-MIXB) passed its [rules](https://github.com/JSchoreels/anki-rwkv/blob/e1de4c9f/artifacts/small-model/sm243/design-confirm.md) alone, with 297 GPU minutes of training and 73 of scoring.

- **As the app blends it:** SM243 with the two-head model (SM130th) against today's pair (SM130io, SM130th), question time, 723 users: -0.1193% [-0.1303, -0.1090]. The first seed gave -0.1232%. Calibration error 0.0008 against 0.0013. The chosen weight is 0.73 to 0.75 against today's 0.69.
- **On its own against SM239-NONE:** -0.1365% at question time and -0.1238% at the previous answer. Four-grade loss +0.14%, grade given pass +0.43%. The calibration miss of the first seed did not repeat.

**Before an export,** two gaps remain: today's pair at the previous answer, which sets the due queue, and a larger user set. Both need scoring only, about 3 GPU hours, after the nearby-cards run (SM244) that started at 12:42. No app change or release.

### D-1225-01 - Small without session inputs is confirmed (Agent)

The second seed (SM242-MIXB) passed every [rule](https://github.com/JSchoreels/anki-rwkv/blob/edaa96ac/artifacts/small-model/sm242/design-confirm.md) alone, on 723 reused users at the six-bit state. It used 669 GPU minutes of training and 92 of scoring.

| Instant LogLoss against the Small in the app (SM113) | First seed | Second seed |
|---|---|---|
| Question time, 723 users | -0.1516% [-0.1665, -0.1375] | -0.1448% [-0.1595, -0.1308] |
| Previous answer, 723 users | -0.1042% [-0.1156, -0.0933] | -0.1015% [-0.1119, -0.0916] |
| Question time, 761 other users | -0.1406% [-0.1532, -0.1290] | not run |

Against the matched control the second seed gains 0.0990% and 0.0958%, with four-grade loss +0.12% and grade given pass +0.35%. Average bias varies by seed (about 0, then -0.0017, against -0.0015 for SM113), so the better calibration seen with the first seed was partly chance. Calibration is level with the app's model.

This is a confirmed go for week 52 under the stopping rule (D-1207-01). The first seed stays the export candidate, because it is the one tested on both user sets. Before any app use it needs an export, an answer-time head and app parity and speed checks. Jonathan has not approved those yet. Tiny's second seed is training.

### D-1224-03 - Confirm the new Small and Tiny with second seeds (Agent)

- **Small (SM242), decisive set, 761 users, question time:** -0.1406% [-0.1532, -0.1290] against the Small in the app (SM113) and -0.1060% [-0.1157, -0.0968] against its control. Passes the [rules written first](https://github.com/JSchoreels/anki-rwkv/blob/edaa96ac/artifacts/small-model/sm242/design-confirm.md). Its second seed (SM242-MIXB) started at 17:50.
- **Tiny as the app blends it (SM243-PAIR), 723 users:** -0.1232% [-0.1350, -0.1121] against today's pair, calibration error 0.00125 against 0.00134. Passes its [rules](https://github.com/JSchoreels/anki-rwkv/blob/4f2bdebe/artifacts/small-model/sm243/design-pair.md). One integrity check was loosened before any blended score was read: exact per-user agreement with older scores failed only by rounding, 0.00004% in total.

**Chained next:** Tiny's second seed (SM243-MIXB, about 6 GPU hours with scoring), then Small with nearby cards (SM244, about 13) against SM242. Expected end around 02:00 on 26 December. No export, app change or release. To undo, add the STOP file or stop at a snapshot.

### D-1224-02 - Test Tiny as the pair the app uses (Agent)

SM243 (Tiny without session inputs, 20% grade weight) used 296 GPU minutes of training and 71 of scoring, under [rules committed before training](https://github.com/JSchoreels/anki-rwkv/blob/c5652b95/artifacts/small-model/sm243/design.md), on 723 reused users at the eight-bit state.

- **Accuracy passes.** Against SM239-NONE: -0.1433% [-0.1581, -0.1293] at question time and -0.1363% [-0.1496, -0.1236] at the previous answer. Against the app's Tiny Instant model (SM130io): -0.1469% [-0.1621, -0.1324] at question time.
- **Calibration fails.** Pooled ten-bin error rises by 0.00064 and 0.00066, limit 0.0005. Low predictions are up to 1 percentage point too high. The benchmark's per-user RMSE(bins) improves by 1.2% against the control and 2.1% against SM130io.
- **Grades pass:** +0.13% and +0.42%.

The verdict stays a fail, since the limit was set before scoring. The app never uses this model alone for Tiny. It blends SM130io with the two-head model (SM130th) at weight 0.69. So the useful next test is that blend with SM243 in place of SM130io, against today's blend, with its own rules written first. No second seed, export or release until then.

### D-1224-01 - Confirm Small without session inputs (Agent)

SM242 passed every [rule committed before training](https://github.com/JSchoreels/anki-rwkv/blob/67e9f2f9/artifacts/small-model/sm242/design.md): 669.5 GPU minutes of training and 92 of scoring, on 723 reused users at the six-bit state.

- **Against the Small in the app (SM113):** Instant LogLoss -0.1516% [-0.1665, -0.1375] at question time and -0.1042% [-0.1156, -0.0933] at the previous answer, which sets the due queue.
- **Against its matched control (SM238-NONE):** -0.1058% [-0.1152, -0.0968] and -0.0985% [-0.1080, -0.0895].
- **Safeguards:** four-grade loss +0.12%, grade given pass +0.37%. Bias and calibration error fall at both times, also against SM113. Idle due-count changes are level with the control.

It has the same size and architecture as today's Small and uses no session input, so it does not have the problem that withdrew build 125. That makes it a candidate to replace SM113 directly.

**Next.** The decisive set (761 users), then a second seed (about 11.4 GPU hours plus scoring), chained behind Tiny (SM243). The nearby-cards test (SM244) moves after that and uses SM242 as its control. An export, a new answer-time head and any app change need their own checks and Jonathan's approval. To undo, stop the chain.

### D-1223-09 - Plan the next 72 hours (Agent)

Jonathan asked for accuracy work for the next 72 hours, and suggested that sudden good or bad stretches announce a shift in performance.

**Streaks, closed.** On 30.5M saved question-time predictions of Small without session inputs (SM238-NONE, 723 users), the model's own errors over its last 5, 20, 100 and 500 answers improve LogLoss by 0.0011% [0.0004, 0.0017] on held-out users. The model already tracks them.

**Nearby cards, open.** Of 20 other signals only one helped: recent errors on cards created next to this one. A linear correction gains 0.0265% [0.0201, 0.0338], nearly all from the last hour. It changes only after an answer, so it does not move due counts while idle. [Rules and code](https://github.com/JSchoreels/anki-rwkv/tree/sm234-read/artifacts/small-model/streaks).

**Order.** Small (SM242), then Tiny (SM243), both chained. Next a second seed for whichever passes, a trained nearby-cards input on Small, and Big at 20% grade weight. The last two still need code and CPU parity checks. Each keeps its own rules and cap. Reorder on results. No export or release.

### D-1223-08 - Test the 20% grade weight without session inputs (Agent)

SM238-NONE is already a matched Small without session inputs. Against the Small in the app (SM113), at the six-bit state on 723 reused users, it is -0.0459% [-0.0578, -0.0347] at question time and -0.0057% [-0.0141, +0.0024] at the previous answer. The confirmed grade weight (D-1223-03) has not been tried on it.

[SM242](https://github.com/JSchoreels/anki-rwkv/blob/67e9f2f9/artifacts/small-model/sm242/design.md) changes only the grade weight, about 690 GPU minutes, cap 840. [SM243](https://github.com/JSchoreels/anki-rwkv/blob/c5652b95/artifacts/small-model/sm243/design.md) does the same for Tiny against SM239-NONE, about 300, cap 380. Rules were committed before training. The control has more bias than SM113 at the previous answer (0.0022 against 0.0010), to review before any export. To undo, stop the runs at a snapshot.

### D-1223-07 - Set session inputs aside (You)

Jonathan: "I would put aside session input for now". This drops the separate queue model proposed in D-1223-04 and the planned session-input tests on Big and Tiny. The confirmed session-input Small recipe (SM234) stays on record. The app keeps today's models. Reverse if Jonathan reopens session inputs.

### D-1223-06 - Close Tiny with grade weight kept in its last pass (Agent)

SM233-EXTRA used 23.4 GPU minutes on the reused 732 set (723 users), against the saved SM226 extra pass at zero grade weight.

- **Reference state:** Instant LogLoss +0.0040% [+0.0011, +0.0069], grade given pass -0.2813% [-0.3081, -0.2574].
- **Tiny's eight-bit state (T24):** Instant LogLoss +0.0021% [-0.0010, +0.0053], grade given pass -0.2776% [-0.3041, -0.2541].

The registered rule asked for better grades with no increase in Instant loss, at both formats. The grade part passes and the recall part fails by a very small amount, so the arm is closed as written. The current recipe, a last pass on recall alone, stays. Jonathan could still prefer this version if button predictions matter more than 0.004% of recall. No model changes. All trained arms now have a score.

### D-1223-05 - Score Tiny with grade weight kept in its last pass (Agent)

This arm (SM233-EXTRA) finished training on 17 December and was the last trained arm without a score. D-1217-10 held it for lack of proof that both arms saw the same labels. Its saved result and the control's (SM226, extra pass) agree on starting weights, code, wrapper, seed, 5,500 visits, 2,750 updates, 222,996,818 reviews and 186,745,172 labels. The recorded settings differ only in the grade weight, 0.2 against 0. That lifts the hold, as in D-1222-15.

Scoring uses the reused 732 set at two state formats, about 28 GPU minutes, cap 45, under [rules committed first](https://github.com/JSchoreels/anki-rwkv/blob/4bed156f/artifacts/small-model/sm234-read/design-extra.md). A pass sets the recipe for the next Tiny extra pass. It earns no stopping-rule credit, export or release. To undo, stop the scorer.

### D-1223-04 - Propose the separate queue model for Small (Agent)

The [release-build test (DUE-RELEASE)](https://github.com/JSchoreels/anki-rwkv/tree/sm234-read/artifacts/native-scheduling/due-release) measured the fix favored in D-1217-12. Prior Small Instant (SM113) chooses and orders due cards at the last answer. The session-input pair (SM195, SM205) predicts the card on screen. The test used 2,000 invented cards and 13,044 reviews on the build 126 source, CPU only, within D-1217-06.

- **Speed, against today's pair (SM118, SM113).** One answer plus a queue refresh took 136.9 ms versus 137.0 on one thread, and 18.5 versus 18.3 on all threads. The third state adds 0.18 to 0.19 ms per answer. The committed limits were 1.25 times and 5 ms.
- **Recovery.** Restoring a state and undoing an answer reproduced every queue score bit for bit at four checkpoints.
- **Price.** Saved state grows by 49%. A full history replay takes 1.49 times as long on one thread and 1.63 times on all threads.

The speed rules pass. The larger state and longer replay are a real trade-off, and an app version goes beyond the synthetic scope, so both wait for Jonathan. Proposed next step: build it on a fork branch, off by default, and check the desktop reviewer and deck browser. Open: phones, real timers, sync, achieved retention, and the same design for Tiny and Big. No app change or release.

### D-1223-03 - Confirm the 20% grade weight for Small (Agent)

The [second seed (SM234-MIXB)](https://github.com/JSchoreels/anki-rwkv/tree/sm234-read/artifacts/small-model/sm234-read) passed every [rule committed before training](https://github.com/JSchoreels/anki-rwkv/blob/6270d0f9/artifacts/small-model/sm234-read/design-seed.md) on its own. It used 669 GPU minutes of training and 145 of scoring.

- **Question time, vs the matched full-weight control (SM234-STOCK).** Instant LogLoss fell 0.1127% [0.1020, 0.1238] at the reference state and 0.1154% [0.1043, 0.1275] at the six-bit state on the standard 732 set (723 users), and 0.1134% [0.1042, 0.1233] on the decisive set (761 users). Against session-input Small (SM205) the falls were 0.1091%, 0.1134% and 0.1130%.
- **Grades.** Four-grade loss rose 0.13% and grade given pass at most 0.41%, inside the 0.5% and 1% limits.
- **Previous answer.** LogLoss fell 0.0899% [0.0790, 0.1010] against SM205. Bias and calibration error rose by about 0.0001, limit 0.001.
- **Seeds.** The two seeds differ by at most 0.002%, within noise.

The recipe costs nothing in size or speed. It replaces full grade weight for the next session-input Small and counts as this week's go for the stopping rule (D-1207-01). Both user sets are reused for model selection.

Prior Small (SM113) is still better at the previous answer, by 0.1428% [0.0825, 0.2224]. The session-input family stays off in the app until due counts stop moving while idle (D-1217-12). That fix is the next item, on CPU. To undo, train the next Small at full grade weight. No export, activation or release.

### D-1223-02 - Train a second seed of Small at 20% grade weight (Agent)

The first seed (SM234-MIX) passed both [follow-up checks](https://github.com/JSchoreels/anki-rwkv/tree/sm234-read/artifacts/small-model/sm234-read), 134 GPU minutes. On the decisive set (761 users) Instant LogLoss fell 0.1116% [0.1023, 0.1214] against the matched control, with four-grade loss +0.13% and grade given pass +0.40%. At the previous answer it fell 0.1046% [0.0925, 0.1174] against session-input Small (SM205), with bias and calibration error no worse.

It stays 0.1280% [0.0703, 0.2049] behind prior Small (SM113) at the previous answer, and due counts still move while idle for 526 of 723 users. So prior Small should still set the due queue (D-1217-12). This recipe alone does not make the session-input family safe to turn on.

One confirmation run (SM234-MIXB) changes only the training seed, 2026 to 2025: about 11.3 GPU hours, cap 14, under the [committed rules](https://github.com/JSchoreels/anki-rwkv/blob/6270d0f9/artifacts/small-model/sm234-read/design-seed.md). It follows a measured result, so it is not reserve filler (D-1221-06). To undo, stop the run at a snapshot. No export, activation or release.

### D-1223-01 - Confirm Small at 20% grade weight, park Tiny at 10% (Agent)

The [grade-weight read-out](https://github.com/JSchoreels/anki-rwkv/tree/sm234-read/artifacts/small-model/sm234-read) used 99.2 GPU minutes on the reused standard 732 set (723 users).

**Small.** At 20% grade weight (SM234-MIX) question-time Instant LogLoss fell 0.1114% [0.0984, 0.1243] at the reference state and 0.1171% [0.1038, 0.1308] at the six-bit state against the matched full-weight control (SM234-STOCK), 97.5% intervals. Four-grade loss rose 0.13% and grade given pass 0.39%, inside the 0.5% and 1% limits. RMSE(bins) improved. The 50% arm (SM234-MID) gained less, 0.0731% and 0.0783%.

**Tiny.** At 10% (SM235) loss fell 0.0253% [0.0199, 0.0314] against 20% (SM226) before the extra pass, but only ties 20% after its extra pass (-0.0159% per review, +0.0051% per user), with grade given pass already 0.77% above full weight. Parked.

**Next.** Score Small at 20% and its control on the decisive set, then Small at 20% at the previous answer against session-input Small (SM205) and prior Small (SM113), about 130 GPU minutes. One seed so far, on reused users: no exploration credit, export or release yet. A second seed (about 11 GPU hours) is the confirmation step if both checks hold.

### D-1222-15 - Score the trained grade-weight arms (Agent)

Lifts the evidence hold of D-1222-13 for Small grade weighting (SM234) and Tiny at 10% (SM235). The three Small protocols are identical except for the grade weight, study name and output paths. Tiny at 10% matches the filtered Tiny arms (SM226) the same way. All 22,006 updates of each pass have the same user, offset, reviews, seed, label counts and learning rate in every arm, so the same code saw the same labels. Under [measurement first](#d-1221-06---measure-trained-arms-first-you), score the four pass-two models on the reused standard 732 set. The [design](https://github.com/JSchoreels/anki-rwkv/blob/2e36b443/artifacts/small-model/sm234-read/design.md) keeps the 17 December gates. The scorer first reproduced three saved Small (SM205) users exactly. About 100 GPU minutes, cap 180. Scoring only, no training, activation or release. To undo, create `STOP` in the run folder.

### D-1222-14 - Claude runs the factory until Codex has quota again (You)

Jonathan asked Claude to take the factory back on 22 December. Codex's documented `PAUSE` marker holds its dispatcher and alerts, and no process was stopped. Claude is the only operator until Jonathan hands control back. D-1221-06 stays in force. Releases, merges, uploads and public replies still need Jonathan.

### D-1222-13 - Review priorities after Tiny history (Agent)

After the [Tiny verdict](../session-selector/TINY-RESULT.md) at `49593f3e`, a fresh review ranked [two secondary controls and the grade comparisons](../session-selector/HANDOFF.md#priorities-after-tiny-history). Both full-input reference hashes match the training launcher. The available pass receipts record optimizer state, order and counts without ordered training masks and grades. Neither a reference digest nor evaluation labels can prove matching training events. No queued work was displaced. Keep the reserve advisory under D-1221-06. Reopen only on new independent evidence, then verify matched exposure, precision, calibration and a costed protocol before scoring.

### D-1222-12 - Close Tiny history screening (Agent)

Under D-1221-06 and D-1222-11, [Tiny history versus no sessions](../session-selector/TINY-RESULT.md) finished on 723 reused public histories. The live LogLoss gain of 0.0321% missed 0.05%. Both grade checks passed and previous-answer loss improved by 0.0079%, but absolute bias and calibration error increased at all three clocks. At the 30-minute reset, 387 of 723 fixed pools changed counts at 82% versus zero with the control. Retain the current models. No independent validation, exploration credit, promotion or release. Reconsider only with new approved evidence.

### D-1222-11 - Admit Tiny history scoring (Agent)

Under [measurement first](#d-1221-06---measure-trained-arms-first-you), the [fixed-position and direct-layer checks](../session-selector/HANDOFF.md#tiny-interleaved-path-sm239-interleave) passed. Two earlier stops remain recorded. An independent packet review verified both trained endpoints, the exact roster, masks, true updates and both clocks. Admit the [costed comparison](../session-selector/TINY-COST.md) once. Tiny history (SM239-HISTORY) versus no sessions (SM239-NONE) comes first. The next candidates remain Small grade evidence (SM234), then Tiny grade evidence (SM235), proposed at 30 CPU minutes each subject to separate review of individual labels, masks and exposure. Nothing queued displaced.

The estimate is based on historical eight-bit Tiny dump times. This workflow has no measured device runtime yet. Require exclusive GPU and CPU-heavy claims, 210 minutes estimated and 300 minutes maximum for both arms together. Allow 45 CPU minutes for a verified reduction after release. Withdraw before dispatch by removing the binding. Preserve any stop, with no automatic retry. No independent validation, expansion, new training, promotion or release.

### D-1222-10 - Check Tiny layer calls (Agent)

After the [observer stop](#d-1222-09---hold-the-tiny-driver-agent), a fresh design review confirmed the pinned model calls each layer directly. Rank the distinct Tiny interleaved check (SM239-INTERLEAVE) first. Small grade weighting (SM234) and Tiny grade weighting (SM235) remain second and third under the [earlier limits](../session-selector/HANDOFF.md#priorities-after-the-small-gap-result). No displacement. Allow one CPU-heavy ticket of five minutes within the 25-minute driver and 90-minute overall ceilings, 275 seconds for the worker. Require six ordered calls with finite outputs and carries on each forward. Preserve exact checks on answered rows and repeated live heads, mask perturbations and the mock prediction checks on both clocks. Preserve both stops. Halt on any discrepancy. Success permits a separate timing and admission review only. No device binding or accuracy verdict.

### D-1222-09 - Hold the Tiny driver (Agent)

The [fixed-position components](../session-selector/HANDOFF.md#tiny-fixed-position-check-sm239-fixed) passed all 204 writes. The [full-driver attempt](../session-selector/HANDOFF.md#tiny-driver-stop-sm239-driver) stopped on the first invented forward pass. The interleaved model invokes individual blocks directly. The old outer hooks cannot establish layer output counts, and the combined assertion cannot establish finite heads. Keep the failed attempt. Reopen only after verifying the interleaved schedule, reviewing an observer at the actual calls and preserving all earlier controls within the CPU budget. No GPU admission or automatic retry.

### D-1222-08 - Check Tiny fixed positions (Agent)

The [control diagnosis](../session-selector/HANDOFF.md#tiny-control-placement-diagnosis-sm239-shift-cause) isolates position sensitivity in the tested CPU path. A fresh design review ranked Tiny fixed positions (SM239-FIXED) first, with Small grade weighting (SM234) and Tiny grade weighting (SM235) unchanged behind it. Nothing queued displaced. Assign one five-minute CPU diagnostic from the remaining input allowance, within the original 90 minutes.

Fix the positions of all 17 answers, five probes and two padding rows. In both trained Tiny arms, check actual probe changes, predecessor selection from normalized tensors before gathering, cold reads, ranks, shift rounding and exact answered outputs for both streams. Independently replay each layer from zero using only its 17 answered recurrence inputs, verifying every floating output, encoded matrix and factor. Preserve the earlier failure. Stop on any mismatch, missing evidence or timeout. This tests CPU components only. Driver and GPU stay blocked pending separate review.

### D-1222-07 - Isolate Tiny control shift changes (Agent)

After the [Tiny stop](#d-1222-06---hold-tiny-scoring-on-shift-mismatch-agent), a fresh ranking puts control card diagnosis (SM239-SHIFT-CAUSE) first within the original 90 CPU minutes. Reserve five minutes from the input allowance saved by reusing the verified manifest. The graph's ten minutes includes review. Hold 24 rows and 17 writes constant. Compare moved rows with neutral skipped inputs, then vary skipped values at fixed positions. Trace both shift roles, their sources and all encoded states and factors. Stop on failure to reproduce or changed pins. Retain the original failed receipt and require separate review before any parity claim. No new eligibility for the paired driver or GPU. Small grade weighting (SM234) and Tiny grade weighting (SM235) remain second and third under the [same limits](../session-selector/HANDOFF.md#priorities-after-the-small-gap-result). No other job displaced.

### D-1222-06 - Hold Tiny scoring on shift mismatch (Agent)

The [Tiny state check](../session-selector/HANDOFF.md#tiny-state-stop-sm239-state) matched both trained endpoints and the input manifest. Inserting read-only probes changed at least one shift tensor on answered rows in the control card stream. Exact equality is required. No runtime or accuracy conclusion. Do not retry the stopped ticket, relax thresholds, or proceed to the paired driver or device. A separate bounded diagnosis must distinguish moving answer rows within a batch from writes on skipped rows. Resume only under reviewed evidence explaining the discrepancy and a verified parity route within the original CPU ceiling.

### D-1222-05 - Prepare Tiny history measurement (Agent)

Following the [Small verdict](#d-1222-04---close-the-small-gap-screen-agent), the fresh ranking puts [Tiny history versus control](../session-selector/TINY.md) first under measurement first (D-1221-06). The 28-day GPU shares at review were 88.32% accuracy, 6.32% size, 0.69% speed and 4.67% delivery. Closing trained comparisons takes priority over new work to meet a quota. No pending job displaced. Reuse only the authenticated 723-history input manifest with identical masks. Verify the trained Tiny encoder, both independent state streams and the full driver separately. Stop before GPU work until Tiny timing is costed and the comparison admitted. Retire this preparation if the endpoints or inputs disagree and retain the evidence. The [ranked alternatives](../session-selector/HANDOFF.md#priorities-after-the-small-gap-result) require their own admission.

### D-1222-04 - Close the Small gap screen (Agent)

The [paired results](../session-selector/GAP-RESULT.md) on 723 reused histories show that Small gap alone (SM238-GAP) beat no session (SM238-NONE) at question time by 0.6739% (97.5% interval 0.5835–0.7698% improvement). Previous-answer loss increased by 0.2821% (0.2267–0.3558%). Idle counts changed in 537 versus 257 pools at 82%. Small combined (SM238-BOTH) also worsened previous-answer accuracy versus history (SM238-HISTORY). Adding history to gap missed the live gain requirement. Grade costs passed. No promotion, release, exploration credit or automatic follow-up. Reopen only on a documented evidence correction or separately admitted comparison. Reassess remaining trained arms under [measurement first](#d-1221-06---measure-trained-arms-first-you).

### D-1222-03 - Admit the two Small gap arms (Agent)

Under [measurement first](#d-1221-06---measure-trained-arms-first-you) and the [costed comparison](../session-selector/GAP.md), admit one exclusive timed evaluation of gap alone (SM238-GAP) and gap with history (SM238-BOTH). The [input and CPU checks](../session-selector/HANDOFF.md#small-gap-admission-sm238-gap-admit) passed. Keep the 723 reused public histories, matched six-bit state, preset mask, true updates and frozen losses, grade, calibration and ranking checks. Compare with the saved no-session and history controls. No rescoring controls, tuning, new users or training.

The previous pair took 177.05 GPU minutes. Estimate 210 minutes in one GPU and CPU-heavy slot with a 300-minute total cap. Allow up to 45 CPU minutes for verified readout after release. Withdraw before dispatch by removing the binding. Stop and retain evidence on drift, missing coverage, nonfinite output, expiry or timeout. No automatic retry. These secondary comparisons cannot confer independent validation, exploration credit, promotion or release.

### D-1222-02 - Close Tiny lapse memory and prepare the Small gap comparison (Agent)

The [Tiny lapse result](../sm240/RESULT.md) passed all evidence checks. None of the three additions qualified on 128 held-out training histories. Close this pilot. No larger models, new data, training, promotion or release.

Under [measurement first](#d-1221-06---measure-trained-arms-first-you), the fresh ranking puts [Small gap and combined](../session-selector/GAP.md) first. The history result left the gap effects unresolved. The original controls can be reused without scoring them again. The Tiny lapse result changes no queued comparison. Next are Tiny history after eight-bit state and shift checks, then grade weighting after matched exposure and denominator checks. Over four weeks, accuracy used 88.3% of GPU time, size 6.4%, speed 0.7% and delivery 4.7% at review. The paired screen answers an open scheduling question using existing trained arms. Leave the advisory reserve short rather than starting new fits.

Authorize input preparation and admission review only, 90 CPU minutes including the 60-minute input check. Preserve all [first-screen limits](../session-selector/SCREEN.md). The two remaining arms together would need one timed ticket estimated at 210 GPU minutes with a 300-minute cap and 45 CPU minutes for reduction. Leave it unbound pending complete preflight and separate admission. To withdraw, keep the packet unbound and stop preparation. Preserve all receipts.

### D-1222-01 - Close the first Small comparison (Agent)

The [paired Small result](../session-selector/RESULT.md) on 723 reused histories fails the live gain and calibration requirements. Previous-answer accuracy improved slightly but 401 of 723 history pools changed due count at the 30-minute reset at 82%. No exploration credit, promotion, release or change of defaults. Retain all training and scoring evidence including the first CPU reader stop.

Following the [measurement decision](#d-1221-06---measure-trained-arms-first-you), the first verified scores now allow [Tiny lapse memory](../sm240/HANDOFF.md) to proceed. Preserve its four arms, original approval scope, split, source, expiry, 65-minute estimate and 120-minute cap. Bind the permit to the added readout prerequisite. Remove the dispatch binding before launch to withdraw it. After launch preserve any stop. The separate Tiny history weight check remains CPU-only. No further scoring follows automatically.

### D-1221-07 - Admit the paired Small screen (Agent)

Under the [measurement decision (D-1221-06)](#d-1221-06---measure-trained-arms-first-you), the [paired Small input check (003038-sm238inputs)](../session-selector/HANDOFF.md#paired-small-scorer-inputs-sm238-preflight) passed all 723 histories in 44 minutes 19 seconds. Both trained masters loaded with the exact training masks. The CPU dry run checked control flow with invented predictions. No measured model comparison yet.

Admit the [two-clock screen (SM238-SCORE)](../session-selector/SCREEN.md) after the active GPU job and applicable quiet windows. Reserve one exclusive timed slot, 210 estimated GPU minutes and 300 maximum for both arms together. Use the same frozen inputs and historical six-bit convention. Stop at any changed identity, coverage error, nonfinite score, drift or timeout. Remove the dispatch binding before start to withdraw the permit. No automatic retry. Retain the separate Tiny lapse gate and existing quality limits. This is reused-cohort model selection only.

### D-1221-06 - Measure trained arms first (You)

Jonathan approved reusing the 723 public histories from the matched six-bit screen (SM231) for model selection at question time and the previous answer. This replaces the unused-development requirement for this screen only. The existing split accounts for all 10,000 histories. Ten completed arms have consumed 89.87 GPU hours without matched scores. Report cohort reuse prominently. No independent validation claim, sealed test, release, private input or relaxation of grade, quality or exploration limits.

Finish Tiny history (SM239-HISTORY) undisturbed. First compare [Small position and recent lapses against no sessions (SM238-SCREEN)](../session-selector/SCREEN.md). Require a costed protocol and verified preflight before each dispatch. Later contrasts need their own matched controls and costs. Preserve the original Tiny lapse study (SM240) but withhold its dispatch until the first verified Small readout. Recheck expiry and identity before restoring its permit.

This updates reserve ownership (D-1219-02) and the original floor (D-1217-08). Prioritize measurement over new training. Aim for 24 hours of eligible GPU work. A smaller reserve and idle GPU are acceptable when no useful work qualifies. Continue productive preparation. Treat capacity reminders as planning information. Never manufacture work to fill a quota. Reversing this order or restoring a mandatory floor requires Jonathan’s decision.

### D-1221-05 - Preserve the Tiny preset mask (Agent)

The [Tiny control (SM239-NONE)](../FACTORY_SESSION_RESERVE.md#operator-handoff) completed both training passes in 299.0 of 380 GPU minutes. The [checkpoint check (SM239-CONTROL-MASK)](../session-selector/HANDOFF.md#tiny-control-projection-weights-sm239-control-mask) confirmed all six session inputs had zero weights. Each checkpoint retained 128 nonzero preset weights. Preserve the preset mask at inference. Reopen unmasked export only after verified equivalence.

The dispatcher started Tiny with position and recent lapses (SM239-HISTORY, 003031-sm239) under D-1219-02. Allow 296 estimated GPU minutes, 380 maximum. Reuse the control checks when reviewing the pair. Keep scoring on hold for independent mappings, exposure evidence and eligible histories. No live behavior or release changes. Tiny lapse memory retains the sole unstarted permit, 65 minutes estimated and 120 maximum.

**Post-training review.** Preserve the [three priorities](../FACTORY_SESSION_RESERVE.md#reserve-priorities). The four-week total of 500.39 GPU hours splits 85.98% accuracy, 8.62% size, 0.68% speed and 4.72% delivery. No new GPU packet or independent CPU milestone qualified. The 65 unstarted minutes leave a gap of 1,375 against the floor and 1,735 against refill. Keep the Tiny gap proposals outside the reserve. Reassess at the history receipt, on a new assignment or when evidence changes.

### D-1221-04 - Close Small training and keep scoring on hold (Agent)

[Small session factorial (SM238)](../FACTORY_SESSION_RESERVE.md#operator-handoff) completed four matched arms in 2,727.1 GPU minutes. The [checkpoint review (SM238-REVIEW)](../session-selector/HANDOFF.md#small-session-checkpoint-review-sm238-review) verified the combined arm against three archived checks. All eight checkpoints had the expected session weights and retained all 128 preset weights. Preserve the preset mask. Reopen unmasked export only with verified equivalence.

Keep scoring on hold until independent event and card mappings, checkpoint exposure evidence and an eligible roster satisfy the [paired protocol](../session-selector/COMPARISONS.md). No accuracy, scheduling or release decision follows from training. Under D-1219-02 the dispatcher started Tiny control (SM239-NONE, 003027-sm239) once at 17:24:37 Brussels, 296 estimated GPU minutes and 380 maximum. Tiny history and Tiny lapse memory remain in order. Keep the reserve shortage visible.

**Post-training review.** Keep both [remaining permits](../FACTORY_SESSION_RESERVE.md#reserve-priorities). Tiny history covers 296 GPU minutes and Tiny lapse memory covers 65. The shortage is 1,079 minutes against the floor and 1,439 against refill. No independent CPU milestone qualified. The four-week total of 495.41 GPU hours splits 85.84% accuracy, 8.71% size, 0.69% speed and 4.76% delivery. Preserve the size and speed gates. Prepare the Tiny projection reader without accessing active checkpoints. Verify each receipt after successful completion. Reassess on a new assignment, changed evidence or completion.

### D-1221-03 - Keep the Small preset mask after the gap check (Agent)

[Small with gap alone (SM238-GAP)](../FACTORY_SESSION_RESERVE.md#operator-handoff) completed both training passes in 678.3 of 840 GPU minutes. The [projection check (SESSION-GAP-MASK)](../session-selector/HANDOFF.md#small-gap-projection-weights-session-gap-mask) verified all 128 gap weights were active and the other five session columns stayed zero in each pass. All 128 preset weights remained nonzero in both the gap arm and its control. Preserve the preset mask at inference. Keep unmasked export blocked pending a verified equivalent implementation.

Combined Small (SM238-BOTH) started automatically on 21 December at 06:13:51 Brussels under D-1219-02. It tests the contribution of the gap alongside session position and recent lapses. Allow 674 estimated GPU minutes, 840 maximum. The three remaining permits cover 657 minutes. Keep both shortages visible. Review all four arms after successful completion. No scoring, live behavior or release changes.
**Post-training review.** Keep Tiny control, Tiny history and Tiny lapse in that order. The 657 unstarted GPU minutes leave a 783-minute shortfall against the floor and 1,143 against refill. No independent CPU milestone qualified. The rolling 484.23 hours now split 85.51% accuracy, 8.91% size, 0.71% speed and 4.87% delivery. Preserve the size and speed gates in D-1221-01. On combined Small completion verify active gap and history columns 24, 28 and 29, zeros on 25–27 and the preset mask. Reuse the three completed checks. Reassess on a new assignment, changed evidence or that completion.

### D-1221-02 - Plan offline comparisons at equal knowledge (You)

Jonathan requested a plan that avoids exposing people to different scheduling strategies. Add [Reviews saved at equal knowledge (SM241)](../sm241/PLAN.md) to the open scheduling backlog as an idea. The protocol is in commit 145ff7a6.

First inventory the historical simulator and determine which review counts and time measurements are available. Keep recorded prediction and queue checks separate from simulated outcomes. Compare policies across independent simulated learners over 90 days on the same assigned cards, including deferred cards. Estimate review counts and minutes separately at comparable knowledge. Report uncertainty and learner disagreement. If knowledge ranges do not overlap, leave the comparison unavailable.

Planning only. No participants, new data, live changes, experimental tickets, validation, reserve credit or change to work order. Keep the existing eligibility and approval gates. Revisit this entry before scheduling any study. It can be parked or removed without changing the execution graph.

### D-1221-01 - Keep session training first and separate held work from the queue (Agent)

**Monday review, 21–27 December.** Completed GPU work in Brussels, including failed attempts. The active Small gap job is excluded. No time was unassigned.

| Window | GPU hours | Accuracy | Size | Speed | Delivery |
| --- | ---: | ---: | ---: | ---: | ---: |
| 14–20 December | 94.12 | 99.76% | 0.01% | 0.24% | 0% |
| 24 November–21 December | 472.92 | 85.16% | 9.12% | 0.72% | 4.99% |
| Flexible goals | | 40% | 30% | 20% | 10% |

**Why session work stays first.** Matched six-bit Small (SM231) improved live LogLoss by 0.873% relative to prior Small but lost 0.000653 at the previous answer. Freezing at session opening (SESSION-LOCK) raised LogLoss by 6.88% in the public pilot. A stable count alone is insufficient. Verify both passes and masks for Small gap and combined Small (SM238), then train the Tiny control and history arms (SM239). Separate live and scheduling evidence. Scoring still needs producer keys, checkpoint exposure and independent histories. Desktop cache and fallback observations remain necessary. Run the approved Tiny lapse comparison (SM240) last.

**Balance and limits.** Prefer a credible size or speed candidate at the next ranking. Six-bit Tiny (SM225) exceeded the numerical limit. The Tiny selector (W01-DEVICE) preserved updates but the estimated 0.56% gain was smaller than 1.10% control variation. Require a precision fix or a real replay benefit for size, and matching compiler evidence or driver isolation for the stopped speed work. Keep the four permits under D-1220-86. No extra quota runs, validation or release. Align the backlog with the graph by parking Big layer order (SM236), Big carry (SM237) and January readiness (SM176) until their recorded prerequisites clear. Restore them to the active plan when eligible. Keep the 28 December exploration review.

### D-1220-87 - Verify Tiny checkpoint files before loading (Agent)

The December 20 refill review identified one independent CPU task. The Tiny structure check accepted a same-shape tensor exchange, and the paired reader checks only the reported digest strings. [Tiny lapse checkpoint verification (SM240-BIND)](../sm240/RECEIPTS.md#tiny-lapse-checkpoint-verification-sm240-bind) must verify all four frozen hashes before decoding the same bytes and checking learned columns. Allow 45 minutes for preparation including a single five-minute CPU reservation on invented states. Stop on any mismatch. No real files before a successful paired run and independent evidence checks. Revert the helper and retain manual file verification if unsuitable.

Keep D-1220-86 in force. Session scoring still needs producer keys, exposure evidence and independent histories. Desktop scheduling needs cache and fallback observations. Neither speed path has new build or driver evidence. Tiny gap lacks verified controls, launch enforcement, feasible evaluation and budget. The four-week allocation is unchanged. The four approved packets cover 1,331 unstarted GPU minutes, 109 below the floor. No new GPU work. Reassess on a new assignment, changed evidence or session completion.

### D-1220-86 - Keep the four approved jobs in order (Agent)

The [Tiny evidence checks](../sm240/RECEIPTS.md) in D-1220-85 are complete. They establish limits of the synthetic checks without changing the paired comparison. Preserve the frozen arithmetic, independent file verification and descriptive timing slices. The new reserve review under D-1219-02 found no additional eligible GPU packet or independent CPU milestone. Keep both shortages open.

After Small with gap alone (SM238-GAP, 003002), keep combined Small, the Tiny control, Tiny history and the paired Tiny lapse screen in that order. Their estimates total 1,331 minutes, 109 below the minimum and 783 below the refill threshold. The next start leaves 657 minutes. No job is superseded. No new budget, validation, retry or change to the December 28 exploration review.

The [ranked prerequisites](../FACTORY_SESSION_RESERVE.md#reserve-priorities) remain session evidence, compiler isolation and the Tiny gap controls. Four-week shares through December 20 were 82.24% accuracy, 12.24% size, 0.70% speed and 4.82% delivery. No new size or speed work met the gates. Reopen admission on new evidence or a changed assignment. Check the next completion under its existing protocol. Preserve the current permits unless a new decision supersedes them.

### D-1220-85 - Check Tiny evidence against independent references (Agent)

After the [three CPU checks](../sm240/RECEIPTS.md) in D-1220-84 finished, the new CPU reserve review under D-1219-02 identified three remaining evidence gaps. The paired reader checks internal consistency. The arm check identifies learned columns. Neither independently establishes event coverage, full state structure or the arithmetic behind the archived costs.

1. Reconstruct the outcome digest, warm-up, repeats and slice counts from an invented prefix (45 CPU minutes). Distinguish count mismatches from substitutions that leave totals unchanged.
2. Use the independent Tiny inventory with the expanded 105-column projection to reject incomplete or malformed invented checkpoints (30 CPU minutes). Preserve the earlier arm assignment check.
3. Compare the pinned costs with an independent reference at probability clamps and calibration bin boundaries on invented logits (30 CPU minutes). Keep the original decision thresholds.

Each costs zero GPU minutes. Stop on discrepancies. No real data access, new scoring, training changes or new release permission. Preserve the existing packet and all four unstarted jobs. Actual readout still requires successful execution and independent evidence. Hold unstarted CPU tasks to reverse this decision. Four-week GPU shares through December 20 were 82.24% accuracy, 12.24% size, 0.70% speed and 4.82% delivery. D-1220-81 evidence gates and the December 28 exploration review remain in force. With the first task claimed, two are available. The approved GPU reserve remains 109 minutes below the floor.

### D-1220-84 - Verify the Small history mask and Tiny evidence (Agent)

Small with position and recent lapses (SM238-HISTORY, 002956) matched the control's order and completed 44,012 updates in 693.0 of 840 GPU minutes. [Small with gap alone](../FACTORY_SESSION_RESERVE.md#operator-handoff) (SM238-GAP, 003002) started once at 18:55 Brussels. Both starts used the existing permits. No accuracy estimate is available.

The independent refill review under D-1219-02 ranks three newly feasible CPU deliverables. First, [inspect the history projections](../session-selector/HANDOFF.md#small-history-projection-weights-session-history-mask) against the archived control inventory (30 minutes including preparation). Require zero weights on the four masked session columns and support on both history columns in each pass. Preserve the preset mask. Next, build an independent [Tiny lapse](../sm240/HANDOFF.md) paired evidence verifier for unequal history sizes, ordered records, finite costs, digests and decision thresholds (45 minutes). Then build an arm identity validator that rejects swapped checkpoints and masked weights using invented states (30 minutes). Use synthetic inputs only for both Tiny deliverables. Apply them to real receipts only after a successful paired run. Stop and retain discrepancies. To reverse, hold any unstarted CPU work and preserve completed evidence.

Four unstarted packets cover 1,331 minutes, 109 below the minimum and 783 below the refill threshold. The next start leaves 657 minutes. Keep both refill requests open with two CPU milestones available after taking the first. D-1220-81 still requires producer evidence and exposure checks for scoring, desktop evidence for scheduling, and a verified compiler path for speed work. Tiny gap needs both controls, enforcement tests, a feasible evaluation and its own budget. No new GPU allocation or validation. Keep the December 28 exploration review.

### D-1220-83 - Admit the paired Tiny screen (Agent)

Under D-1220-82, the [paired Tiny protocol](../sm240/HANDOFF.md) and [launcher](../../scripts/sm240_tiny.py) passed admission at the [reviewed revision](https://github.com/JSchoreels/anki-rwkv/commit/1f0dede8856e931f2da20db4250deda70ea08ce5). The independent roster calculation matched the pinned split of 768 fitting and 128 screening histories from the filtered public training tier. Each prefix contains 16,384 answers. Use no prior checkpoint or donor inputs. Keep the six session inputs and the same fresh initialization across arms. Only the added columns vary.

Admit exactly one automatic job (SM240-PAIR), estimated 65 GPU minutes with a 120-minute wall limit for all four arms including setup and readout. Retain the queue and training-source guards. The permit expires December 25 at 18:00 Brussels time, matching the session permits. Withdraw the unstarted permit on any source, data, scope or control change. Stop on failure or partial output without automatic retry.

Small gap and combined inputs (SM238-GAP and SM238-BOTH) remain ahead, followed by both Tiny session arms (SM239-NONE and SM239-HISTORY). No job is displaced. The five permits cover 2,005 minutes, 109 below the warning. The next Small start leaves 1,331 minutes, 109 below the floor. Keep the shortage open. The CPU prerequisites in D-1220-81 and December 28 exploration review remain in force.

Verify the full receipt, four distinct checkpoints, all 896 paired history records, identical outcomes, coverage and grade and calibration limits before drawing conclusions. The screen only supports discovery on the training tier. No release, validation expansion, change to scheduling or additional size follows.

### D-1220-82 - Benchmark lapse memory on Tiny first (You)

Jonathan requested all four variants in the factory backlog and a Tiny benchmark first. Keep Small session factorial (SM238) and Tiny session history (SM239) ahead. No approved arm is superseded. The operator registered [Tiny lapse memory (SM240)](../FACTORY_SESSION_RESERVE.md#tiny-lapse-memory-sm240) as a single paired comparison. Do not start four independent studies.

| Variant | Signal to compare |
| --- | --- |
| Baseline (SM240-A) | Matched Tiny reference |
| Per-card prior lapse statistics (SM240-B) | Earlier lapses on this card |
| Synthetic leech threshold (SM240-C) | A threshold derived from earlier answers |
| Prior sibling difficulty (SM240-D) | Earlier answers on other cards linked to the same note |

Use only the filtered public inputs. Compute features before the current answer. Require the reviewed implementation and CPU evidence, matched controls and a feasible paired outcome definition. Freeze the exact sample, exposure, metrics, stop conditions, cost estimate and hard cap before dispatch. No budget transfers from the two-pass session arms. No reserve credit or launch until admitted. Keep all existing isolation, quality and exploration rules. No other size, validation expansion, donor input, deployment or application change.

The fresh admission review leaves the four existing permits at 1,940 minutes. The next Small start leaves 1,266 minutes. Neither this proposal nor the separate Tiny gap idea supplies the missing coverage. Reassess on receipt of the implementation or another material change. Withdraw only unstarted work if superseded.

### D-1220-81 - Keep the reserve shortfall visible (Agent)

The [native score trace](../cadence-pack/HANDOFF.md#native-queue-score-routing-due-score-route) shows a one-row batch tail on production macOS and separate scalar and fallback paths. The [isolation review](../w03-parity/HANDOFF.md#offline-compiler-isolation-w03-isolation) found no intermediate evidence to identify when the driver loaded. No timing or prediction comparison resulted.

Fresh ranking under D-1219-02 after D-1220-80 found no further independent CPU deliverable that could change these decisions within scope. The three ready CPU slots remain unfilled. No pending arm is superseded. The four approved jobs cover 1,940 minutes, 174 below warning. After Small gap (SM238-GAP), 1,266 minutes would remain, 174 below the floor. Keep the shortage open. No extension, retry or new experiment approved. Four-week shares and the December 28 exploration review remain as recorded in D-1220-80.

1. Session evaluation needs authenticated event and card mapping and independent checkpoint exposure records. Desktop scheduling needs evidence of the actual platform, cache and fallback path. No new scoring budget.
2. Tiny speed checks need authenticated matching archive builds or independent proof of driver exclusion across the process tree. Both stops stand. Zero GPU minutes.
3. Tiny gap training needs both verified controls, tested live enforcement, feasible paired evaluation and a separate ranked budget. Exclude the proposed 592 minutes from available work.

Keep Small history (SM238-HISTORY) running. Reassess at the next existing wake or material change. Avoid repeating source checks without new evidence.

### D-1220-80 - Hold both Tiny compiler checks (Agent)

[Tiny recurrence instruction order](../w03-parity/HANDOFF.md#tiny-recurrence-instruction-order-w03-codegen) stopped after the first compilation and disassembly when a CUDA driver module appeared. No explicit context or kernel launch was requested. The load point and implicit activity are unknown. Preserve the stop and exclude partial outputs. [Tiny normalization](../w02-parity/HANDOFF.md#tiny-normalization-instruction-order-w02-codegen) shares that route and lacks independently authenticated matching builds. Hold both. No retry, agreement or speed claim.

[Starting checkpoint exposure](../session-selector/COMPARISONS.md#starting-checkpoint-exposure-session-start-lineage) traces both starts to Small epoch 35 without sufficient independent exposure manifests. [Fused factor cutoff semantics](../session-selector/COMPARISONS.md#fused-factor-cutoff-semantics-session-factor-route) isolates a rounding difference even at fixed eigenvalues. Neither establishes evaluation eligibility or compiled parity.

The fresh review under D-1219-02 prioritizes three source decisions. Public event identity across exports (SESSION-INDEX-PROVENANCE, 45 CPU minutes) requires producer evidence linking source indices and card identity across sorting, relearning and deletion. Native queue score routing (DUE-SCORE-ROUTE, 60 CPU minutes) compares reviewer, browser, partial and fallback paths in build 126 for 1, 127, 128 and 129 candidates by platform. Offline compiler isolation (W03-ISOLATION, 45 CPU minutes) traces dependencies up to the first unresolved dynamic load. Stop at missing evidence. No compiler invocation, device work, model access, private data, scoring or application changes.

Four-week GPU shares remain 81.81% accuracy, 12.54% size, 0.72% speed and 4.94% delivery. No automatic permit is superseded. The four remaining arms cover 1,940 minutes, 174 below warning. After Small gap (SM238-GAP), 1,266 minutes would remain, 174 below the floor. Keep the shortage open. Require independent controls, tested enforcement, feasible evaluation and separate ranked budget before any addition. Preserve grade stops and the December 28 exploration review.

### D-1220-79 - Trace the fused cutoff decision (Agent)

The [cutoff sensitivity check](../session-selector/HANDOFF.md#low-rank-cutoff-sensitivity-session-factor-cutoff) found 17 retained-rank disagreements among 401 synthetic CPU cases near the same cutoff. At the first disagreement FP32 kept two directions while FP64 and the analytical reference kept one. Do not assume parity or infer prevalence on real examples.

Proceed with [Tiny recurrence instruction order](../w03-parity/HANDOFF.md#tiny-recurrence-instruction-order-w03-codegen) under D-1220-73. One detached single-thread offline compilation ticket with five reserved minutes and a 275-second cap. Use pinned BF16 sources and matching flags for the two routes. Review saved instructions and preserve any ambiguity or mismatch as a blocker. No retry, driver use, device execution, speed or numerical parity claim. Keep Tiny normalization (W02-CODEGEN) and Starting checkpoint exposure (SESSION-START-LINEAGE) next.

Add Fused factor cutoff semantics (SESSION-FACTOR-ROUTE), 60 CPU minutes. Compare the pinned historical CPU, fused CUDA and native decisions from source. Trace the effective threshold types, normalization and reductions. Use analytical scalar examples just below, at and above the rounded cutoff. Identify where rounding or compiler choices prevent extending the CPU finding to an actual scoring route. Stop at undocumented sources or precision ambiguity. No compilation, device, model, data, scoring or parity claim.

The fresh D-1219-02 review found no superseded job. Four-week GPU shares remain 81.81% accuracy, 12.54% size, 0.72% speed and 4.94% delivery. Small gap (SM238-GAP) remains next on GPU. Four permits cover 1,940 minutes, 174 below warning. Its assignment would leave 1,266 minutes, 174 below the floor. Keep the shortage open pending independent controls, tested enforcement, feasible evaluation and separate budget. Preserve grade stops and the December 28 exploration review.

### D-1220-78 - Trace starting checkpoint exposure (Agent)

The [masked export check](../session-selector/HANDOFF.md#masked-export-provenance-session-mask-derive) verified eight synthetic containers and rejected 48 faults. Clearing preset codes after quantization preserved scales and active bytes. Keep unmasked export, pre-quantization preset clearing and card matching by order out of the comparison. No real export or scoring.

Proceed with [low-rank cutoff sensitivity](../session-selector/HANDOFF.md#low-rank-cutoff-sensitivity-session-factor-cutoff) under D-1220-77. One detached single-thread CPU ticket on invented inputs with a 275-second cap within five reserved minutes. Preserve stops without retry. A rank difference blocks parity. Keep Tiny recurrence (W03-CODEGEN) and normalization (W02-CODEGEN) next under D-1220-73 and D-1220-74. Both are offline only. Four-week GPU shares remain 81.81% accuracy, 12.54% size, 0.72% speed and 4.94% delivery.

Add Starting checkpoint exposure (SESSION-START-LINEAGE), 90 CPU minutes for a source-cited ancestry and exclusions table after the split review. Investigate the Small readout (1ca81061) and proposed epoch 35 ancestry using the rewritten references (547d105b). For Tiny check the readouts (d8dc7b50 and 9c75b66a) and the proposed Instant-only recovery at epoch 41. Verify each link against source records. Distinguish direct training, inherited weights, teacher exposure and historical evaluation. Record the available digest, split recipe, role and first evidence gap per branch. Stop at undocumented ancestry and list required manifests or attestations. No ticket for this document review. No rosters, weights, dataset access, scoring or validation.

The fresh D-1219-02 review found no superseded job. Small gap (SM238-GAP) remains next on GPU. Four permits cover 1,940 minutes, 174 below warning. Its assignment would leave 1,266 minutes, 174 below the floor. Keep the shortage open pending independent controls, tested enforcement, feasible evaluation and separate budget. Preserve grade stops and the December 28 exploration review.

### D-1220-77 - Check low-rank cutoff sensitivity (Agent)

The [public mapping check](../session-selector/HANDOFF.md#cross-export-card-mapping-session-card-map) found 3,724 ambiguous cards in one partition. Matching by signature alone cannot establish identity. Do not retry by row order. Require independent source keys and a distinct authorized development split before scoring.

Continue [masked export provenance](../session-selector/HANDOFF.md#masked-export-provenance-session-mask-derive) under D-1220-76. One detached single-thread CPU ticket on synthetic Small arrays and receipts. Five reserved minutes, cap 275 seconds. Preserve stops without retry. No trained weights, inference or real export.

Next prepare Low-rank cutoff sensitivity (SESSION-FACTOR-CUTOFF), 60 CPU minutes. Use the [pinned historical CPU functions](../../scripts/check_session_factor_codec.py) and an independent two-column analytical reference on invented near-collinear vectors. Compare the historical FP32 path to FP64 arithmetic holding the same strict relative eigenvalue cutoff of 0.00001. The historical FP64 default is 0.000000000001 and would change two variables at once. Include duplicate and orthogonal controls. Sweep both sides and report the first divergent retained rank and reconstruction error before and after six-bit and eight-bit quantization. Treat divergence as a parity blocker. No native or device claim. One detached single-thread CPU ticket capped at 275 seconds within five reserved minutes. Stop on pause, missing evidence, drift, failed controls, nonfinite output, timeout or device use. No retry.

The fresh D-1219-02 review found no superseded job. Four-week GPU shares remain 81.81% accuracy, 12.54% size, 0.72% speed and 4.94% delivery. Keep Tiny recurrence (W03-CODEGEN) and normalization (W02-CODEGEN) offline. Small gap (SM238-GAP) remains next on GPU. Four permits cover 1,940 minutes, 174 below warning. Its assignment would leave 1,266 minutes, 174 below the floor. Keep the shortage open pending independent eligibility, tested enforcement, feasible evaluation and budget. Preserve grade stops and the December 28 exploration review.

### D-1220-76 - Preserve the preset mask in export checks (Agent)

The [Small control inspection](../session-selector/HANDOFF.md#small-control-projection-weights-session-master-mask) found 128 nonzero preset weights in both passes. The six disabled session columns were zero. Block direct unmasked export. The [existing binder](../../scripts/check_session_export_bind.py) requires all disabled source weights to be zero and cannot verify this transformation. Keep that guard intact.

Continue [cross-export card mapping](../session-selector/HANDOFF.md#cross-export-card-mapping-session-card-map) under D-1220-75 on the single fixed training partition. One single-thread CPU ticket, five reserved minutes, cap 275 seconds. Preserve failures, stop before admission on ambiguity or discrepancy, no retry. No scoring.

Next prepare Masked export provenance (SESSION-MASK-DERIVE), 60 CPU minutes. On synthetic full-size Small tensors and two-pass receipts, bind the arm and original master to independently reconstructed FP32 and W8 bytes. Require zero disabled session weights at source. Clear only the preset column in FP32 and clear the corresponding W8 codes after quantization. Preserve scales and all active bytes. Include a preset that determines the row scale. Reject pre-quantization rescaling, missing masks, changed active bytes, hidden session weights and substituted passes or arms. One detached single-thread CPU check capped at 275 seconds within five reserved minutes. Stop on pause, missing evidence, drift, discrepancy, missed fault, timeout or device use. No retry, real weights, inference or export.

The fresh D-1219-02 review found no superseded job. Four-week GPU shares remain 81.81% accuracy, 12.54% size, 0.72% speed and 4.94% delivery. Keep Tiny recurrence (W03-CODEGEN) and normalization (W02-CODEGEN) offline. Small gap (SM238-GAP) remains next on GPU. Four permits cover 1,940 minutes, 174 below warning. Its assignment would leave 1,266 minutes, 174 below the floor. Keep the shortage open pending independent eligibility, tested enforcement, feasible evaluation and budget. Preserve grade stops and the December 28 exploration review.

### D-1220-75 - Check card identity across exports (Agent)

The [benchmark event crosswalk](../session-selector/HANDOFF.md#benchmark-event-crosswalk-session-crosswalk) matched ten invented events across both clocks with a supplied card map. The fresh D-1219-02 review found no superseded job. Four weeks through December 20 covered 1,721,433 completed GPU seconds. Shares were 81.81% accuracy, 12.54% size, 0.72% speed and 4.94% delivery.

Proceed with [Small control projection weights](../session-selector/HANDOFF.md#small-control-projection-weights-session-master-mask) under D-1220-73. Inspect only the two pinned, completed control masters on CPU. Block unmasked export on any inherited preset weight and investigate any nonzero disabled session weight. No active weights, model execution or export.

Next prepare Cross-export card mapping (SESSION-CARD-MAP), 45 CPU minutes. The earlier timing check compared source indices, ratings and durations. For only the retained 478,000 rows of the fixed public training partition (DQ08), compare both pinned filtered exports. Match exact per-card multisets of day, state, grade and duration without indices. Compare unique matches against the index-based mapping both ways. Report aggregate coverage, ambiguous cards, event collisions, predecessor disagreements and mapping conflicts. Stop before admission on missing values, contradiction or ambiguous identity. Never resolve ties by order or infer independent provenance. No public identifiers, input change, validation or scoring.

Each check has one detached single-thread CPU ticket with five minutes reserved and a 275-second cap after source review. Preserve any stop on pause, missing evidence, drift, discrepancy, timeout or device use. No retry. Keep Tiny recurrence (W03-CODEGEN) and normalization (W02-CODEGEN) offline. No verified device budget for either.

Small gap (SM238-GAP) remains next on GPU. Four permits cover 1,940 minutes, 174 below warning. Its assignment would leave 1,266 minutes, 174 below the floor. Keep recovery open until independent eligibility, tested enforcement, feasible evaluation and budget are established. Preserve grade stops and the December 28 exploration review.

### D-1220-74 - Compare Tiny normalization instructions offline (Agent)

The [shared control reader](../session-selector/HANDOFF.md#shared-tiny-control-records-tiny-gap-snapshot) rejected 15 synthetic faults including three changes between reads. Live control admission and real scoring stay closed. The fresh D-1219-02 review found no superseded job. Four-week GPU shares remain 81.81% accuracy, 12.54% size, 0.72% speed and 4.94% delivery.

Proceed with the [benchmark event crosswalk](../session-selector/HANDOFF.md#benchmark-event-crosswalk-session-crosswalk) under D-1220-72. One detached single-thread CPU ticket on invented evidence, five minutes reserved with a 275-second cap. Stop on pause, missing evidence, drift, discrepancy, missed fault, timeout or device use. Preserve failures without retry. Keep Small control projection weights (SESSION-MASTER-MASK) and Tiny recurrence instruction order (W03-CODEGEN) next under D-1220-73.

Add Tiny normalization instruction order (W02-CODEGEN), 60 CPU minutes of preparation and one isolated single-thread CPU check capped at five minutes. Earlier 32-channel checks cannot establish the native 64-channel behavior. Use the existing offline compiler and installed binary only. Compare the pinned wide candidate to native 64-channel FP32 and BF16 affine gradients. Record source and binary hashes, operand order, fused operations, accumulation precision, shuffle offsets and final rounding. Stop on missing tooling, ambiguous symbols, architecture or flags, mismatched arithmetic or any need for device access. No installation, CUDA context, device parity or timing claim.

Small gap (SM238-GAP) remains next. The four permits cover 1,940 minutes, 174 below warning. The next Small assignment would leave 1,266. Keep recovery open until independent eligibility, enforcement, evaluation feasibility and budget are established. Preserve grade stops and the December 28 exploration review.

### D-1220-73 - Check the completed control and offline arithmetic (Agent)

The [Tiny handoff](../session-selector/HANDOFF.md#tiny-candidate-handoff-tiny-gap-handover) rejected 20 invalid states and four duplicate attempts. The [development split review](../session-selector/COMPARISONS.md#development-split-feasibility-session-split-map) found all 10,000 histories allocated to training, validation or final test. No independent development cohort is established. Keep scoring on hold. The fresh D-1219-02 review found no superseded job. Four-week GPU shares remain 81.81% accuracy, 12.54% size, 0.72% speed and 4.94% delivery.

Proceed with [shared Tiny control records](../session-selector/HANDOFF.md#shared-tiny-control-records-tiny-gap-snapshot) under D-1220-71. One detached single-thread CPU ticket on invented evidence, five minutes reserved with a 275-second cap. Stop on pause, missing evidence, drift, discrepancy, missed fault, timeout or device use. Preserve failures without retry. Benchmark event crosswalk (SESSION-CROSSWALK) stays next under D-1220-72. Then prepare the following independent checks.

1. Small control projection weights (SESSION-MASTER-MASK), 45 CPU minutes of preparation. Pin the completed no-session Small control (002750) and its two master digests. Check only those masters, with CPU weights-only loading, schema and finiteness guards. Count nonzero weights in projection columns 22 and 24–29 separately per pass. A nonzero inherited preset blocks unmasked export. Investigate any nonzero disabled session column. Stop on unknown provenance, digest, parsing or schema mismatch. No active-arm reads, inference or export.
2. Tiny recurrence instruction order (W03-CODEGEN), 60 CPU minutes of preparation. Trace the two pinned source transforms through the existing offline compiler and disassembler with matched BF16 flags. Check forward, recomputation and gradient carry against the documented arithmetic order. Stop at ambiguous flags, toolchain, operands or mismatch. No installation, CUDA context, device execution, timing or parity claim.

Limit each to one isolated single-thread CPU check capped at 275 seconds after source verification and review. No retry. No additional GPU work qualifies. The four permits cover 1,940 minutes, 174 below warning. The next Small assignment would leave 1,266. Keep recovery open until independent eligibility, enforcement, evaluation feasibility and budget are established. Preserve grade stops and the December 28 exploration review.

### D-1220-72 - Link benchmark events across both clocks (Agent)

The [Tiny scheduling driver](../session-selector/HANDOFF.md#tiny-scheduling-driver-tiny-f8-driver) preserved 272 stream writes. Its six rank changes and six threshold crossings were deliberately induced. The fresh D-1219-02 review found no superseded job. Four-week GPU shares remain 81.81% accuracy, 12.54% size, 0.72% speed and 4.94% delivery.

Proceed with [Tiny candidate handoff](../session-selector/HANDOFF.md#tiny-candidate-handoff-tiny-gap-handover) under D-1220-70. One detached single-thread CPU ticket on invented evidence, five minutes reserved with a 275-second cap. Stop on pause, missing evidence, drift, discrepancy, missed fault, timeout or device use. Preserve failures without retry.

Keep development split feasibility and shared Tiny control records first after handoff. Add benchmark event crosswalk (SESSION-CROSSWALK), 60 CPU minutes of preparation and one single-thread CPU check capped at 275 seconds. Independently author two invented exports and source event expectations. Link the five-fold benchmark generator and timestamped query builder. Verify ordered review identity, ordinal, grade, predecessor, bin and both clocks through ties, card remaps, discarded rows and segment offsets. Reject ambiguous matches, equal-count swaps, predecessor loss and joins by filtered position. Stop at missing source, changed pins, any unexplained discrepancy, timeout or need for actual identities. No cache changes, real roster, scoring or retry. This connects the separate membership and clock checks. Real provenance will still be required.

Small gap (SM238-GAP) is next in the existing queue. The four permits cover 1,940 minutes, 174 below warning. The next assignment would leave 1,266. Keep recovery open. No additional GPU work qualifies. Reassess upon independent control verification, tested enforcement, a feasible evaluation route and a distinct ranked budget. Preserve grade stops and the December 28 exploration review.

### D-1220-71 - Defer both Tiny gap candidates (Agent)

The [Tiny decision package](../FACTORY_SESSION_RESERVE.md#tiny-training-decision-package-tiny-gap-decision) rules out credit for either proposed arm today. The [synthetic control check](../session-selector/HANDOFF.md#tiny-control-evidence-integration-tiny-gap-anchors) blocked all 22 invalid admission attempts. It simulated release and used separate evidence trees. Keep both grade stops and the December 28 exploration review. The fresh ranking under D-1219-02 found no superseded job. Four-week GPU shares remain 81.81% accuracy, 12.54% size, 0.72% speed and 4.94% delivery.

Proceed first with Tiny scheduling driver (TINY-F8-DRIVER) under D-1220-70. One detached single-thread CPU ticket on invented histories, five minutes reserved with a 275-second cap. Stop on pause, missing evidence, drift, discrepancy, timeout or device use. Preserve failures without retry. Keep Tiny candidate handoff (TINY-GAP-HANDOVER) next. Then take the following independent work, zero GPU minutes.

1. Development split feasibility (SESSION-SPLIT-MAP), 45 CPU minutes. Trace the public partition rules and historical initialization exposure in the source. Bound the eligible intersection where possible and identify the upstream source of review IDs and benchmark positions. Stop at unknown provenance, unavailable source or any need for protected identities. No roster selection or scoring.
2. Shared Tiny control records (TINY-GAP-SNAPSHOT), 60 CPU minutes. Test a read-only reader on one invented registry, queue history, release record set and receipt tree. Bind independent control digests without replacing evidence per arm. Reject conflicting tickets, partial release, stale snapshots, cross-arm substitutions and changes between reads. Stop before any live service, launcher, permit or database change.

The remaining 1,940 minutes are 174 below the warning. The next Small launch would leave 1,266. The additional 592 estimated minutes and 760 maximum for the proposed pair are outside the current six caps. Reassess upon independent control verification, tested enforcement, a feasible evaluation route and a distinct ranked budget. Even with both proposals the following Small start would leave 1,184. Keep recovery open. No real inference, training expansion or change to the dispatcher.

### D-1220-70 - Test both Tiny clocks and the candidate handoff (Agent)

The [Small scheduling driver](../session-selector/HANDOFF.md#small-scheduling-driver-small-driver) preserved all 96 synthetic writes. The [benchmark proposal](../session-selector/COMPARISONS.md#development-benchmark-admission-packet-session-packet) still lacks an authorized development roster and an authenticated benchmark crosswalk. No scoring admission. Preserve both grade stops. The fresh D-1219-02 review found no superseded job. Four-week GPU shares remain 81.81% accuracy, 12.54% size, 0.72% speed and 4.94% delivery.

First complete Tiny control evidence integration (TINY-GAP-ANCHORS) under D-1220-69 with one detached single-thread CPU ticket. Reserve five minutes with a 275-second cap. Use invented two-pass trees. Stop on pause, missing evidence, drift, discrepancy, missed fault, timeout or device use. Preserve failures without retry. Keep the offline Tiny training decision package next. Then take these independent CPU steps.

1. Tiny scheduling driver (TINY-F8-DRIVER), 60 CPU minutes. The previous Tiny probes only changed the gap. Connect the full clock encoder to eight-bit card and note state across rank transitions, the 30-minute reset and 19 idle offsets. Require identical ordered answers and state bytes with and without probes, zero-offset agreement and correct membership and order at 80%, 82% and 85%. Stop on drift, missing provenance, device use or need for real weights or data.
2. Tiny candidate handoff (TINY-GAP-HANDOVER), 45 CPU minutes. Simulate both candidate orders. Only 296 minutes may remain after the first verified candidate. Withhold all credit on partial or changed receipts, reused outputs or work IDs, duplicate dispatch, stale state or slot expiry. No retry. Stop before any live service, launcher or permit change.

No additional GPU budget. The four unstarted permits cover 1,940 minutes against a warning of 2,114. After the next Small assignment only 1,266 remain. The Tiny proposals require verified controls, tested enforcement, a feasible evaluation route and a distinct ranked budget for 592 estimated minutes and 760 maximum. Even then the second Small assignment would leave 1,184. Keep recovery open and preserve the December 28 exploration review.

### D-1220-69 - Bind Tiny controls to independent evidence (Agent)

The [Tiny guard prototype](../FACTORY_SESSION_RESERVE.md#tiny-control-enforcement-prototype-tiny-gap-guard) blocked 48 initial and eight later faults in scratch. Both valid cases passed. Its invented completion records cannot establish real control eligibility. Keep both proposed Tiny arms out of coverage. A fresh D-1219-02 review found no other ready GPU successor within current gates. Four-week shares remain 81.81% accuracy, 12.54% size, 0.72% speed and 4.94% delivery.

Keep Tiny scoring adapter (TINY-F8-ADAPTER), Small scheduling driver (SMALL-DRIVER) and development benchmark admission packet (SESSION-PACKET) first. Use one single-thread CPU ticket for the Tiny dummy driver under D-1220-67. Reserve five minutes with a 275-second cap. Stop on pause, missing evidence, drift, discrepancy, missed fault, timeout or device use. Preserve failures without retry.

1. Tiny control evidence integration (TINY-GAP-ANCHORS), 60 CPU minutes. In scratch combine the two-pass verifier with independent registry, queue exit and release records. Demonstrate the transition from two eligible controls through one running to both verified. Require zero candidate credit during ambiguous states and no launch before both receipts. Stop at stale snapshots, unanchored identity, false acceptance or any need for live changes.
2. Tiny training decision package (TINY-GAP-DECISION), 45 CPU minutes. Deliver a non-executable manifest with the draft hashes, distinct destinations, control identities, common failure policy, latest slots and an admit-or-defer table. Compare provisional eligibility with waiting for verified receipts. Mark missing evidence explicitly and stop there. Create no permits or tickets.

Four unstarted permits cover 1,940 minutes. The next Small launch leaves 1,266, or 174 below the floor. The two proposed Tiny arms would cost 592 estimated minutes and 760 maximum. Even if admitted, the following Small launch would leave 1,184. Keep recovery open and require verified controls, enforcement, evaluation feasibility and a separate ranked training budget. Withdraw superseded steps. No scoring, live dispatch changes, new GPU time or numerical grade retry.

### D-1220-68 - Connect scheduling checks before scoring (Agent)

The [Tiny candidate preflight](../FACTORY_SESSION_RESERVE.md#tiny-candidate-preflight-tiny-gap-preflight) matched both control configurations apart from the intended masks. Keep both proposed Tiny arms outside the reserve pending enforced control checks, evaluation feasibility and a separately ranked budget. The six previous permits do not cover another 592 estimated minutes or 760 maximum. The current 1,940 minutes would fall to 1,266 after the next Small start. No additional GPU or speed budget.

The D-1219-02 reassessment keeps the Tiny packed shifts check first, then the control enforcement prototype and Tiny scoring adapter. Scheduling and size remain priorities. Four-week shares are 81.81% accuracy, 12.54% size, 0.72% speed and 4.94% delivery. For Tiny packed shifts (TINY-F8-SHIFT) use one synthetic single-thread CPU ticket under D-1220-66, five minutes reserved and 275 seconds maximum. Stop at drift, divergence, ineffective fault, pause, timeout or device use. Preserve failures without retry.

1. Small scheduling driver (SMALL-DRIVER), 60 CPU minutes. Combine the current encoder, prefix, query, mask, packing and report helpers in one isolated driver with a deterministic dummy predictor. Test all four Small masks, both clocks, inserted queries, idle pools and rank changes. Require exact ordered keys, zero-offset parity and identical answer updates. Stop at divergence, unverified imports or need for real inputs or device use.
2. Development benchmark admission packet (SESSION-PACKET), 45 CPU minutes. Produce a single reviewable protocol with proposed roster and exclusion evidence, event provenance, precision by size, calibration bounds and equality rules, matched coverage and paired resampling. Identify the issuer and exact record for each missing item. Stop at unprovable alignment. Do not silently adopt a historical roster or calibration limit.

Withdraw superseded steps. No real scoring, training, numerical grade retry, validation expansion or rollout. Preserve the December 28 exploration review.

### D-1220-67 - Require verified Tiny controls before launch (Agent)

The [synthetic report](../session-selector/HANDOFF.md#tiny-gap-contrasts-tiny-gap-report) checked all paired effects at both clocks. Its invented direction change is no evidence about model quality. The [control specification](../FACTORY_SESSION_RESERVE.md#tiny-control-eligibility-tiny-gap-group) requires both independently verified receipts before launch. The existing per-task guard does not enforce this. Keep both proposed Tiny arms out of the reserve.

The fresh ranking under D-1219-02 keeps scheduling and size first. Four-week shares remain 81.81% accuracy, 12.54% size, 0.72% speed and 4.94% delivery. Preserve the running Small history comparison and four unused permits. Coverage remains 1,940 minutes against a warning of 2,114. The next Small start would leave 1,266. The proposed 592 minutes need a separate ranking and budget after control enforcement, preparation and evaluation feasibility. Neither scoring nor training is authorized here.

1. Tiny candidate preflight (TINY-GAP-PREFLIGHT). Use one single-thread CPU ticket within D-1220-66, five minutes reserved and 275 seconds maximum. Prepare the two draft configurations only. Stop on pause, missing evidence, drift, discrepancy, existing output, attempted execution, timeout or device use. Preserve failures without retry. Keep Tiny packed shifts (TINY-F8-SHIFT) next.
2. Tiny control enforcement prototype (TINY-GAP-GUARD), 30 CPU minutes. In scratch test projected coverage, reservation and ticket entry with invented receipts and no live queue access. Inject expiry, STOP, missing or mismatched completion, lineage drift and a failure after admission. Require zero candidate credit and no launch on failure. Stop on ineffective faults or any production write.
3. Tiny scoring adapter (TINY-F8-ADAPTER), 30 CPU minutes. Use a dummy model with the Tiny architecture settings, four explicit masks, eight-bit factors and shifts and separate card and note counts. Check uninterrupted versus inserted live and boundary queries across rank transitions. Reject six-bit state, bare presets, swapped identities and silent cold starts. Stop on divergence or any real data, trained weights or device requirement.

Withdraw superseded steps. Keep the numerical grade stops, precision and calibration gates, scope and December 28 exploration review unchanged. No production service change or transfer of speed budget.

### D-1220-66 - Check Tiny endpoints and packed shifts (Agent)

The [Tiny restore check](../session-selector/HANDOFF.md#tiny-eight-bit-query-and-restore-tiny-f8-seams) preserved 68 updates across 204 probes. Its synthetic recurrence did not consume the shift fields. The [launcher comparison](../FACTORY_SESSION_RESERVE.md#tiny-launcher-comparison-tiny-gap-diff) checked syntax and structure only. Fresh ranking under D-1219-02 keeps scheduling first. Over four weeks, completed GPU work spent 81.81% on accuracy, 12.54% on size, 0.72% on speed and 4.94% on delivery, rounded independently.

Proceed with the Tiny endpoint reader (TINY-GAP-RECEIPT) under D-1220-65. One single-thread synthetic CPU ticket with a five-minute reservation and 275-second cap. Require both masks, four pass records, all 30 rejections for their intended reasons and a separate trusted completion digest. Stop on pause, unpinned evidence, drift, discrepancy, missed fault, timeout or device use. Preserve any failure without retry. Keep the two-clock and control eligibility checks next.

1. Tiny candidate preflight (TINY-GAP-PREFLIGHT), 25 CPU minutes. In isolated scratch check both draft modules together and prepare only the two proposed Tiny keys. Verify returned masks, filtered plan, disabled evaluation, optimizer, stock master and output isolation against independent pins. Stop on wrong import, drift, existing output, attempted training, device access or writes outside the review record and scratch. Keep frozen launchers and the existing-output guard unchanged.
2. Tiny packed shifts (TINY-F8-SHIFT), 25 CPU minutes. Compare an invented update after reading the decoded eight-bit card and note shifts against uninterrupted bytes and downstream reads. Separate time and channel roles. Require detection of double encoding on the known subnormal witness and swapped streams. Stop at any divergence, ineffective fault or device use.

Withdraw either check if superseded. Four unused permits cover 1,940 minutes, 174 below the warning. The next Small start leaves 1,266. The proposed Tiny pair would add 592 minutes and leave 1,858 after that start and 1,184 after the following one. Count neither proposal until independent preparation, control protection, receipts, evaluation feasibility and a separately ranked budget pass. No scoring, validation expansion, grade retry, new GPU time or release.

### D-1220-65 - Verify Tiny query state before training admission (Agent)

[Small without session inputs](../FACTORY_SESSION_RESERVE.md#operator-handoff) completed both training passes and the dispatcher started Small with position and recent lapses (SM238-HISTORY). No accuracy claim. Four remaining permits cover 1,940 minutes, 174 below the warning. The next Small start would leave 1,266, below the floor. Fresh ranking under D-1219-02 favors Tiny because it addresses both scheduling and size. The previous four-week GPU split was 81.4% accuracy, 12.8% size, 0.7% speed and 5.1% delivery. Preserve the existing queue, caps and stops.

[Four encoder pairs](../session-mask/HANDOFF.md#tiny-gap-mask-proof-tiny-gap-mask) passed. [Control failure](../FACTORY_SESSION_RESERVE.md#tiny-paired-admission-tiny-gap-bind) stops siblings but a permit expiring before its slot needs a separate guard. The [eight-bit route](../session-selector/COMPARISONS.md#tiny-scheduling-precision-tiny-f8-route) needs resume evidence. The grade fragments compiled without numerical execution. Preserve both prior stops.

1. Tiny launcher comparison (TINY-GAP-DIFF), 25 CPU minutes. Review an offline two-mask patch and require unchanged training logic, distinct outputs and matched controls. Leave active sources untouched.
2. Tiny eight-bit query and restore (TINY-F8-SEAMS), 30 CPU minutes. Compare the pinned CPU codec on invented streams before and after read-only queries and across cold and rank-transition restores. One single-thread ticket, five reserved CPU minutes and a 275-second cap. Stop on pause, missing evidence, drift, discrepancy, missed fault, timeout or device use. No retry.
3. Tiny endpoint reader (TINY-GAP-RECEIPT), 25 CPU minutes. Prepare a separate reader for both proposed masks and invented two-pass provenance. Preserve the existing reader.
4. Tiny gap contrasts (TINY-GAP-REPORT), 25 CPU minutes. Require both clocks, four Tiny cells, paired keys and eight-bit identity in a synthetic report. Preserve history against control as primary.
5. Tiny control eligibility (TINY-GAP-GROUP), 25 CPU minutes. Specify how to refuse either candidate if either control lacks a complete valid receipt or live eligible packet. Check both admission and dispatch. No change to the dispatcher.

Withdraw superseded work. No new GPU minutes, scoring, real weights, grade retry or deployment. Proposed Tiny gap alone and Tiny gap with history (SM239-GAP and SM239-BOTH) would add 592 minutes only after separate ranked admission and all required controls. Verify the real reserve again at that point.

### D-1220-64 - Prepare the two missing Tiny gap comparisons (Agent)

[Wide Tiny arithmetic](../w02-parity/HANDOFF.md#wide-tiny-reduction-arithmetic-w02-arithmetic) established sensitivity to six changes at two sizes. Device parity remains unverified. A fresh ranking under D-1219-02 prioritizes the [missing Tiny contrasts](../FACTORY_SESSION_RESERVE.md#tiny-gap-transfer-feasibility-tiny-gap-plan). Four-week GPU shares remain 81.4% accuracy, 12.8% size, 0.7% speed and 5.1% delivery. Preserve the current schedule and scoring holds. No additional GPU allocation.

1. Tiny gap mask proof (TINY-GAP-MASK), 30 CPU minutes. Verify both Tiny masks in the pinned batch and recurrent constructors with synthetic strict reloads. Stop before inference. Allow one single-thread CPU ticket, five minutes reserved with a 275-second cap. Stop on pause, discrepancy, missed fault, source drift, device access or timeout. No retry.
2. Tiny paired admission (TINY-GAP-BIND), 30 CPU minutes. Inspect dependency and failure handling on invented records. Require matching controls, distinct identities, expiry and duplicate protection. No permits or real submissions.
3. Tiny scheduling precision (TINY-F8-ROUTE), 30 CPU minutes. Trace Small-specific assumptions through resume and query bypass. Identify the first missing Tiny adapter requirement without real weights or inference.
4. Grade extraction contract (SESSION-GRADE-AST), 20 CPU minutes. Check the syntax tree of the historical hard-label branch and subsequent reductions separately. Compile fragments only, with no numerical execution. Preserve all stopped attempts.

Withdraw any superseded task. The source reviews stop on missing context or unsupported assumptions. No new training packets, changes to frozen launchers, scoring, deployment or device timing. Verify actual unstarted minutes after assignment. The hypothetical Tiny pair remains outside the reserve.

### D-1220-63 - Separate scoring costs and peak replacement space (Agent)

[Shown-card recovery](../cadence-pack/HANDOFF.md#shown-card-recovery-after-refresh-due-pin-recovery) found that twelve synthetic cases supported a count alone and twelve a head alone. Withhold unsupported claims about either field. No actual callback order was tested. The fresh ranking under D-1219-02 keeps scheduling first under D-1217-11. After wide Tiny reduction arithmetic (W02-ARITHMETIC), prioritize Tiny gap transfer feasibility (TINY-GAP-PLAN) and native packed state ownership (SESSION-PACK-OWNER). Four-week GPU shares remain 81.4% accuracy, 12.8% size, 0.7% speed and 5.1% delivery. Preserve grading stops and existing budgets. The possible Tiny gap pair would still leave coverage 256 minutes below the current warning after the second Small handoff. Neither arm counts today.

Allow 20 CPU minutes for session scoring cost (SESSION-SCORE-COST). Compare published matched Small (SM231) and four-arm pilot (SM232) timings. Separate queue occupancy, synchronized scoring, preparation, extra queries and unknown overhead. Identify comparable units and leave Tiny or unknown work unpriced. Stop at unsupported scaling or need for fresh data.

Allow 20 CPU minutes for Tiny replacement peak space (T24-PEAK). Use the existing six published peak totals and source to separate old and candidate roots, shared records, journal and index before reclamation. Derive when the replacement cannot fit despite sufficient retained space. Stop on missing generation evidence or source drift. Withdraw either pending review if superseded. No execution of the studies, data access, migration, scoring, new GPU minutes or release.

### D-1220-62 - Check Tiny gap feasibility and native state ownership (Agent)

[Training receipt to export](../session-selector/HANDOFF.md#training-receipt-to-export-session-export-bind) caught all 48 synthetic substitutions, including changes hidden by W8 quantization. Real weights remain unverified. The [reserve decision](../FACTORY_SESSION_RESERVE.md#reserve-eligibility-decision-session-refill) found five authorized unstarted packets and no other eligible minutes. A fresh ranking under D-1219-02 keeps scheduling first under D-1217-11. Four-week GPU shares remain 81.4% accuracy, 12.8% size, 0.7% speed and 5.1% delivery. Keep shown-card recovery after refresh (DUE-PIN-RECOVERY) first and retain wide Tiny reduction arithmetic (W02-ARITHMETIC).

Allow 20 CPU minutes for Tiny gap transfer feasibility (TINY-GAP-PLAN). Check the existing Tiny control and history protocols, launcher, feature masks, projected cost and evaluation gates. Decide whether a separate training proposal is justified. Stop at the first missing prerequisite. Two estimates of 296 GPU minutes are planning figures only. No permit, budget transfer, control rerun or new training.

Allow another 20 CPU minutes for native packed state ownership (SESSION-PACK-OWNER). Trace whether build 126 can repack an unchanged card or note during a refresh, warm restore, undo, reopen or bulk update. Distinguish copying bytes from decoding and encoding. Stop at an unverified caller or source mismatch. Both reviews are source only, zero GPU minutes. Withdraw either pending task if equivalent evidence appears. Keep scoring gates, grade stops, release scope and speed budgets unchanged.

### D-1220-61 - Assess coverage before the next Small assignments (Agent)

[Benchmark cache provenance](../session-selector/HANDOFF.md#benchmark-cache-provenance-session-cache-bind) rejected 36 stale contexts and 21 invalid cases on invented histories. Real cache membership remains unverified. Fresh ranking under D-1219-02 keeps [training receipt to export](../session-selector/HANDOFF.md#training-receipt-to-export-session-export-bind) first. Insert reserve eligibility decision (SESSION-REFILL) before shown-card recovery after refresh (DUE-PIN-RECOVERY) and wide Tiny reduction arithmetic (W02-ARITHMETIC). All remain independent. Four-week GPU shares remain 81.4% accuracy, 12.8% size, 0.7% speed and 5.1% delivery. Preserve the scheduling priority, grade stops, scoring gates and device budgets.

Allow 20 CPU minutes and zero GPU minutes to rank existing candidate permits and their dependencies. With 2,614 unstarted minutes, a 674-minute Small history assignment would leave 1,940 minutes, below the 2,114 warning. Another 674-minute assignment without a refill would leave 1,266 minutes, 174 below the floor. If a failure instead requires holding all remaining Small arms, the two Tiny permits together cover only 592 minutes assuming they remain eligible. Recheck actual permits and the failure scope before acting.

Deliver eligible minutes, exact blockers and restart conditions for both outcomes. Stop at an eligible recovery path or the first missing prerequisite with a quantified gap. Follow the existing recovery process on a warning. No changes to the dispatcher, new experiment authorization, automatic retry, scoring or release. Never count blocked studies or assume an additional speed budget.

### D-1220-60 - Test recovery when a shown card cannot be kept (Agent)

All 13,824 complete synthetic reads in [anchored queue lifecycle](../cadence-pack/HANDOFF.md#anchored-queue-lifecycle-due-lifecycle) agreed with a full rebuild. Expiry changed counts and first choices without new scores. The test assumed a successful shown-card reservation. Fresh ranking under D-1219-02 keeps scheduling first under D-1217-11. Four-week GPU shares remain 81.4% accuracy, 12.8% size, 0.7% speed and 5.1% delivery. Preserve training, scoring gates, grade stops and device budgets.

Keep [benchmark cache provenance](../session-selector/HANDOFF.md#benchmark-cache-provenance-session-cache-bind) and training receipt to export (SESSION-EXPORT-BIND) first under D-1220-58 and D-1220-59. Insert shown-card recovery after refresh (DUE-PIN-RECOVERY) before wide Tiny reduction arithmetic (W02-ARITHMETIC). All remain independent. No earlier work needs repeating.

Allow 60 CPU minutes to trace the build 126 refresh, reservation and undo callers and compare invented cases with a moved, deleted, buried or suspended card, stale work and day change. Decide when to rebuild or withhold a claim about counts or the next choice. Require independent evidence for score generation, displayed ID, queue head and count freshness. Stop at unsupported callback ordering, source drift, any missed fault or need for actual inputs. One single-threaded CPU check capped at 275 seconds within five reserved minutes. No retry, app execution, scoring or release. Reassess upon the next CPU assignment and before another 674-minute GPU assignment reduces unstarted coverage from 2,614 to 1,940 minutes.

### D-1220-59 - Bind exports to the final training pass (Agent)

All twelve [synthetic exports](../session-selector/HANDOFF.md#full-export-round-trip-session-export-roundtrip) matched their independent layouts. Six nonzero coefficients vanished from W8 and four files satisfied a second arm. An export reader alone cannot certify training identity. Fresh ranking under D-1219-02 keeps scheduling first under D-1217-11. Four-week GPU shares remain 81.4% accuracy, 12.8% size, 0.7% speed and 5.1% delivery. No change to active training, five unstarted arms, scoring gates, grade stops or device budgets.

Keep [anchored queue lifecycle](../cadence-pack/HANDOFF.md#anchored-queue-lifecycle-due-lifecycle) first and benchmark cache provenance (SESSION-CACHE-BIND) second under D-1220-58. Insert training receipt to export (SESSION-EXPORT-BIND) before wide Tiny reduction arithmetic (W02-ARITHMETIC). The latter remains independent. No earlier work needs repeating.

Allow 60 CPU minutes to bind invented final-pass receipts, exact FP32 tensors, mask and both exports to a separately issued arm. Use the completed receipt bridge, schemas and writer. Reject same-size swaps, stale pass-one inputs and changes that leave W8 bytes intact. Require one single-threaded check capped at 275 seconds within five reserved minutes. Stop on duplicate evidence, missed fault, drift, timeout or need for actual weights. No retry, real data, GPU minutes, scoring, deployment or release. Reassess upon the next CPU assignment and before another 674-minute GPU assignment reduces unstarted coverage from 2,614 to 1,940 minutes.

### D-1220-58 - Test what exported bytes can prove (Agent)

[Small and Tiny inventories](../session-selector/HANDOFF.md#independent-export-inventory-session-export-schema) agree across revisions. Layout alone leaves the mask unresolved. [Native routing](../session-selector/COMPARISONS.md#native-layer-routing-session-native-layers) also depends on the declared preset. [Shift storage](../session-selector/COMPARISONS.md#stored-shift-compatibility-session-native-shift) and [recurrence arithmetic](../w03-parity/HANDOFF.md#tiny-arithmetic-parity-limits-w03-arithmetic) need separate evidence. Fresh ranking under D-1219-02 keeps scheduling first under D-1217-11. Four-week GPU shares remain 81.4% accuracy, 12.8% size, 0.7% speed and 5.1% delivery. No change to the five unstarted training arms, grade stops or device budgets.

1. Full export round trip (SESSION-EXPORT-ROUNDTRIP), 60 CPU minutes. Use the pinned writer on all six masks with invented full-size arrays. Compare complete FP32 and W8 bytes, sizes and decoded values. Determine whether a small nonzero disabled value can disappear or the same bytes fit different arms. Require independent input and identity controls.
2. Anchored queue lifecycle (DUE-LIFECYCLE), 75 CPU minutes. Combine the roster, publication, shown-card, deadline and restore contracts. Compare both consumers with full rebuilds through undo at an unchanged time, late results, reopening with a different prefix and spacing expiry. Reject stale generations and scheduling values reaching the live answer writer. Record remaining runtime requirements.
3. Benchmark cache provenance (SESSION-CACHE-BIND), 60 CPU minutes. Use invented histories and independent issuer controls to detect substitutions after changed source order, grade, split, arguments, source role or bins. Require detection at unchanged event counts. No existing cache access or grade capture.
4. Wide Tiny reduction arithmetic (W02-ARITHMETIC), 45 CPU minutes. Trace 32 residue chains, fused operations, tree order and FP32 and BF16 rounding at bf5c05cd. Use cancellation examples to distinguish reorderings and early rounding. Stop before compilation or any device parity claim.

Allow one single-threaded CPU check per synthetic milestone, five minutes reserved with a 275-second cap. Stop on duplicate evidence, source drift, disagreement, undetected fault, timeout or need for real inputs. No retry, training, scoring, client execution or release. Reassess upon the next CPU assignment and before another 674-minute GPU assignment reduces unstarted coverage from 2,614 to 1,940 minutes.

### D-1220-57 - Derive independent export schemas (Agent)

The [strict reader](../session-selector/HANDOFF.md#strict-export-validator-session-weight-guard) depends on a caller-supplied inventory. The [clock](../session-selector/COMPARISONS.md#non-session-clocks-across-engines-session-native-clock) and [identity](../session-selector/COMPARISONS.md#native-entity-identity-session-native-id) reviews identified independent limits on comparison. [Tiny storage](../live-training/HANDOFF.md#tiny-storage-crossover-t24-storage-crossover) depends on actual reuse. Fresh ranking under D-1219-02 keeps scheduling first under D-1217-11. Four-week GPU shares remain 81.4% accuracy, 12.8% size, 0.7% speed and 5.1% delivery. Preserve grade stops and device budgets.

1. Independent export inventory (SESSION-EXPORT-SCHEMA), 60 CPU minutes. Derive names, shapes, buffer roles and encoding eligibility from isolated storage-free models for all six 98-input masks in both pinned revisions. Include wrong size, 92-input, missing tensor and wrong encoding controls. Allow one single-threaded check capped at 275 seconds within five reserved minutes. Stop on materialized model tensors, mixed imports, disagreement or missed fault. No retry.
2. Native layer routing (SESSION-NATIVE-LAYERS), 30 CPU minutes. Compare the Small and Tiny stream depths, interleaving, omitted mixers and head requirements with build 126 layer selection and weight loading. Stop at an ambiguous plan or unsupported topology.
3. Stored shift compatibility (SESSION-NATIVE-SHIFT), 30 CPU minutes. Compare quantization on read with native time and channel shift storage and recovery, including FP16 scales, tiny values, zeros and repeated encoding. Stop at unresolved precision.
4. Tiny arithmetic parity limits (W03-ARITHMETIC), 30 CPU minutes. Compare generic and exact four-row forward, recomputation and backward expressions for head size 16. Stop where contraction or reduction order depends on compiler output. Record future device prerequisites without claiming parity.

The last three reviews use source alone. Stop each step on duplicate evidence, unavailable or changed source, timeout or need for real inputs. No checkpoint reads, compilation of kernels, training, scoring, native execution or release. Reassess upon the next CPU assignment and before another 674-minute GPU assignment reduces unstarted coverage from 2,614 to 1,940 minutes.

### D-1220-56 - Verify exported weights before native comparisons (Agent)

[History sensitivity](../session-selector/HANDOFF.md#history-level-sensitivity-of-the-scheduling-verdict-session-influence) passed on invented summaries. The [native weight reader](../session-selector/COMPARISONS.md#native-projection-weight-compatibility-session-w8-load) accepts duplicate names. The [replay review](../session-selector/COMPARISONS.md#session-history-after-replay-session-replay-history) and [state review](../session-selector/COMPARISONS.md#native-low-rank-state-compatibility-session-factor-parity) identified separate limits on native comparisons. Fresh ranking under D-1219-02 keeps scheduling first under D-1217-11 and adds independent Tiny storage work. Four-week GPU shares remain 81.4% accuracy, 12.8% size, 0.7% speed and 5.1% delivery. Preserve grade stops and device budgets.

1. Strict export validator (SESSION-WEIGHT-GUARD), 60 CPU minutes. Check invented FP32 and per-row int8 bytes against an independent inventory, shapes and registered mask. Reject duplicate or malformed tensors, nonfinite values, invalid scales and nonzero disabled columns. Separate column 22 from session inputs. Allow one single-threaded check capped at 275 seconds within five reserved minutes. Stop on schema ambiguity, missed fault or rejection of valid evidence. No retry.
2. Non-session clocks across engines (SESSION-NATIVE-CLOCK), 30 CPU minutes. Compare the historical prospective builder with build 126 on elapsed days, cumulative seconds, day offset and daily counters using a subsecond boundary and rollover. Identify required origins. Stop at an unresolvable clock origin. Source only.
3. Native entity identity (SESSION-NATIVE-ID), 30 CPU minutes. Trace allocation order, missing note, deck and preset keys, previews and stored random state in both engines. Stop if seed, mapping or order cannot be established. Source only.
4. Tiny storage crossover (T24-STORAGE-CROSSOVER), 30 CPU minutes. Compare full, indexed and shared snapshots given recovery counts, repeated snapshots, variable record sizes and object overhead. Reconcile with published aggregate examples. Stop on missing counts or disagreement. No migration or timing.

Stop each on duplicate evidence, source drift, timeout or need for real inputs. No model reads, scoring, native execution or release. Reassess upon the next CPU assignment and before another 674-minute GPU assignment reduces unstarted coverage from 2,614 to 1,940 minutes.

### D-1220-55 - Review native state trajectories (Agent)

[Next-card evidence](../session-selector/HANDOFF.md#evidence-for-the-next-card-choice-session-choice-support) allowed both directions in the invented comparison. Fresh ranking under D-1219-02 preserves history-level sensitivity, native projection compatibility and session history after replay in that order. Four-week GPU shares remain 81.4% accuracy, 12.8% size, 0.7% speed and 5.1% delivery. Scheduling remains the priority under D-1217-11. No change to device budgets or grade stops.

Native low-rank state compatibility (SESSION-FACTOR-PARITY) builds on native state precision (SESSION-NATIVE-STATE), factor restoration (SESSION-FACTOR-CHAIN) and scoring revision compatibility (SESSION-REVISION). Compare the historical scorer (7b7a86c7) and build 126 (98489228f) for Small six-bit and Tiny eight-bit factors. Distinguish single writes seeded from scorer state from independent chains through rank changes and restores. Identify the first arithmetic difference and missing evidence for each size. Allow 30 CPU minutes for source inspection. Stop on duplicate evidence, source drift, ambiguous routing, timeout or any need for execution, models or real inputs. No new test, precision selection or scoring. Reassess upon the next CPU assignment and before another 674-minute GPU assignment reduces unstarted coverage from 2,614 to 1,940 minutes.

### D-1220-54 - Compare history features after replay (Agent)

[Queue stability margins](../session-selector/HANDOFF.md#queue-stability-margins-session-queue-margin) established exact perturbation distances on invented near-threshold pools. Fresh ranking under D-1219-02 preserves next-card choice evidence, history-level sensitivity and native projection compatibility in that order. Four-week GPU shares remain 81.4% accuracy, 12.8% size, 0.7% speed and 5.1% delivery. Scheduling remains the priority under D-1217-11. No change to device budgets or grade stops.

Session history after replay (SESSION-REPLAY-HISTORY) builds on the last completed answer (DUE-HISTORY), session history at the answer boundary (SESSION-PREFIX) and native session mask compatibility (SESSION-NATIVE-MASK). Compare build 126 incremental and cold replay with the pinned Python features. Use a worked example with the same final answer and a missing earlier row. Determine the earliest guaranteed agreement of position and recent Again share separately. Distinguish query resets from stored updates and recurrent state. Allow 30 CPU minutes for source inspection. Stop on duplicate evidence, source drift, ambiguous event semantics, timeout or any need for execution, models or real inputs. No new test, scoring or release. Reassess upon the next CPU assignment and before another 674-minute GPU assignment reduces unstarted coverage from 2,614 to 1,940 minutes.

### D-1220-53 - Trace native projection weights (Agent)

[Calibration around due thresholds](../session-selector/HANDOFF.md#calibration-around-due-thresholds-session-cal-margin) showed how pooled bias can conceal local errors in a constructed example. Fresh ranking under D-1219-02 preserves queue margins, next-card choice evidence and history-level sensitivity in that order. Four-week GPU shares remain 81.4% accuracy, 12.8% size, 0.7% speed and 5.1% delivery. Scheduling remains the priority under D-1217-11. No change to device budgets or grade stops.

Native projection weight compatibility (SESSION-W8-LOAD) follows masked projection through training (SESSION-MASK-INVARIANT) and scoring revision compatibility (SESSION-REVISION). Trace the historical scorer and exporter (7b7a86c7) through the build 126 loader and first projection (98489228f). Determine which tensors stay FP32, whether disabled columns retain zero through decoding and transposition, and which defects including repeated names require separate rejection. Publish a source comparison with explicit evidence limits. Allow 30 CPU minutes. Stop on source drift, duplicate evidence, ambiguous layout, timeout or any need for execution or real weights. No scoring admission. Reassess upon the next CPU assignment and before another 674-minute GPU assignment reduces unstarted coverage from 2,614 to 1,940 minutes.

### D-1220-52 - Measure dependence on individual histories (Agent)

[Within-session ranking](../session-selector/HANDOFF.md#ascending-r-discrimination-within-sessions-session-rank-local) supplied a synthetic counterexample to inferring local ranking quality from overall AUC. Fresh ranking under D-1219-02 keeps calibration in progress, then queue stability margins and next-card evidence first. Four-week GPU shares remain 81.4% accuracy, 12.8% size, 0.7% speed and 5.1% delivery. Scheduling remains the priority under D-1217-11. No device budget transfers or grade retries.

History-level sensitivity of the scheduling verdict (SESSION-INFLUENCE) follows scheduling accuracy (SESSION-BOUNDARY-RISK) and decision rules (SESSION-DECISION). Derive the fewest paired histories whose omission could flip each point criterion from sorted margins. Use the live relative loss threshold of −0.05%, nonincreasing boundary loss and nondecreasing boundary AUC. Verify witnesses against exhaustive subsets of invented histories, including overlap between criteria, equality, single-class exclusions, empty subsets and invalid denominators. Keep all histories in the primary report and retain its uncertainty estimates. This diagnostic measures sensitivity to individual histories separately from simulated power and coverage.

Allow 60 CPU minutes including one single-threaded check capped at 275 seconds within five reserved minutes. Stop on duplicate evidence, ambiguous identities, source drift, threshold errors, inconsistent witnesses or timeout. No retries, real inputs, scoring or model reads. Reassess upon the next CPU assignment and before another 674-minute GPU assignment reduces unstarted coverage from 2,614 to 1,940 minutes.

### D-1220-51 - Bound queue changes and observed choice evidence (Agent)

[Reset attribution](../session-selector/HANDOFF.md#session-resets-and-scheduling-loss-session-reset-loss) reconciled opposite contributions on synthetic inputs. The [isolation review](../session-selector/COMPARISONS.md#scoring-lane-isolation-session-lane-isolation) confirmed the single-lane guard for low-rank codecs. No real model or runtime verdict. Both grade stops remain closed. Fresh ranking under D-1219-02 keeps local discrimination and calibration first. Four-week GPU shares remain 81.4% accuracy, 12.8% size, 0.7% speed and 5.1% delivery. Scheduling remains the explicit priority and no device budget transfers to speed work.

1. Queue stability margins (SESSION-QUEUE-MARGIN). On invented fixed pools, determine the smallest independent score movement that can change eligibility, empty status, first choice or top-ten membership. Separate membership from common-card reordering. Check 82%, then 80% and 85%, accounting for float32 thresholds and card-ID ties. Verify explicit witnesses and enumerate small pools including empty queues and equality. Allow 60 CPU minutes. No tolerance selection.
2. Evidence for the next-card choice (SESSION-CHOICE-SUPPORT). On invented histories bind the observed next card to two frozen policy choices at the same prefix. Partition agreement, either choice observed, neither observed and abstentions. Cancel identical choices, leave unobserved outcomes unknown and verify sharp bounds by exhaustive binary assignments. Reject future joins, duplicated outcomes and mismatched prefixes. Allow 45 CPU minutes. No policy, retention or workload verdict.

Each allows one single-threaded check capped at 275 seconds within five reserved minutes. Stop on duplicate evidence, source drift, ambiguous identities, missed controls or timeout. No retries, real data or GPU work. Reassess upon the next CPU assignment and before another 674-minute GPU assignment reduces unstarted coverage from 2,614 to 1,940 minutes.

### D-1220-50 - Distinguish local ranking and calibration (Agent)

[Benchmark reconstruction](../session-selector/HANDOFF.md#benchmark-membership-reconstruction-session-equalize) matched all 240 invented identities. The [training source review](../session-selector/COMPARISONS.md#masked-projection-through-training-session-mask-invariant) leaves inherited column 22 unverified. No real data, deployment or scoring claim. Both grade stops remain closed. Fresh ranking under D-1219-02 keeps session reset attribution and scoring isolation first. Four-week GPU shares remain 81.4% accuracy, 12.8% size, 0.7% speed and 5.1% delivery. Scheduling remains the explicit priority and no device budget transfers to speed work.

1. Ascending R discrimination within sessions (SESSION-RANK-LOCAL). For each history decompose AUC into remembered and forgotten pairs within sessions and between sessions. Reconcile correct, tied and reversed pairs at both clocks. Include a pooled gain hiding a local loss. Verify session boundaries and matched identities. Separate missing clocks and single-class sessions. Allow 60 CPU minutes. Alternative cards still lack observed outcomes.
2. Calibration around due thresholds (SESSION-CAL-MARGIN). Compare signed residuals on both sides of 82%, then 80% and 85%, within two percentage points of each target using the control to fix membership. Keep the two clocks separate. Reconcile overall bias, cancellation and migration across ten bins. Check empty bands and a hidden local deterioration independently. Allow 50 CPU minutes. No tolerance selection.

Each task allows one single-threaded check on invented inputs capped at 275 seconds within five reserved minutes. Stop on duplicate evidence, source drift, ambiguous identities, missed controls or timeout. No retries, real data or GPU work. Reassess upon the next CPU assignment and before another 674-minute GPU assignment reduces unstarted coverage from 2,614 to 1,940 minutes.

### D-1220-49 - Separate benchmark identity and scheduling evidence (Agent)

[Common-source grade capture](../session-selector/HANDOFF.md#common-source-grade-capture-session-grade-capture) stopped during source compilation. There is no numerical verdict. Preserve both grade failures without retries. The [Tiny scheduling review](../session-selector/COMPARISONS.md#tiny-scheduling-adapter-feasibility-session-tiny-port) identified Small-specific architecture, roster and reference assumptions. All four real comparisons remain on hold. Check generated syntax before any independent extraction runs.

Fresh ranking under D-1219-02 keeps benchmark membership reconstruction (SESSION-EQUALIZE) and masked projection through training (SESSION-MASK-INVARIANT) first. Two independent preparations follow.

1. Session resets and scheduling loss (SESSION-RESET-LOSS). Separate the contributions of session resets and intervening events to the equal-history live and boundary loss difference. Use invented timing records with verified identities. Reconcile original denominators, both arms and both clocks. Reject switched timing identities, report missing strata, overlaps and unknown clocks separately. Use the realized gap only for descriptive grouping. Allow 60 CPU minutes including one single-threaded check capped at 275 seconds.
2. Scoring lane isolation (SESSION-LANE-ISOLATION). Review shared state, per-model slots, diagnostics and cleanup for low-rank and integer formats at 7b7a86c7. Record minimum isolation and withhold unproven parallel combinations. Allow 35 minutes of source review without model access.

Stop on ambiguous source, lost identity, missed controls, equivalent evidence, timeout or need for real inputs. No GPU minutes, scoring, training changes or release. Preserve the 2,614-minute reserve. Reassess upon the next CPU assignment and before another 674-minute GPU assignment reduces unstarted coverage below 2,114 minutes.

### D-1220-48 - Trace benchmark membership and masked training columns (Agent)

[Clearing disabled integer codes](../session-selector/HANDOFF.md#mask-safe-compressed-projection-session-w8-mask) preserved active coefficients in the synthetic test. [Mixing source revisions](../session-selector/COMPARISONS.md#training-and-scoring-revision-compatibility-session-revision) could silently change state precision. Keep all four real comparisons on hold. The fresh ranking under D-1219-02 preserves common-source grade capture and Tiny scheduling adapter feasibility, then adds two independent tasks.

1. Benchmark membership reconstruction (SESSION-EQUALIZE). Earlier checks supplied benchmark membership. Trace its generation at 7b7a86c7 through feature filtering and the five temporal test folds on invented histories. Map original identities, compare to independent fold boundaries and record missing provenance. Allow 60 minutes preparation and one single-threaded CPU ticket capped at 275 seconds. No real stores or cache writes.
2. Masked projection through training (SESSION-MASK-INVARIANT). Trace the padded initialization at 5bacb654, projection gradients, optimizer grouping, matrix mixing, decay and continuation state. Distinguish inherited column 22 from session padding. Identify any missing proof before export. Allow 35 minutes of source review without loading checkpoints or running the optimizer.

Stop on ambiguous source, lost identity, missed controls, equivalent evidence, timeout or need for real inputs. No GPU minutes, scoring, training changes or new release. Preserve the separate grade stop. Reassess before assigning the next CPU task and before another 674-minute GPU assignment reduces unstarted coverage below 2,114 minutes.

### D-1220-47 - Preserve session masks and isolate source dependencies (Agent)

The [request validator](../session-selector/HANDOFF.md#scorer-request-integrity-session-request) detected all 62 faults, but the [admission review](../session-selector/COMPARISONS.md#development-admission-decision-session-admission) left all four real comparisons on hold. Tiny sparse reads lose their byte advantage if each partial read also requires a full integrity read. Dense costs remain unknown.

Fresh ranking under D-1219-02 recommended common-source grade capture first. Start with the independent projection question while keeping the earlier grade stop isolated. Four-week GPU shares remain 81.4% accuracy, 12.8% size, 0.7% speed and 5.1% delivery. Compressed weights and the Tiny adapter address size and delivery within scheduling work. No applicable additional speed budget. Preserve 2,614 unstarted GPU minutes. Reassess before the next 674-minute assignment reduces coverage to 1,940 minutes.

1. Mask-safe compressed projection (SESSION-W8-MASK). Determine if clearing integer codes after per-row quantization preserves scales and all active weights for the six masks. Compare with masking first, using invented rows and an FP32 control. Allow 45 minutes of preparation.
2. Training and scoring revision compatibility (SESSION-REVISION). Compare training at 5bacb654 with scoring at 7b7a86c7. Identify a coherent source set for each arm including loader, loss, input shape, label fallback and low-rank implementation. Source review only, 30 minutes.
3. Common-source grade capture (SESSION-GRADE-CAPTURE). Assess whether a new recorder can retain the historical loss expressions, packed order, grades, intermediate values and native reductions together on invented inputs. Include unequal histories, paired arms, subset masks, clipping and representable subnormals. Allow 60 minutes of preparation. Do not retry the stopped consistency test (002788).
4. Tiny scheduling adapter feasibility (SESSION-TINY-PORT). Review the Small runner at bf40393a and specify Tiny checkpoint roles, selector, query construction, membership and output guards. No transfer of Small participants. Source review only, 30 minutes.

One single-threaded CPU ticket capped at 275 seconds each for the synthetic projection and new capture cases. Stop for equivalent evidence, source ambiguity, missed controls, timeout or need for real weights, data, model execution or device access. No training change, scoring, export, native modification or release.

### D-1220-46 - Verify scoring requests and evidence requirements (Agent)

[Screen sensitivity](../session-selector/HANDOFF.md#sensitivity-of-the-live-accuracy-screen-session-power) showed a 52.39% chance of passing at zero true gain in one constructed rare-harm example with 32 histories. The [three source reviews](../session-selector/COMPARISONS.md#single-export-clock-feasibility-session-one-source) left original benchmark membership, native mask equivalence and restoration provenance unresolved. No threshold or roster changes. The fresh ranking under D-1219-02 keeps the 2,614 unstarted GPU minutes. Four-week GPU shares were 81.4% accuracy, 12.8% size, 0.7% speed and 5.1% delivery. Continue the scheduling priority with a separate size and delivery calculation.

1. Scorer request integrity (SESSION-REQUEST). The historical scorer can filter or reorder users and count incomplete rows on restart. Build an independent validator for exact requests and receipts. Allow 60 minutes of preparation and one detached synthetic CPU check capped at 275 seconds. Never invoke the scorer.
2. Shared grade evidence (SESSION-GRADE-SOURCE). Identify where original logits, grade, masks and native reductions coexist before clipping or duplicate removal. Specify minimum future instrumentation. Preserve the failed comparison (002788) without retry.
3. Development admission decision (SESSION-ADMISSION). Record a decision table for Small and Tiny at both clocks. Separate technical evidence from required choices about cohort, precision and calibration. No roster selection.
4. Tiny snapshot read economics (T24-BREAKEVEN). Calculate break-even request costs separately for sparse, dense, partial and full reads. Use published aggregates only. Leave native latency unknown.

Each of the three reviews permits 30 light CPU minutes. Stop on changed or missing sources, equivalent evidence, ineffective controls, timeout or need for real inputs, scoring, compilation or device access. Remove redundant unstarted tasks. No training or scoring changes.

### D-1220-45 - Trace clock inputs and native state formats (Agent)

[Live gain retained](../session-selector/HANDOFF.md#live-gain-retained-without-the-gap-session-retain) passed synthetic arithmetic only. The [calibration review](../session-selector/COMPARISONS.md#calibration-rules-for-full-pass-comparisons-session-cal-scope) found no full-pass tolerance. Keep real scoring on hold. The fresh ranking under D-1219-02 restores three independent CPU preparations after assigning live screen sensitivity (SESSION-POWER). Preserve 2,614 unstarted GPU minutes. Each review permits up to 30 light CPU minutes and zero GPU minutes.

1. Single-export clock feasibility (SESSION-ONE-SOURCE). Trace the [timestamp schema](../DATA_QUALITY.md#dq02-timestamped-review-identity-and-containment), pinned readers, feature and scoring sources for identity, grouping, days, segments, metadata, eligibility, grade, clocks and ordering. Report the first incompatibility or change in what is measured. A single source cannot establish historical training alignment.
2. Native session mask compatibility (SESSION-NATIVE-MASK) stays ready under D-1220-44.
3. Native state precision by size (SESSION-NATIVE-STATE). Map build 126 production routing, defaults, overrides, headers, card and note widths, rank changes and shift quantization to Python formats. Include warm-up, resident and restored state. This covers delivery and size within the scheduling priority. Their four-week GPU shares were 5.1% and 12.8%.

Stop on missing or conflicting sources, equivalent evidence, time cap or a need for data, checkpoints, compilation, execution or app changes. State any missing evidence. No input substitution, precision choice, numerical parity claim or change to existing holds. Remove unstarted reviews if equivalent evidence emerges.

### D-1220-44 - Trace native session mask compatibility (Agent)

[Separate live and scheduling decisions](../session-selector/HANDOFF.md#separate-live-and-scheduling-decisions-session-decision) matched 24 synthetic comparisons. Assigning live gain retained without the gap (SESSION-RETAIN) left two independent CPU preparations. The fresh ranking under D-1219-02 puts calibration rules (SESSION-CAL-SCOPE) ahead of screen sensitivity (SESSION-POWER) because unresolved calibration limits affect scoring eligibility. Add native session mask compatibility (SESSION-NATIVE-MASK) third. This addresses a delivery risk within the scheduling priority for 30 light CPU minutes and zero GPU minutes. Delivery accounts for 5.1% of four-week GPU time. Keep all 2,614 unstarted GPU minutes and existing holds.

The [Python reload check](../session-mask/HANDOFF.md) established the need for explicit masks. For each of the six arms trace the pinned training and exporter sources and build 126 scalar, batched and warm-up paths. Check whether masked projection columns must remain zero from padded initialization through training or whether export enforces the mask. Cite the first missing guarantee and minimum prerequisite for future native testing. A compatible input width alone cannot prove compatibility.

Stop on inaccessible or conflicting sources, equivalent evidence, time cap or a need for weights, data, execution or application changes. Record unknowns explicitly. No build, scoring, app change or release. Remove the unstarted review if equivalent evidence emerges.

### D-1220-43 - Trace calibration rules for full-pass comparisons (Agent)

[Accuracy on changed due decisions](../session-selector/HANDOFF.md#accuracy-on-changed-due-decisions-session-disagree) detected all six synthetic reversals. Assigning separate live and scheduling decisions (SESSION-DECISION) left two independent CPU preparations. The fresh ranking under D-1219-02 keeps live gain retained without the gap (SESSION-RETAIN) and sensitivity of the live accuracy screen (SESSION-POWER) first. Add calibration rules for full-pass comparisons (SESSION-CAL-SCOPE) third. This addresses an open scoring requirement with 30 light CPU minutes and zero GPU minutes. Keep 2,614 unstarted GPU minutes and the existing device holds.

Reconcile the [prior gate](../FACTORY_LIVE_RESERVE.md) with the [matched protocol](../session-selector/COMPARISONS.md) using the frozen protocols and evaluator sources for filtered Tiny (SM226), matched Small (SM231) and causal Small (SM232). For each size and clock, document the benchmark, cohort, matched reference, denominator, raw or clipped recall, pooled absolute bias, ten-bin calibration error, allowed increase and equality rule. Cite the controlling source or identify the exact unresolved decision. Never transfer the pilot tolerance by analogy.

Stop on missing or conflicting authority, equivalent evidence, inaccessible source, time cap or a need for real inputs. Keep unresolved rules open. No threshold selection, scoring, validation or change to existing holds. Remove the unstarted review if equivalent evidence emerges.

### D-1220-42 - Measure live gain retained without the gap (Agent)

[Scheduling context admission](../session-selector/HANDOFF.md#scheduling-context-admission-session-pack-admit) passed on synthetic inputs. Assigning accuracy on changed due decisions (SESSION-DISAGREE) left two independent CPU preparations. The fresh ranking under D-1219-02 puts separate live and scheduling decisions (SESSION-DECISION) first, then live gain retained without the gap (SESSION-RETAIN, 60 CPU minutes), then sensitivity of the live accuracy screen (SESSION-POWER). The new comparison addresses the immediate session priority and uses zero GPU minutes. Keep all 2,614 unstarted GPU minutes and existing evidence holds.

For each size and precision use invented matched triples only. Compute equal-history live losses and share 2,000 paired history draws. Report the two absolute gains over the same no-session control and the history-only loss minus full loss. Divide the history-only gain by the full gain only if the latter is positive with its paired interval strictly above zero. Suppress the fraction if a full control is missing. Test zero, half, greater than full, negative and undefined fractions, unequal histories and rehashed swaps. Require unchanged primary reports.

Stop on mismatch, ineffective injection, source drift, timeout, equivalent evidence or any need for real inputs. No selection, scoring or change to the grade-link and clock requirements. Remove this unstarted task if equivalent evidence emerges.

### D-1220-41 - Measure sensitivity of the live accuracy screen (Agent)

[Wide Tiny normalization](../w02-parity/HANDOFF.md#wide-tiny-normalization-launch-arguments-w02-abi) passed host checks only. Assigning scheduling context admission (SESSION-PACK-ADMIT) left two independent CPU preparations. The fresh ranking under D-1219-02 keeps accuracy on changed due decisions (SESSION-DISAGREE) and separate live and scheduling decisions (SESSION-DECISION) first. Add sensitivity of the live accuracy screen (SESSION-POWER, 60 CPU minutes) third. All three use zero GPU minutes. Keep the 2,614 unstarted GPU minutes and device holds.

Use only invented paired history losses. Estimate the probability that the fixed live loss screen passes under true gains of 0%, 0.05% and 0.10% with 32, 100 and 250 histories. Include symmetric variation and rare harm. Preserve equal history weights, 2,000 paired draws, the two-sided 97.5% interval and the 0.05% minimum improvement. Report simulation uncertainty, verify the estimator against exact binomial calculations for two-point fixtures and include identical-arm and unpaired controls.

Stop on estimator disagreement, ineffective faults, timeout, source drift, equivalent evidence or any need for real inputs. The simulation cannot select a real roster, modify a threshold or authorize scoring. Keep the calibration, grade, clock and precision requirements. No queued task is superseded.

### D-1220-40 - Separate live and scheduling decisions (Agent)

[Joint restoration](../session-selector/HANDOFF.md#joint-scheduling-state-restoration-session-state-restore) matched subsequent writes with explicit prior context. Assigning wide Tiny normalization launch arguments (W02-ABI) left two independent CPU preparations. The fresh ranking under D-1219-02 keeps scheduling context admission (SESSION-PACK-ADMIT) and accuracy on changed due decisions (SESSION-DISAGREE) first. Add separate live and scheduling decisions (SESSION-DECISION, 60 CPU minutes) third. All three use zero GPU minutes. Keep the 2,614 unstarted GPU minutes and existing holds.

Use hand-calculated expectations for synthetic Small and Tiny reports under the [existing protocol](../FACTORY_SESSION_RESERVE.md). Test the inclusive 0.05% relative live improvement, a 97.5% paired interval touching zero, and the strict four-grade and conditional cost limits of 0.5% and 1%. Test ties and regressions for boundary loss and within-history AUC. Include a live-only improvement, a scheduling regression and a blocked case. Withhold judgments when required calibration, format, roster or grade linkage is absent. Do not invent missing calibration limits.

Stop on a false pass, missed fault, source drift, equivalent evidence or any need for real inputs. Preserve the grade-link stop, real readers without verdicts and all scoring restrictions. No queued task is superseded.

### D-1220-39 - Measure accuracy where due decisions change (Agent)

[Completed answers](../session-selector/HANDOFF.md#completed-answers-through-scheduling-probes-session-updates) survived both probe orders on invented inputs. Assigning joint state restoration (SESSION-STATE-RESTORE) left two independent CPU preparations. The fresh ranking under D-1219-02 keeps wide Tiny normalization launch arguments (W02-ABI) and scheduling context admission (SESSION-PACK-ADMIT) first. Add accuracy when scheduling decisions disagree (SESSION-DISAGREE, 60 CPU minutes) third. All three use zero GPU minutes. Keep the 2,614 unstarted GPU minutes and existing holds.

Use matched synthetic Small and Tiny histories at the preceding answer. Split recorded outcomes by whether both arms, neither arm, the history arm alone or the control alone marked the card due. Use 82% first and 80% and 85% as sensitivity checks. Reconcile each group's contribution to the loss change with equal weight per history, observed failures deferred and observed passes made due. Include paired history uncertainty, ties, empty groups and an example where overall loss improves while decisions that change get worse.

Reject membership swaps that preserve counts, future show times, labels from alternative cards and denominator drift. Stop on mismatch, ineffective injection, source drift, equivalent evidence or any need for real inputs. No scoring admission or retention conclusion. Preserve the grade-link stop and all evidence gates. No queued task is superseded.

### D-1220-38 - Check scheduling context before packing probes (Agent)

[Targeted Tiny reads](../live-training/HANDOFF.md#targeted-tiny-snapshot-reads-t24-lookup) reduced sparse read volume at the cost of more requests. Keep full copies for dense updates. Assigning completed-answer integrity (SESSION-UPDATES) left two independent CPU preparations. The fresh ranking under D-1219-02 keeps joint state restoration (SESSION-STATE-RESTORE) and wide Tiny normalization launch arguments (W02-ABI) first. Add scheduling context before packing probes (SESSION-PACK-ADMIT, 60 CPU minutes) third. All three use zero GPU minutes. Keep the 2,614 unstarted GPU minutes and existing holds.

Decide whether the existing eligibility rules suffice before packing paired probes. Use an independent map of completed answers to distinguish new entities from missing prior slots on all five layers. Include a known card moved to an unseen deck or preset, a new sibling, repeated IDs across users and a dormant card. Verify both orders against every mandatory query key, exclusion reason and answer-only write. Reject the entire paired packet when a required probe lacks context. Preserve coverage and cold-start rules.

Stop on mismatch, ineffective injection, source drift, altered updates, equivalent evidence or any need for real inputs. No scoring, model access or new device authorization. No queued task is superseded.

### D-1220-37 - Check wide Tiny normalization launch arguments (Agent)

[Tiny recurrence launch arguments](../w03-parity/HANDOFF.md#tiny-recurrence-launch-arguments-w03-abi) passed both CPU paths. Assigning targeted Tiny reads (T24-LOOKUP) left two independent CPU preparations. The fresh ranking under D-1219-02 keeps completed-answer integrity (SESSION-UPDATES) and joint state restoration (SESSION-STATE-RESTORE) first. Add wide Tiny normalization launch arguments (W02-ABI, 45 CPU minutes) third. Speed has about 1% of four-week GPU time. All three use zero GPU minutes. Keep the 2,614 unstarted GPU minutes and existing holds.

The previous route check used a common dummy address and discarded arguments. Use distinct CPU stand-ins above 32 bits for the pinned bf5c05cd host code. Test 64 channels and four groups in FP32 and BF16 at 128, 129, 511, 512, 513 and 102,600 rows. Require native fallback at 128 and two wide calls otherwise. Check contiguous gradients, shared FP32 scratch, scalar widths and separate affine destinations.

Reject swapped statistics, truncated pointers, scratch substitution, aliasing and wrong dtype. Stop on mismatch, ineffective injection, source drift, equivalent evidence or device dependency. This checks host preparation only. No compilation, timing or device authorization. No queued task is superseded.

### D-1220-36 - Restore a consistent prefix for both scheduling clocks (Agent)

[Restored shifts](../session-selector/HANDOFF.md#restore-previous-answers-across-packed-batches-session-shift-restore) matched with explicit prior context. Assigning Tiny recurrence launch arguments (W03-ABI) left two independent CPU preparations. Four-week GPU shares remain about 81% accuracy, 13% size, 1% speed and 5% delivery. The fresh ranking under D-1219-02 keeps targeted Tiny reads (T24-LOOKUP) and completed-answer integrity (SESSION-UPDATES) first. Add joint state restoration (SESSION-STATE-RESTORE, 60 CPU minutes) third. Preserve the 2,614 unstarted GPU minutes.

The shift fixture ended before write 16. The factor chain tested the rank change separately. Combine both in synthetic snapshots. Compare both FP32 shift slots, matrix, factors and write count for each owner against uninterrupted answer-only processing. Check both query orders and the next update at cuts around writes 15 through 17, separately for six- and eight-bit factors. Include siblings whose note changes rank before the card, dormant cards and reused IDs across users.

Reject components from different generations even if their individual digests match, skipped writes, count drift and wrong owners. Stop on mismatch, ineffective injection, source drift or dependence on weights or device access. Keep cold-start, context and scoring restrictions. No native persistence claim. Withdraw if equivalent evidence appears. No queued task is superseded.

### D-1220-35 - Preserve completed answers through scheduling probes (Agent)

[Complete scheduling inputs](../session-selector/HANDOFF.md#complete-batched-scheduling-inputs-session-encoder) passed with fixed values for 30 answer fields. Assigning previous answers across packed batches (SESSION-SHIFT-RESTORE) left two independent CPU preparations. Four-week GPU shares remain about 81% accuracy, 13% size, 1% speed and 5% delivery. The fresh ranking under D-1219-02 keeps Tiny recurrence launch arguments (W03-ABI) and targeted snapshot reads (T24-LOOKUP) first. Add completed answers through scheduling probes (SESSION-UPDATES, 60 CPU minutes) third. Preserve the 2,614 unstarted GPU minutes.

Use the historical in-memory preprocessing path at 7b7a86c7 on invented reviews. Decide whether all six arms can share one verified completed-answer stream across both clocks. Compare all 98 masked fields by original one-based update identity with the uninterrupted answer-only reference before projection. Include all grades, changed durations, rollover and reset, shared notes, cuts, reversed probe order and changed suffixes. Changing a completed grade or duration must affect the appropriate update without affecting earlier probes.

Reject queries counted as updates, shifted grades or clocks, missing or duplicate writes, resets and mask faults. Stop on mismatch, ineffective injection, source drift or dependence on real inputs, weights or device access. Keep the cold-start, context, clock and metadata restrictions. No model scoring or replay of closed checks. Withdraw if equivalent evidence appears. No queued task is superseded.

### D-1220-34 - Test targeted Tiny snapshot reads (Agent)

[Interrupted replacement](../live-training/HANDOFF.md#safe-replacement-of-shared-tiny-snapshots-t24-commit) preserved sparse savings under a simulated atomic root switch. Keep full copies for dense changes. Assigning complete batched scheduling inputs (SESSION-ENCODER) left two independent CPU preparations. Four-week GPU shares remain about 81% accuracy, 13% size, 1% speed and 5% delivery. The fresh ranking under D-1219-02 keeps previous answers across packed batches (SESSION-SHIFT-RESTORE) and Tiny recurrence launch arguments (W03-ABI) first. Add targeted Tiny snapshot reads (T24-LOOKUP, 60 CPU minutes) third. Preserve the 2,614 unstarted GPU minutes.

The existing reader visits every record to identify its owner. Bind an ordered signed-owner index to the committed root. On invented sparse, dense and alternating four- and eight-point windows, compare single-card, sibling, scattered and full requests with full recovery followed by selection. Include duplicate requests, absent, deleted and reused IDs, rank changes, eviction and prior generations. Require exact card and note bytes, one fetch per distinct touched owner and no access to untouched payloads. Count index, journal and root bytes, retained and replacement maxima, lookup and payload bytes and requests against protected full and shared copies.

Require reduced sparse subset reads and both sparse storage measures below full copies at both windows. Park on mismatch, ineffective wrong-owner, stale-root or touched-record fault, insufficient savings or scope drift. Untouched corruption still requires a full audit. Preserve the newest-first stop. No timing, persistence, native or device claim. Withdraw if equivalent evidence appears. No queued task is superseded.

### D-1220-33 - Verify Tiny recurrence launch arguments (Agent)

[Matched queue scores](../session-selector/HANDOFF.md#match-idle-queue-scores-to-recorded-scheduling-predictions-session-pool-bridge) caught swaps invisible in the due count. Require matching raw scores for the recorded card. Assigning safe Tiny snapshot replacement (T24-COMMIT) left two independent CPU preparations. Four-week GPU shares remain about 81% accuracy, 13% size, 1% speed and 5% delivery. The fresh ranking under D-1219-02 keeps complete batched scheduling inputs (SESSION-ENCODER) and previous answers across packed batches (SESSION-SHIFT-RESTORE) first. Add Tiny recurrence launch arguments (W03-ABI, 60 CPU minutes) third. Preserve the 2,614 unstarted GPU minutes.

The earlier [route check](../../scripts/check_w03_route.py) bypassed the actual arguments. Verify the length limit set by the pinned trainer at bf5c05cd and restoration of the previous context. Use inert CPU stand-ins for allocations, streams and launches. Cover all 30 carried lengths through 65,516, plus 31, 32, 33, 383 and 384. Compare the generic and exact four-row routes against their kernel signatures. Check batch and head grid, 16 by 16 and 16 by 4 blocks, integer lengths and checkpoint counts, operand types, detached state, saved checkpoints and six distinct gradient destinations.

Inject swapped or truncated pointers above 32 bits, incorrect geometry, a bad limit and a missing gradient. Park on mismatch, ineffective injection, source drift or a device requirement. No compilation, GPU, timing or parity claim. Keep the existing device budget hold. Withdraw if equivalent evidence appears. No queued task is superseded.

### D-1220-32 - Restore previous answers across packed batches (Agent)

[Packed query ownership](../session-selector/HANDOFF.md#previous-answer-ownership-through-packed-queries-session-shift-select) matched with prior context. Cold starts and cuts without context remain ineligible. Assigning matched queue scores (SESSION-POOL-BRIDGE) left two independent CPU preparations. Four-week GPU shares remain about 81% accuracy, 13% size, 1% speed and 5% delivery. The fresh ranking under D-1219-02 keeps safe replacement of shared Tiny snapshots (T24-COMMIT) and complete batched scheduling inputs (SESSION-ENCODER) first. Add previous answers across packed batches (SESSION-SHIFT-RESTORE, 60 CPU minutes) third. Preserve the 2,614 unstarted GPU minutes.

Three prior rows covered every entity in the fixture. A dormant card may need a much older answer. Compare stored shifts for each history, layer and entity against uninterrupted synthetic reads without replaying earlier answers. Include dormant cards, sibling notes, overlapping IDs, unequal histories, both query orders, padding and cuts before and between queries. Require exact ownership on five layers, exact eight-bit shift reads for both mixers on card and note, and unchanged true updates.

Reject missing, stale and cross-user slots, duplicate writes and cold probe starts. Stop on mismatch, ineffective fault, source drift or weight or device dependence. No native persistence claim, scoring or change to training. Withdraw if equivalent evidence appears. No queued task is superseded.

### D-1220-31 - Check complete batched scheduling inputs (Agent)

[Tiny gradients across capture boundaries](../w03-parity/HANDOFF.md#tiny-gradients-across-capture-boundaries-w03-seams) passed on the CPU. Retain the gradient controls because forward outputs missed the deliberate detach. Assigning previous-answer ownership (SESSION-SHIFT-SELECT) left two independent CPU preparations. Four-week GPU shares remain about 81% accuracy, 13% size, 1% speed and 5% delivery. The fresh ranking under D-1219-02 keeps matched queue scores (SESSION-POOL-BRIDGE) and safe replacement of shared Tiny snapshots (T24-COMMIT) first. Add complete batched scheduling inputs (SESSION-ENCODER, 60 CPU minutes) third. Preserve the 2,614 unstarted GPU minutes.

The earlier [adapter](../session-selector/HANDOFF.md#paired-query-adapter-session-adapter) used one prefix. Combine the clock, prefix, mixed metadata and mask checks across histories. Compare all 24 ordinary fields, six session fields and 68 identity and day features together against independent scalar references at the previous answer and identifiable question times. Vary batch width, order, rollover, 30-minute reset, missing metadata and future suffixes across all six masks. Preserve true updates and frozen prefixes.

Reject clock, field, identity and mask swaps. Stop on mismatch, missed fault, source drift or a need for weights or real inputs. No scoring, device access or change to the running training. Withdraw if equivalent evidence appears. No queued task is superseded.

### D-1220-30 - Test safe replacement of shared Tiny snapshots (Agent)

[Shared Tiny records](../live-training/HANDOFF.md#shared-tiny-records-t24-shared) passed the sparse storage screen at both window sizes. Keep full copies for dense updates. Assigning Tiny gradients across capture boundaries (W03-SEAMS) left two independent CPU preparations. Four-week GPU shares remain about 81% accuracy, 13% size, 1% speed and 5% delivery. The fresh ranking under D-1219-02 keeps previous-answer ownership (SESSION-SHIFT-SELECT) and matched queue scores (SESSION-POOL-BRIDGE) first. Add safe replacement of shared Tiny snapshots (T24-COMMIT, 60 CPU minutes) third. Preserve the 2,614 unstarted GPU minutes.

The first check assumed uninterrupted replacement. On invented sparse, dense and alternating updates at four and eight retained points, interrupt each record write, manifest publication, root switch and reclamation stage in a simulated store. Restart from committed roots only. Require byte-exact recovery of the entire old or new window, idempotent cleanup and no unreachable records. Include journal and root bytes in retained and peak costs against equally protected full copies.

Park on partial recovery, missed fault, source drift or lost sparse savings. Report dense overhead separately. Preserve the stopped reverse check. No real inputs, native edits, filesystem durability claims or deployment. Withdraw if superseded. No queued task is superseded.

### D-1220-29 - Match idle queue scores to recorded scheduling predictions (Agent)

[Matched scheduling uncertainty](../session-selector/HANDOFF.md#scheduling-accuracy-at-matched-review-times-session-boundary-risk) passed on synthetic inputs. Assigning shared Tiny records (T24-SHARED) left two independent CPU preparations. Four-week GPU shares remain about 81% accuracy, 13% size, 1% speed and 5% delivery. The fresh ranking under D-1219-02 keeps Tiny gradients across capture boundaries (W03-SEAMS) and previous-answer ownership (SESSION-SHIFT-SELECT) first. Add matched queue and scheduling scores (SESSION-POOL-BRIDGE, 60 CPU minutes) third. Preserve the 2,614 unstarted GPU minutes.

The [pool reader](../../scripts/session_pool.py) verifies the queue separately from the scheduling report. On invented inputs for both primary sizes and format policies, freeze prefix membership and the last completed event for each card before revealing the next review. Pin role, format, history, prefix, time grid and frames independently. Match the actual repeated card by event and card. Require exact agreement between raw zero-offset recall and its previous-answer prediction. Preserve unknown-card and overlap exclusions. Test divergent suffixes with the same prefix. Independently reconstruct fixed and moving ranks and count transitions at 82%, 80% and 85%.

Reject a rehashed zero-time score swap that preserves counts, wrong ownership after a repeat, arm, format or clock substitutions and future membership. Stop on mismatch, ineffective control, equivalent evidence, source drift or a need for real scoring or device access. Never infer alternative-card outcomes. Withdraw if superseded. No queued task is superseded.

### D-1220-28 - Trace previous-answer ownership through packed queries (Agent)

[Remaining session clocks](../session-selector/HANDOFF.md#remaining-session-clocks-session-full-clock) passed on synthetic inputs. Assigning scheduling accuracy at matched review times (SESSION-BOUNDARY-RISK) left two independent CPU preparations. Four-week GPU shares remain about 81% accuracy, 13% size, 1% speed and 5% delivery. The fresh ranking under D-1219-02 puts shared Tiny records (T24-SHARED) and Tiny gradients across capture boundaries (W03-SEAMS) first. Add previous-answer ownership through packed queries (SESSION-SHIFT-SELECT, 60 CPU minutes) third. Preserve the 2,614 unstarted GPU minutes.

[Previous-answer shift storage](../session-selector/HANDOFF.md#previous-answer-shift-storage-session-shift) used supplied positions. Check whether the [pinned batch builder](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090/rwkv/prepare_batch.py#L182-L192) can insert paired probes safely or requires prior context. Compare actual gather, skip and previous-answer indices and sentinel reads against an independent map of completed answers. Use invented histories with shared notes, reused IDs, padding, cold and warm starts, both probe orders, a cut on a known entity and the following true update.

Reject cross-owner reads, probe writes, padding and index faults. Stop on mismatch, unsupported context, missed fault, equivalent evidence, source drift or a need for weights or device access. Keep scoring on hold. Withdraw if superseded. No queued task is superseded.

### D-1220-27 - Compare scheduling accuracy at matched review times (Agent)

[Wide Tiny addresses](../w02-parity/HANDOFF.md#wide-tiny-normalization-addresses-w02-address) passed on the pinned formulas. Assigning remaining session clocks (SESSION-FULL-CLOCK) left two independent CPU preparations. The fresh ranking under D-1219-02 adds scheduling accuracy at matched review times (SESSION-BOUNDARY-RISK, 60 CPU minutes) ahead of shared Tiny records (T24-SHARED) and Tiny gradients across capture boundaries (W03-SEAMS). Four-week GPU shares remain about 81% accuracy, 13% size, 1% speed and 5% delivery. Preserve the 2,614 unstarted GPU minutes.

The [paired reports](../session-selector/HANDOFF.md#matched-reports-from-scoring-files-session-score-report) give intervals only for live loss. The [clock comparison](../session-selector/HANDOFF.md#small-gap-effects-at-both-clocks-session-gap-clock) showed a reversal caused by membership in invented examples. Compare history against no session for Small and Tiny in each format. Separate full live, matched live and matched previous-answer estimates. Use common paired history draws for clipped LogLoss, within-history raw AUC with half credit for ties, pooled absolute bias and ten-bin calibration. Compare against exhaustive arithmetic on unequal synthetic histories. Include a reversal and single-class exclusions. Report undefined draws and withhold unsupported intervals.

Stop on changed keys or masks, clock swaps, mismatched denominators, missed faults, source drift, equivalent evidence or any real input requirement. Preserve sparse stops and the failed grade-link check. No real scoring, tolerance selection or model verdict. Withdraw if superseded. No queued task is superseded.

### D-1220-26 - Check the remaining session clocks (Agent)

[Small gap effects at both clocks](../session-selector/HANDOFF.md#small-gap-effects-at-both-clocks-session-gap-clock) passed on synthetic inputs. Assigning wide Tiny addresses (W02-ADDRESS) left two independent CPU preparations. The fresh ranking under D-1219-02 adds remaining session clocks (SESSION-FULL-CLOCK, 60 CPU minutes) ahead of shared Tiny records (T24-SHARED) and Tiny gradients across capture boundaries (W03-SEAMS). Four-week GPU shares remain about 81% accuracy, 13% size, 1% speed and 5% delivery. Preserve the 2,614 unstarted GPU minutes.

The [optional controls](../session-selector/COMPARISONS.md) have identity checks but lack descriptive paired reports. Compare full-input Small (SM234-STOCK) to Small gap and history (SM238-BOTH) for the remaining clocks. Compare full-input Tiny (SM226-STOCK) to Tiny history (SM239-HISTORY) for the gap and remaining clocks together. Use unequal synthetic histories, both format policies and all four combinations of control availability. Check full live, matched live and matched previous-answer losses with paired draws and an independent reference. An absent control must suppress only its comparison. Primary results must stay unchanged.

Reject substituted no-session controls, order, coverage or clock changes and replacement after verification. Stop on mismatch, ineffective injection, source drift, equivalent evidence or any real input requirement. No scoring admission or precision choice. Withdraw if superseded. No queued task is superseded.

### D-1220-25 - Verify Tiny gradients across capture boundaries (Agent)

[Matched reports from scoring files](../session-selector/HANDOFF.md#matched-reports-from-scoring-files-session-score-report) passed on synthetic inputs. Assigning the Small gap comparison (SESSION-GAP-CLOCK) left two independent CPU preparations. Four-week GPU shares remain about 81% accuracy, 13% size, 1% speed and 5% delivery. The fresh ranking under D-1219-02 preserves wide Tiny addresses (W02-ADDRESS) and shared Tiny records (T24-SHARED) as the first two priorities. Add Tiny gradients across capture boundaries (W03-SEAMS, 60 CPU minutes) third. Preserve 2,614 unstarted GPU minutes.

The [four-head collector](../w03-parity/HANDOFF.md#four-head-tiny-collector-w03-stream) used invented output bytes. Check whether it can preserve full-sequence gradients from the pinned CPU recurrence with four distinct synthetic heads, detached initial state, interior skips, padded tails and active losses across rows 32 and 4,096. Compare six gradients and ten field digests against independently sliced captures. Require an interior detach to alter an earlier gradient while preserving forward output. Reject head swaps and nonzero padding gradients.

Stop on mismatch, missed fault, source drift, equivalent evidence, paired captures above 128 MiB or device dependence. Keep the device budget hold and the stopped reverse snapshot test intact. Withdraw if superseded. No queued task is superseded.

### D-1220-24 - Separate Small gap effects at both clocks (Agent)

[Previous-answer shift storage](../session-selector/HANDOFF.md#previous-answer-shift-storage-session-shift) passed with supplied indices. Assigning matched reports from scoring files (SESSION-SCORE-REPORT) left two independent CPU preparations. The fresh ranking under D-1219-02 puts separate Small gap effects at both clocks (SESSION-GAP-CLOCK, 60 CPU minutes) first because the four-arm comparison covers live loss only. Wide Tiny addresses (W02-ADDRESS) and shared Tiny records (T24-SHARED) follow. Four-week GPU shares remain about 81% accuracy, 13% size, 1% speed and 5% delivery. Preserve the 2,614 unstarted GPU minutes.

Compare four invented Small arms under each format policy. Match question time and previous-answer loss on the boundary-eligible keys. Keep the full live reference separate. Use common paired history draws to measure absolute gap effects with and without history and their interaction. Include a case where membership alone reverses the apparent clock effect. Require independent arithmetic agreement and reject swapped gap arms, clock leakage, mismatched masks or missing rows.

Stop on discrepancies, ineffective faults, source drift, equivalent evidence or any real input requirement. All contrasts stay descriptive. No scoring admission, grade retry or format selection. Withdraw if superseded. No queued task is superseded.

### D-1220-23 - Verify matched reports from scoring files (Agent)

[Scoring packet identity](../session-selector/HANDOFF.md#scoring-packet-identity-session-score-pins) passed on synthetic inputs. Assigning previous-answer shift storage (SESSION-SHIFT) left two independent CPU preparations. The fresh ranking under D-1219-02 puts matched reports from scoring files (SESSION-SCORE-REPORT, 60 CPU minutes) ahead of wide Tiny normalization addresses (W02-ADDRESS) and shared Tiny records (T24-SHARED). Four-week GPU use remains about 81% accuracy, 13% size, 1% speed and 5% delivery. Preserve the 2,614 unstarted GPU minutes.

The packet verifier uses placeholder files. The [streaming reader](../../scripts/session_report_stream.py) trusts independently supplied hashes of joined predictions. Deliver one synthetic adapter from verified live and boundary files through the actual join and streaming reader. Batch the primary Small and Tiny pairs, testing reference and low-rank formats separately. Compare matched counts, loss, AUC, calibration and paired intervals against an independent reference.

Reject valid-looking file replacement after verification, cross-size or clock swaps and changed source masks. Discard partial reports. Stop on mismatch, ineffective injection, missed fault, source drift, equivalent evidence or any real input requirement. No scoring admission, grade retry or format selection. Withdraw if superseded. No queued task is superseded.

### D-1220-22 - Verify previous-answer shift storage (Agent)

[Benchmark membership](../session-selector/HANDOFF.md#benchmark-membership-session-mask-bind) passed on synthetic inputs. Assigning scoring packet identity (SESSION-SCORE-PINS) left two independent CPU preparations. The fresh ranking under D-1219-02 puts previous-answer shift storage (SESSION-SHIFT, 45 CPU minutes) ahead of wide Tiny normalization addresses (W02-ADDRESS) and shared Tiny records (T24-SHARED). Four-week GPU use remains about 81% accuracy, 13% size, 1% speed and 5% delivery. Preserve the 2,614 unstarted GPU minutes.

The earlier slot test used placeholder shift arithmetic. The factor chain covered matrices. Use isolated historical shift functions at `7b7a86c7` on invented FP32 vectors for card and shared note, both mixer roles. Compare to an independent scalar reference with explicit previous selections, unequal scales, ties, zeros, underflow and cold self selections. Compare uninterrupted answers with duplicated and permuted skipped live and boundary probes and with restored previous vectors at a split.

Require byte-exact next true reads, unchanged inputs and rejection of wrong owner, scale, self coding or probe-as-update faults. Stop on ambiguous split semantics, drift, discrepancy, missed or ineffective fault, equivalent evidence or model or device dependency. No real data, scoring admission, grade retry or policy change. Withdraw if superseded. No queued task is superseded.

### D-1220-21 - Bind scoring packets to trained endpoints (Agent)

[Queue candidate identities](../cadence-pack/HANDOFF.md#queue-candidate-identities-due-roster) passed on synthetic inputs. Assigning benchmark membership (SESSION-MASK-BIND) left two independent CPU preparations. The fresh ranking under D-1219-02 puts scoring packet identity (SESSION-SCORE-PINS, 45 CPU minutes) ahead of wide Tiny normalization addresses (W02-ADDRESS) and shared Tiny records (T24-SHARED). Four-week GPU use remains about 81% accuracy, 13% size, 1% speed and 5% delivery. Preserve the 2,614 unstarted GPU minutes.

The [comparison specification](../session-selector/COMPARISONS.md) requires proof that each output used the intended training endpoint. Deliver one synthetic verifier covering six required roles and both optional controls. Before reduction, bind independent original endpoint records, checkpoint and feature mask, scorer revision, observed card and note routes and ordered output hashes. Test the reference format separately from each size's low-rank format.

Reject role swaps, preset fallback, mixed precision, source drift and rehashed result swaps against original pins. Stop on mismatch, ineffective injection, missed fault, equivalent evidence or any real input requirement. No scoring admission, grade retry or format selection. Withdraw if superseded. No queued task is superseded.

### D-1220-20 - Authenticate benchmark membership (Agent)

[Sparse coverage](../session-selector/HANDOFF.md#sparse-scheduling-coverage-session-coverage) checked predictions against a fixed source. After assigning queue candidate identities (DUE-ROSTER), two independent CPU preparations remained. The fresh ranking under D-1219-02 puts benchmark membership (SESSION-MASK-BIND, 45 CPU minutes) ahead of wide Tiny normalization addresses (W02-ADDRESS) and shared Tiny records (T24-SHARED). Four-week GPU use remains about 81% accuracy, 13% size, 1% speed and 5% delivery. Preserve the 2,614 unstarted GPU minutes.

The [ranking reader](../../scripts/session_rank_stream.py) trusts benchmark membership in its supplied manifest. Use an independent source digest from the [join](../../scripts/session_join.py) and bind the roster order, masks, grades, cards, previous occurrences, substitutions and reasons before consuming invented predictions. Exchange benchmark membership between two first-seen cards with the same passing grade and different scores. Retain both packet hashes, counts and reasons. Include separate paired rows with both outcomes.

Require the unguarded reference to change and the guarded path to reject the altered source before reduction. Also reject a matching rewrite of source and packets against original pins. Preserve valid results, release each consumed history and retain both sparse stops. Stop on mismatch, ineffective injection, missed fault, retained prior block or equivalent evidence. No scoring, grade linkage retry, admission or policy change. Withdraw if superseded. No queued task is superseded.

### D-1220-19 - Bind refreshes to exact candidate IDs (Agent)

[Tiny gradient copies](../w03-parity/HANDOFF.md#tiny-gradient-copies-w05-grad-flow) found no explicit copy at either CPU boundary. After assigning sparse scheduling coverage (SESSION-COVERAGE), two independent CPU preparations remained. The fresh ranking under D-1219-02 puts queue candidate identities (DUE-ROSTER, 45 CPU minutes) ahead of wide Tiny normalization addresses (W02-ADDRESS) and shared Tiny records (T24-SHARED). Four-week GPU use remains about 81% accuracy, 13% size, 1% speed and 5% delivery. Preserve the 2,614 unstarted GPU minutes.

The earlier publication check (DUE-PUBLISH) assumed fixed positions and trusted tags. For four invented cards, compare independently permuted score and target batches against a full rebuild at 82%. Include a tie and a same-size candidate replacement under unchanged answer, deck and generation. Require the replacement to preserve the count while changing the first choice.

Require identical eligible IDs, order and count for valid permutations. Withhold delayed, duplicate, missing and mixed fragments until complete and consistent. Stop on discrepancy, ineffective negative control, equivalent evidence or any need for native work. No app execution, private inputs or desktop parity claim. Withdraw if superseded. No queued task is superseded.

### D-1220-18 - Recover Tiny snapshots from shared records (Agent)

After [Tiny recurrence indexing](../w03-parity/HANDOFF.md#tiny-recurrence-indexing-w03-index) passed on CPU, assigning Tiny gradient copies (W05-GRAD-FLOW) left two independent tasks. The fresh ranking under D-1219-02 keeps sparse scheduling coverage (SESSION-COVERAGE) and wide Tiny normalization addresses (W02-ADDRESS) first, then adds shared Tiny records (T24-SHARED, 45 CPU minutes). Four-week GPU use remains about 81% accuracy, 13% size, 1% speed and 5% delivery. Preserve the 2,614 unstarted GPU minutes.

[Forward patches](../live-training/HANDOFF.md#tiny-snapshot-retention-t24-retention) saved space on sparse histories but needed up to seven patch reads. Compare direct manifests of immutable records with full copies and the published forward costs. Count serialized records, manifests, peak replacement bytes and total writes. Require 532 byte-exact restores across 25 sparse and 25 dense states at four and eight retained points. Require zero dependencies on earlier manifests and zero unreachable records after pruning.

Prove each fault changed the live store and reject missing, damaged and exchanged records. Stop on mismatch, ineffective injection, missed fault or equivalent evidence. Park if neither sparse window beats full copies on both retained and replacement bytes. Preserve the failed reverse check. No real data, native change, timing or device use. Withdraw the unstarted check if superseded. No queued task is superseded.

### D-1220-17 - Check wide Tiny normalization addresses (Agent)

The [newest-first snapshot test](../live-training/HANDOFF.md#newest-first-tiny-snapshots-t24-reverse) stopped on an ineffective deletion. Its injector correction is untested. Preserve the stop and withhold a comparison verdict. After assigning Tiny recurrence indexing (W03-INDEX), two independent CPU preparations remained. The fresh ranking under D-1219-02 keeps Tiny gradient copies (W05-GRAD-FLOW) and sparse scheduling coverage (SESSION-COVERAGE) first, then adds wide Tiny normalization addresses (W02-ADDRESS, 45 CPU minutes). Four-week GPU time remains about 81% accuracy, 13% size, 1% speed and 5% delivery. Preserve the 2,614 unstarted GPU minutes.

Earlier arithmetic and dispatch checks leave cross-channel addressing untested. Extract the [wide normalization expressions](../../rwkv/model/exact_group_norm.py) at `bf5c05cd` without compiling. Compare 64 channels and four groups at 128, 129, 511, 512, 513 and 102,600 rows. Verify all 4,096 partial slots, the 32 residues per tree and the group used to read mean and reciprocal standard deviation. Require wrong block axis, channel stride, group boundary and partial alias mutations to fail.

Stop on source drift, ambiguous extraction, missed faults, mismatch or equivalent evidence. Keep device work closed. Withdraw unused preparation if superseded. No queued task is superseded.

### D-1220-16 - Identify sparse scheduling coverage before scoring (Agent)

After assigning newest-first Tiny snapshots (T24-REVERSE), two CPU preparations remained. The fresh ranking under D-1219-02 keeps Tiny recurrence indexing (W03-INDEX) and Tiny gradient copies (W05-GRAD-FLOW) first, then adds sparse scheduling coverage (SESSION-COVERAGE, 45 CPU minutes). Four-week GPU time remains about 81% accuracy, 13% size, 1% speed and 5% delivery. Preserve the 2,614 unstarted GPU minutes.

The [ranking reader](../../scripts/session_rank_stream.py) requires events at both clocks for every history. The [streaming report](../../scripts/session_report_stream.py) also requires a defined AUC comparison at each clock. Use independent invented clocks to count histories with live labels but no eligible boundary pair, single-class outcomes and fully paired controls before reading arm outputs. Detect a missing eligible prediction and exchanged exclusion reasons even at unchanged totals.

Keep the existing report strict and withhold verdicts on undefined endpoints. Stop on mismatch, missed injection or equivalent evidence. No real coverage rule, scoring, grade linkage or model changes. Withdraw the unstarted check if superseded. No queued task is superseded.

### D-1220-15 - Trace Tiny gradient copies in the carried path (Agent)

After assigning streaming paired recall (SESSION-REPORT-STREAM), two CPU preparations remained. The fresh ranking under D-1219-02 keeps newest-first Tiny snapshots (T24-REVERSE) and Tiny recurrence indexing (W03-INDEX) first, then adds Tiny gradient copies (W05-GRAD-FLOW, 45 CPU minutes). Four-week GPU time remains about 81% accuracy, 13% size, 1% speed and 5% delivery. Preserve the 2,614 unstarted GPU minutes.

The [layout check](../w03-parity/HANDOFF.md#tiny-backward-memory-layout-w05-layout) priced a hypothetical padded FP32 copy at nearly 16 MiB. Trace the [carried equations](../../scripts/state_carry_train.py) at `bf5c05cd` using invented CPU tensors and autograd hooks from the output projection through the gate, bonus and normalization to the recurrence boundary. Record incoming strides, storage sharing and bytes copied at both contiguous conversions. Compare packed and padded upstream gradients at 128, 129 and a partial-tile length in FP32 and BF16. Require deliberately padded direct controls to force detected copies.

Stop on source drift, ambiguous backend assumptions, missed controls or equivalent evidence. Keep real inputs, native kernels, device and timing work closed. Withdraw the unstarted check if superseded. No queued task is superseded.

### D-1220-14 - Check Tiny recurrence indexing before compilation (Agent)

After assigning mixed metadata through encoding (SESSION-META-PIPE), two CPU preparations remained. The fresh ranking under D-1219-02 keeps streaming paired recall (SESSION-REPORT-STREAM) and newest-first Tiny snapshots (T24-REVERSE) first, then adds Tiny recurrence indexing (W03-INDEX, 60 CPU minutes). Four-week GPU time remains about 81% accuracy, 13% size, 1% speed and 5% delivery. Preserve the 2,614 unstarted GPU minutes.

The [dispatch and capture checks](../w03-parity/HANDOFF.md) leave a gap between selecting the intended implementation and comparing its output. The [source transformation](../../scripts/gpu_row_tiles.py) rewrites 32-channel expressions for 16-channel heads. Inspect the generated generic and exact four-row mappings at `bf5c05cd` without compiling. Compare with independent CPU indices for two batches, four heads and 31, 32, 33 and 65,516 steps. Check unique state and checkpoint writes, partial tiles and separate 16-lane reductions within each warp. Require deliberate stride, shuffle-width and tail errors to fail.

Stop on ambiguity, collision, missed faults, source drift, equivalent evidence or device dependence. No timing, device or training changes. Withdraw unstarted work if superseded. No queued task is superseded.

### D-1220-13 - Keep the newest Tiny recovery point complete (Agent)

After assigning the four-head Tiny collector (W03-STREAM), two CPU preparations remained. The fresh ranking under D-1219-02 keeps mixed metadata through encoding (SESSION-META-PIPE) and streaming paired recall (SESSION-REPORT-STREAM) first, then adds newest-first Tiny snapshots (T24-REVERSE, 60 CPU minutes). Four-week GPU time remains about 81% accuracy, 13% size, 1% speed and 5% delivery. Preserve the 2,614 unstarted GPU minutes.

The [rolling snapshot check](../live-training/HANDOFF.md#tiny-snapshot-retention-t24-retention) saved space on sparse histories with multiple recovery points but required up to seven patches. Check whether a complete newest point with reverse patches avoids that replay and expired dependencies at an acceptable write cost. Compare retained bytes, peak replacement bytes, cumulative bytes written and recovery depth at four and eight retained points. Use invented sparse, dense and alternating updates with shared notes, deletion, reappearance and rank changes. Treat dense updates as a fallback control only. Keep full copies for single points.

Require exact recovery after pruning and rejection of missing or corrupt links. Stop at equivalent evidence, failure or native changes. Keep the existing writer and device gates. Withdraw the unstarted check if superseded. No queued task is superseded.

### D-1220-12 - Compare four Tiny heads within the capture limit (Agent)

After assigning Tiny snapshot retention (T24-RETENTION), two CPU preparations remained. The fresh ranking under D-1219-02 adds the four-head Tiny collector (W03-STREAM, 60 CPU minutes), then keeps mixed metadata through encoding (SESSION-META-PIPE) and streaming paired recall (SESSION-REPORT-STREAM). Four-week GPU time remains about 81% accuracy, 13% size, 1% speed and 5% delivery. Preserve the 2,614 unstarted GPU minutes.

The [one-head collector](../w03-parity/HANDOFF.md#full-length-comparison-harness-w03-harness) counted 37,741,184 bytes for its largest pair. Scaling all ten fields to four heads would require 150,964,736 bytes against a 134,217,728-byte ceiling. Use invented distinct heads and time blocks. Compare output, retained rows, split and final state and all six input gradients with independent small full-buffer digests. Preserve ordering, finiteness, padding and backing storage checks. Reject swapped heads, dropped or repeated blocks, seam corruption and oversized backing allocations.

Stop on any missed fault, storage overrun, equivalent evidence or device dependence. No recurrence, actual gradients, timing or GPU work. Withdraw the unstarted check if superseded. No existing task is displaced from scope.

### D-1220-11 - Preserve mixed metadata through encoding (Agent)

After assigning Tiny backward memory layout (W05-LAYOUT), two CPU preparations remained. The fresh ranking under D-1219-02 keeps Tiny snapshot retention (T24-RETENTION) first, adds mixed metadata through encoding (SESSION-META-PIPE, 60 CPU minutes), then keeps streaming paired recall (SESSION-REPORT-STREAM). Four-week GPU time remains about 81% accuracy, 13% size, 1% speed and 5% delivery. Leave all 2,614 unstarted GPU minutes intact.

The [metadata and identity checks](../session-selector/HANDOFF.md) established separate reader, join and encoding behavior. Connect the synthetic reader and exact integer joins to the batch encoder in isolation. Compare all 68 columns against literal mappings for repeated missing cards, shared keys and IDs above 2^53. Preserve missing flags. Stop on ambiguous lineage, collisions, changed features or production dependencies. No access to real data, scoring or training changes. Historical assignment and clock identity remain open. Withdraw the unstarted check if equivalent evidence emerges.

### D-1220-10 - Report paired recall one history at a time (Agent)

After assigning stateful factor storage (SESSION-FACTOR-CHAIN), two independent CPU preparations remained. A fresh ranking under D-1219-02 keeps Tiny backward memory layout (W05-LAYOUT) and Tiny snapshot retention (T24-RETENTION) first. Add one independent paired recall report (SESSION-REPORT-STREAM, 60 CPU minutes).

The four-week GPU split remains about 81% accuracy, 13% size, 1% speed and 5% delivery. The [small report](../../scripts/session_report.py) retains event tables and calls an exhaustive AUC reference. The [streaming rank reader](../../scripts/session_rank_stream.py) omits loss and calibration. Combine both clocks, raw ranking scores, clipped loss, calibration bins by metadata source and paired live intervals. Compare invented small cases with the references and check that earlier event blocks are released across histories of unequal lengths.

Stop at coverage ambiguity, disagreement, quadratic ranking in the streaming path or retained prior blocks. Keep grade linkage, verdict, real scoring and device work closed. No existing GPU work changes. Withdraw unstarted work if equivalent evidence emerges.

### D-1220-09 - Account for retained Tiny snapshots (Agent)

After assigning primary recall comparison (SESSION-PRIMARY), two independent CPU preparations remained. A fresh ranking under D-1219-02 keeps stateful factor storage (SESSION-FACTOR-CHAIN) and Tiny backward memory layout (W05-LAYOUT) first. Add one independent Tiny snapshot retention assessment (T24-RETENTION, 60 CPU minutes).

The four-week GPU split remains about 81% accuracy, 13% size, 1% speed and 5% delivery. The earlier [snapshot replay](../live-training/HANDOFF.md) assumed an existing base. Determine when independent snapshots or retained bases plus patches use fewer bytes for the same recovery points. Include shared notes, rank changes, deletion and expiry on invented histories. Account for retained bytes, peak replacement bytes and replay depth. Recover every retained point byte for byte after pruning and reject broken dependencies.

Stop at equivalent evidence, recovery failure or any need to change a native format. Leave the eight-bit writer, device budgets, training reserve and scoring gates unchanged. Withdraw unstarted work if superseded.

### D-1220-08 - Assess Tiny backward memory layout (Agent)

After assigning receipt handoff (SESSION-RECEIPT-BRIDGE), two independent CPU preparations remained. The fresh ranking under D-1219-02 keeps primary recall comparison (SESSION-PRIMARY) and stateful factor storage (SESSION-FACTOR-CHAIN) first. Add one independent Tiny layout assessment (W05-LAYOUT, 60 CPU minutes).

The four-week GPU split is about 81% accuracy, 13% size, 1% speed and 5% delivery. The [normalization](../../scripts/check_w02_route.py) and [recurrence](../../scripts/check_w03_route.py) routing checks use stand-ins that cannot show the cost of making tensors contiguous. At bf5c05cd compare the required strides, dtype conversions, materialized copies and explicit scratch bytes in each control and candidate. Include fresh and carried paths, padded views, lengths 128 and 129 and a long partial tile. Check representative storage sharing with small invented CPU tensors.

Stop if the layout or ownership cannot be traced, the source changes, or device execution is required. No training, GPU reservation, timing or device parity claim. Keep the existing device budget gate. Withdraw unstarted work if equivalent evidence emerges.

### D-1220-07 - Connect session evidence across stages (Agent)

The December 20 ranking under D-1219-02 found two independent CPU preparations after the clock review was assigned. The two source reviews are complete. Keep training cost collection (SESSION-PASS-COST) first and restore three ready preparations behind it.

1. Receipt handoff (SESSION-RECEIPT-BRIDGE, 50 CPU minutes). The [comparison binder](../../scripts/check_session_pair_pins.py) used invented verification summaries. Deliver an adapter using the isolated reader on synthetic receipts and preserve the original bytes. Stop if launch settings or independent pins are missing or a substitution passes.
2. Primary recall comparison (SESSION-PRIMARY, 60 CPU minutes). Reconcile the two-arm report with the four-cell collector on identical invented Small histories. Require matching eligibility, losses and paired interval ranks. Keep calibration and grade denominators separate. The earlier [grade consistency check](../../scripts/check_session_link.py) stopped. Exclude grade linkage and leave the verdict unset. No retry.
3. Stateful factor storage (SESSION-FACTOR-CHAIN, 45 CPU minutes). The [arithmetic check](../../scripts/check_session_factor_codec.py) used independent matrices. Compare uninterrupted and restored storage using invented card and shared-note writes, skips and the rank transition. Stop at cross-slot contamination, divergence or device dependence.

The four-week GPU split remains about 81% accuracy, 13% size, 1% speed and 5% delivery. Preserve the existing GPU reserve. No new training, real inputs, scoring, device work or speed budget. Withdraw unstarted work if equivalent evidence emerges.

### D-1220-06 - Trace event keys and define queue requirements (Agent)

After assigning low-rank factor arithmetic (SESSION-FACTOR-CODEC), two independent CPU preparations remained. A fresh ranking under D-1219-02 keeps the factor check and matched endpoint provenance (SESSION-PAIR-PINS) first. Add two source reviews before training cost collection (SESSION-PASS-COST).

- Clock evidence feasibility (SESSION-CLOCK-EVIDENCE, 45 CPU minutes). An invented reorder moved a session break while the packed features still matched by position. Map the independent event key from both documented exports to the scorer. Stop at the first missing proof, ambiguous repeated event or regenerated ordinal. Use only pinned code and schemas, without opening exports.
- Stable queue requirements (DUE-CONTRACT, 50 CPU minutes). Use existing build 126 evidence to define how the reviewer and browser should handle answers, idle time, undo, reopen and delayed completion. Identify missing interfaces and whether anchoring the same model avoids a third state. Mark unobservable runtime behavior unknown. No new fixtures, app execution or edits.

The four-week GPU split was 81.4% accuracy, 12.8% size, 0.7% training speed and 5.1% delivery. These reviews cost zero GPU minutes. Keep the approved training reserve intact. No scoring, new training or transfer of speed budget. Withdraw unstarted work if equivalent evidence emerges.

### D-1220-05 - Bind comparison roles and training cost (Agent)

After assigning state ownership across chunks (SESSION-CARRY-KEY), two independent CPU preparations remained. A fresh ranking under D-1219-02 keeps effective optimizer rates (SESSION-MUON-RATE) and factor arithmetic (SESSION-FACTOR-CODEC) first. Add two preparations for the [session comparisons](../FACTORY_SESSION_RESERVE.md).

- Matched endpoint provenance (SESSION-PAIR-PINS, 40 CPU minutes). Bind synthetic final digests, tickets, settings and masks to their comparison roles. Reject swaps, incomplete or stale evidence, duplicated tickets and substitutions. Missing descriptive controls must not change the primary arms.
- Training cost collection (SESSION-PASS-COST, 30 CPU minutes). Derive per-pass and combined presentation rates from unequal synthetic durations. Separate waiting time, occupied time and training time. Reject inconsistent denominators or durations and partial or duplicate records.

Both stop on ambiguity or an unexpected acceptance. No real inputs, training, scoring, timing experiment or GPU time. Withdraw unstarted work if equivalent evidence emerges.

### D-1220-04 - Check effective rates and factor arithmetic (Agent)

After assigning clock ownership through preprocessing (SESSION-TIME-FRAME), two CPU preparations remained. A fresh review under D-1219-02 keeps optimizer ownership (SESSION-MUON-MAP) and chunk ownership (SESSION-CARRY-KEY) first. Add two independent checks so the next assignment leaves three ready tasks.

- Effective optimizer rates (SESSION-MUON-RATE, 40 CPU minutes). The Muon wrapper temporarily scales the logged learning rate. Compare inert group settings on both sides of the pass boundary to uninterrupted scheduling. Check decay, offsets and scale. Stop at missing evidence or a mismatch.
- Low-rank factor arithmetic (SESSION-FACTOR-CODEC, 45 CPU minutes). The previous [slot checks](../FACTORY_SESSION_RESERVE.md) verified routing with stubs. Compare the CPU factor quantizer with independent arithmetic for six and eight bits, including zero rows and rank changes. Stop on device dependence or unexplained differences.

No optimizer updates, weights, real inputs, training, scoring or GPU time. Keep real validation closed. Withdraw unstarted work if equivalent evidence emerges.

### D-1220-03 - Trace clock ownership (Agent)

After assigning reader eligibility (SESSION-META-ADMIT), two independent CPU preparations remained. The [clock test](../session-selector/HANDOFF.md#review-clock-identity-session-time-join) showed that repeated events can change identity even when both card IDs and review values agree. A fresh ranking under D-1219-02 adds two checks on invented records.

- Clock provenance (SESSION-TIME-SOURCE, 45 CPU minutes). Bind each original event to both export revisions, user, card mapping, row keys and retained membership. Check signed time arithmetic. Stop if evidence is circular or missing. A reconstructed answer timestamp alone cannot prove identity in the other export.
- Clock ownership through preprocessing (SESSION-TIME-FRAME, 40 CPU minutes). Starting with aligned rows, check where identity survives merges, regenerated ordinals, session features and query and update packing. Test a same-duration swap around a 30-minute break. Stop at the first unverified transition.

Preserve optimizer and chunk ownership as fallbacks. These checks use zero GPU minutes and do not change the training mix. No real inputs, training, scoring or new screen. Withdraw unstarted work if equivalent evidence emerges.

### D-1220-02 - Protect exact metadata keys (Agent)

The [integer join check](../session-selector/HANDOFF.md#deleted-card-metadata-precision-session-meta-dtype) found a collision on six invented rows. The next assignment left two ready CPU milestones. A fresh review under D-1219-02 adds two independent checks after review clock identity (SESSION-TIME-JOIN).

- Exact metadata joins (SESSION-META-EXACT, 45 CPU minutes). Compare a nullable integer prototype with an independent oracle. Preserve intentional sharing. Reject unsafe keys, overflow and collisions.
- Reader eligibility (SESSION-META-ADMIT, 40 CPU minutes). Trace invented Parquet partitions including an empty user. Check the original identity map independently of the prototype. Reject unverifiable keys.

Keep optimizer and chunk ownership queued. The four-week GPU mix favors accuracy, about 81% versus 13% size, 1% speed and 5% delivery. These CPU checks address an observed risk with zero GPU minutes. No real inputs, trainer changes or scoring. Withdraw any unstarted step if equivalent evidence emerges.

### D-1220-01 - Verify session input and continuation keys (Agent)

After [the scheduling recovery review](../cadence-pack/HANDOFF.md), the CPU reserve needed independent work for Small session factorial (SM238) and Tiny session history (SM239). Following a fresh ranking under D-1219-02, use public source and invented inputs only.

1. Metadata storage (SESSION-META-DTYPE, 45 CPU minutes). The earlier exact-type fixture bypassed ordinary integer joins. Check two adjacent deleted cards and stop at rounding, collision or an unsupported type.
2. Review clock identity (SESSION-TIME-JOIN, 45 CPU minutes). Distinguish reordering from reassigned source indices when rating and duration agree. Stop if independent row identity cannot be proved.
3. Optimizer ownership (SESSION-MUON-MAP, 50 CPU minutes). Compare ordered parameter groups and synthetic sentinels between passes. Stop on unavailable mappings or an undetected same-shape swap.
4. State ownership across chunks (SESSION-CARRY-KEY, 45 CPU minutes). The sample builder groups by entity ID. Independently trace how exact keys stay separated across users and intervening chunks without an occurrence. Stop on ambiguous reuse.

Zero GPU minutes. No real inputs, training, scoring, retries or changes to the running arms. Remove unstarted tasks if prior equivalent evidence appears. Preserve all findings and require separate evidence before applying any conclusion to real histories.

### D-1219-27 - Assess recovery and refresh costs (Agent)

After [sibling and day rollover checks](../cadence-pack/HANDOFF.md), the next assignment would leave two independent CPU preparations. A fresh ranking under D-1219-02 adds three deliverables after the existing recovery checks.

1. Last completed answer (DUE-HISTORY, 50 CPU minutes). Compare incremental and cold history after reset, ignored IDs, excluded types and out-of-order events. Stop at unresolved event identity or timestamp.
2. Full refresh work (STATE-REFRESH, 45 CPU minutes). Account for calls and candidates from reviewer and browser with resident, cached and uncached inputs. Stop at unknown native batching. Do not extrapolate latency.
3. Fallback persistence (STATE-REOPEN, 55 CPU minutes). Check whether a separate prior Small stream could be restored at the same prefix. Stop at the first missing persistence route.

Use pinned public source or invented values only. These tasks cannot settle runtime callback order, restart parity or latency. Further variants of existing synthetic queue examples will not resolve those questions. No new GPU study, app edits, real inputs or runtime access. Remove unstarted tasks and their milestones from the registry to reverse this change.

### D-1219-26 - Check missing scores and queue recovery (Agent)

After [atomic publication and the rollback checks](../cadence-pack/HANDOFF.md), assigning float32 eligibility left two CPU preparations. A fresh review under D-1219-02 adds three independent prerequisites for interpreting queue changes.

1. Empty queue recovery (DUE-EMPTY, 40 CPU minutes). Distinguish genuine zero from missing scores, deferred work or failed warmup. Stop at unverified callbacks.
2. Dynamic target fallback (DUE-TARGET-FALLBACK, 35 CPU minutes). Check whether different provider responses alone can change membership or the first card. Stop at external behavior or unknown generation.
3. Shown card after refresh (DUE-PIN, 45 CPU minutes). Compare ordinary rebuilds and preservation under a binding cap. Stop if fallback or runtime ordering is ambiguous.

Only pinned public build 126 source and invented values. No additional GPU work, live calls, new scores, changes to the report or app. Remove unstarted entries and their milestones from the registry to reverse this change.

### D-1219-25 - Check threshold precision and queue changes (Agent)

After [minimum-pull identity and Small payload checks](../cadence-pack/HANDOFF.md), assigning atomic publication left two CPU preparations. A fresh ranking under D-1219-02 adds three independent source and synthetic checks after the existing work.

1. Float32 eligibility (DUE-F32, 45 CPU minutes). Trace score and target conversion and compare adjacent values around 80%, 82% and 85%, ties and overrides. Stop at unverified conversion or unexplained disagreement.
2. Sibling suppression (DUE-SIBLINGS, 50 CPU minutes). Resolve order, first choice and counts for competing cards sharing a note. Stop if bury flags or gather order are unknown.
3. Day rollover (DUE-ROLLOVER, 35 CPU minutes). Trace new daily limits, unburied cards and deferred callbacks while the last answer remains fixed. Stop at unknown desktop timing.

Build 126 source and invented values only. No GPU minutes, runtime access, new scoring or changes to the training reserve. Remove unstarted tasks and their milestones from the registry to reverse this change.

### D-1219-24 - Trace restored predictions and rollback capacity (Agent)

After [cache isolation](../cadence-pack/HANDOFF.md) passed the synthetic checks, assigning minimum-pull identity left two independent CPU preparations. A fresh review under D-1219-02 selected two more source checks. Both use pinned public build 126 and zero GPU minutes.

1. Restored review prediction (DUE-RESTORE-ROLE, 45 CPU minutes). Trace card-only restoration through display and answer logging. Specify which prediction roles must be isolated. Stop at unknown callback order or missing timestamp provenance.
2. Rollback batch capacity (STATE-BATCH-BOUND, 35 CPU minutes). Trace selection and chunking through batch creation. Bound the number of frames by operation or retain a symbolic cost if a path has no fixed cap.

These checks cannot establish runtime behavior or peak memory. Existing scheduling, accuracy and training gates remain unchanged.

### D-1219-23 - Check answer clocks and queue coverage (Agent)

The [displayed counts and timer review](../cadence-pack/HANDOFF.md) found that a count can hide replacements and a queue rebuild can reuse scores. Fresh review under the existing reserve decision prioritized the last answer clock (DUE-ANCHOR-CLOCK, 45 CPU minutes) and partial queue coverage (DUE-PARTIAL, 35). The two source traces establish that ordinary input reuse and rotating candidate refresh alone cannot guarantee one common anchor. Neither demonstrates a stale prediction in use.

With the CPU reserve still below three, the follow-up ranking selected four independent prerequisites in order.

1. Live prediction cache isolation (DUE-CACHE, 45 CPU minutes). Check identical inputs, missing timestamps, undo and delayed writes. Reject a design if its scheduling output can replace a live prediction.
2. Minimum-pull identity (DUE-PULLS, 45). Determine cards selected under competing minimums, spacing and limits. Stop at ambiguous scope or order.
3. Small serialized state bytes (STATE-MODULE-BYTES, 35). Resolve the module payload for touched streams where the format is known. Stop at unsupported packing. A byte count cannot settle peak memory.
4. Atomic queue publication (DUE-PUBLISH, 60). After both source traces, compare complete and partial synthetic publication by answer, generation and scope. Stop on a stale score or target.

Only pinned public source and invented evidence are in scope. Zero GPU minutes. No app execution, release, real predictions or change to the six training arms. Remove unstarted entries from the [registry](../../scripts/factory_programs.json) to reverse. Preserve any completed evidence.

### D-1219-22 - Trace queue deadlines and undo storage (Agent)

Starting the identity restoration check left two independent CPU preparations. Fresh review keeps [paired rankings and displayed counts](#d-1219-21---check-paired-ranks-and-displayed-counts-agent) ahead of the following source reviews. The earlier guard examples did not establish which timers trigger refreshes. The fallback ordering work left recovery memory cost open.

1. Timer-driven queue refresh (DUE-DEADLINES). Allow 45 CPU minutes to trace the [build 126 queue](https://github.com/JSchoreels/anki/blob/98489228f/rslib/src/scheduler/queue/mod.rs) through both callers. Identify which changes require a subsequent read. Stop at an unverified clock or callback and specify the missing runtime observation.
2. Small fallback undo storage (STATE-UNDO-COST). Allow 35 CPU minutes to trace undo, redo, cache ownership and serialization. Separate retained and transient bytes, serialized and resident memory, touched streams and whole-map copies. Record any unsupported third-state route or unbounded allocation before quoting totals.

Both use public source only and zero GPU minutes. No app execution, new training, scoring or speed authorization. Remove unstarted entries from the [registry](../../scripts/factory_programs.json) to reverse. Preserve any completed evidence.

### D-1219-21 - Check paired ranks and displayed counts (Agent)

After the [idle comparison](../session-selector/HANDOFF.md) the four-cell collector started preparation, leaving two independent CPU tasks. Fresh review found that the current report still uses exhaustive event pairs and that eligible membership alone cannot give a displayed count under deck limits. Keep prior metadata and restored identities ahead of both new checks.

1. Stream paired recall rankings (SESSION-RANK-STREAM). Allow 60 minutes for preparation. Reduce synthetic history and control evidence in roster order at both clocks. Match exhaustive examples and reject missing pairs or undefined aggregate AUC.
2. Project displayed review counts (DUE-CAPACITY). Allow 45 minutes for preparation. Hold deck scope fixed across invented eligibility changes. Match the build 126 source examples or stop on ambiguity.

Both are independent, with zero GPU minutes. No execution of the app, model scoring, new training, speed budget or policy change. Remove the unstarted entries from the [registry](../../scripts/factory_programs.json) to reverse. Preserve any completed evidence.

### D-1219-20 - Check prior metadata and restored identities (Agent)

The [metadata trace](../session-selector/HANDOFF.md) established that an export-only change can alter two earlier replacements in a constructed history. It cannot establish the prevalence or impact in observed histories. Fresh review keeps batched identities, idle comparisons and four-cell collection first. Four-week GPU shares remain 79.8% accuracy, 14.5% size, 0.7% speed and 5.0% delivery. No new size evidence or transferable speed allowance changes the training queue.

1. Prior metadata (SESSION-META-PREFIX). An unavailable assignment could affect later cards through shared state even when the row itself is excluded from a metric. Use invented events to locate the first unsafe update and affected suffix, including warm-up. Preserve descriptive inputs. Stop causal use on missing provenance, altered earlier inputs or inherited uncertainty. Do not impute or change the scored population.
2. Restored identities (SESSION-ID-RESTORE). The persistent identity comparison covered in-memory copies only. Use synthetic state to verify a fresh-process restore and undo before a branch against replay from warm-up. Require exact identity and day features plus matching dictionaries. Stop on byte differences, stale keys or lost precision in 64-bit identifiers.

Each has a 45 CPU-minute ceiling and uses zero GPU minutes. Withdraw either if equivalent evidence is verified. No scoring admission, actual histories, production restore or application changes.

### D-1219-19 - Prepare idle queue and four-cell reports (Agent)

The [live cost check](../session-selector/HANDOFF.md) stopped on an invalid exact-zero assumption. Preserve the failure without a retry. The [calibration check](../session-selector/COMPARISONS.md) demonstrated cancellation between sources. Neither test establishes model quality. Fresh design review retained the registered ranking, metadata and identity work. Four-week GPU shares remain 79.8% accuracy, 14.5% size, 0.7% speed and 5.0% delivery. Keep approved training unchanged. Tiny speed checks still lack a scoped balance.

1. Paired idle scheduling report (SESSION-POOL). A two-snapshot comparison misses reversals, timer expiry and reopening. Use matched invented time series with fixed prefix membership and distinguish changing scores, rank, eligibility timers and resets. Check 82%, then 80% and 85%. Reject mismatched keys, suffix dependence and incomplete grids.
2. Four-cell Small recall collector (SESSION-FACTORIAL). The paired reader handles two arms. Compare four independently pinned invented inputs one history at a time against the contrast oracle. Require the same ordered membership, shared draws and endpoint across all four roles. Reject swaps and missing coverage. Keep the failed grade linkage separate.

Each preparation has a 60 CPU-minute ceiling and uses zero GPU minutes. Withdraw if equivalent evidence is verified. No scoring, protocol decision, real history access or new training.

### D-1219-18 - Trace metadata and batch entity codes (Agent)

Fresh review after [persistent encoding](../session-selector/HANDOFF.md) retained the current queue. The four-week GPU mix remains 79.8% accuracy, 14.5% size, 0.7% speed and 5.0% delivery. There is no verified Tiny device balance or new evidence for a smaller format. Two independent preparations follow the existing paired evidence tasks. Each uses up to 45 CPU minutes and zero GPU minutes.

1. Metadata provenance (SESSION-META). The [endpoint fixture](../../scripts/check_session_endpoints.py) can change a substitution flag on a repeated card. The [adapter](../../scripts/session_adapter.py) requires stable metadata. Trace the [historical replacement rule](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090/scripts/sm71_leak.py#L45-L72) on invented entities. Capture flags before replacement, check missing cards or presets, shared notes and altered suffixes. Report unavailable facts and stop causal use on suffix dependence.
2. Batched identities (SESSION-ID-BATCH). The [earlier Small batch path](https://github.com/JSchoreels/anki-rwkv/blob/24338d802a2cba46c38eb7ba777d5504719d170b/artifacts/small-model/sm231/score.py#L151-L175) reuses the card index for notes and assumes one deck and preset. Exercise separate lookup maps against the frozen scalar oracle on invented inputs. Stop on any byte difference in the 68 features or any dependence on later answers.

Retire either check if an equivalent implementation is verified. No scoring admission, speed claims or deployment.

### D-1219-17 - Check paired evidence and ranking at scale (Agent)

Two fresh reviews after [report assembly](../session-selector/HANDOFF.md) and [subset exclusions](../session-selector/COMPARISONS.md) identified three independent gaps. Keep persistent identity encoding first. The approved six training arms and four-week shares (79.8% accuracy, 14.5% size, 0.7% speed, 5.0% delivery) remain unchanged. The Tiny speed proposals still lack an applicable allocation.

1. Live cost consistency (SESSION-LINK), 45 CPU minutes. The synthetic report accepts different probability and cost sources. Require a common invented source and the pinned FP32 expression on every labeled live row. Reject mismatches and preserve pooled reductions.
2. Calibration by metadata (SESSION-STRATA), 35 CPU minutes. The report counts substitutions but loses their identities during reduction. Check absolute bias and ten-bin error by source at both endpoints. Disclose empty groups and pooled cancellation. Keep tolerances unset.
3. Scalable paired discrimination (SESSION-AUC-SCALE), 35 CPU minutes. The [small oracle](../../scripts/check_session_auc.py) enumerates every pair twice. Use sorted ranks on invented histories. Match the oracle on small cases and exact totals beyond 32 bits on a constructed example. Preserve paired keys, exclusions and ties.

Each preparation uses zero GPU minutes. Stop on inconsistency, unauthorized input or unexpected resource needs. Retire a preparation if an equivalent implementation is verified. No scoring admission, device allocation or release.

### D-1219-16 - Preserve session identity codes (Agent)

The [adapter](../session-selector/HANDOFF.md) passed for one fixed prefix. The [historical encoder](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090/rwkv/prepare_batch.py#L26-L74) allocates random codes for unique identities before day phases. More identities can change earlier inputs on reconstruction. The [prior prefix route](https://github.com/JSchoreels/anki-rwkv/blob/24338d802a2cba46c38eb7ba777d5504719d170b/artifacts/small-model/sm231/prefix.py#L68-L88) needs actual entity relationships for this check.

Fresh review retained report assembly and subset exclusions first. Add persistent identity encoding (SESSION-ID), up to 60 CPU minutes and zero GPU minutes, on invented streams only. Require byte-stable earlier codes, phases and first days under query permutations, novel identities and chunk boundaries. Only completed answers may mutate dictionaries. Stop on mutation or unexplained differences. Withdraw if the adapter is superseded.

Keep all six session arms. Four-week GPU shares remain 79.8% accuracy, 14.5% size, 0.7% speed and 5.0% delivery. The [budget reconciliation](../w01-device/HANDOFF.md) found no remaining applicable Tiny speed allocation. Two independent CPU preparations remain available while reporting is claimed. Reassess on a concrete implementation finding, first verified training exit, new budget evidence or authorized evaluation inputs. Start reserve ranking at the next 674-minute assignment, when 1,940 minutes would remain below the 2,114-minute refill threshold. No new GPU study or scoring.

### D-1219-15 - Prepare session inputs and budget evidence (Agent)

After the [grade limits check](../session-selector/HANDOFF.md), the CPU reserve fell below three. Fresh design review retained the six existing training arms. The four-week GPU mix was 79.8% accuracy, 14.5% size, 0.7% speed and 5.0% delivery. Each new preparation costs zero GPU minutes.

1. Paired query adapter (SESSION-ADAPTER), 60 CPU minutes. The earlier Small route does not establish true note, deck and preset bindings for both sizes. Preserve original entities, clocks and update inputs through the feature masks using invented histories only. Stop at unexplained input differences.
2. Speed budget reconciliation (W05-BUDGET), 25 CPU minutes. Verify whether existing round rules and completed receipts leave an applicable allowance for either Tiny proposal. The selector cap cannot transfer. Stop at missing evidence with no device dispatch.
3. Session report assembly (SESSION-REPORT), 45 CPU minutes. Verify the three denominators jointly on synthetic streams and withhold any verdict when format or calibration inputs are missing.

The [Tiny gradient](../w03-parity/HANDOFF.md) and [combined Big source](../PR8_BIG.md) reviews closed without a device test or patch execution. After the adapter claim the remaining shortage was one. A follow-up review identified a specific gap in [split verification](../session-selector/COMPARISONS.md). The fixture binds two supplied assertions but cannot derive them. Prepare an offline issuer (SESSION-ISSUER), 35 CPU minutes, with independently pinned invented inputs. Require disjointness and provenance tied to the exact ordered subset. No real rosters, tier files, live attestations or scoring. Retire any unstarted step if equivalent evidence arrives. Preserve all implementation, authorization and release gates.

### D-1219-14 - Verify split and trainer prerequisites (Agent)

After [card and note routing](../session-selector/HANDOFF.md) passed, the paired join left two ready CPU milestones. The independent ranking keeps the existing arm order and budgets. The four-week GPU mix remains 79.8% accuracy, 14.5% smaller models, 0.7% speed and 5.0% delivery. Continue the join, roster ordering and paired grade comparisons first.

1. Development split provenance (SESSION-SPLIT), 35 CPU minutes. Check the historical selector sources against invented metadata. Require independent digests, approved membership, training disjointness and protected exclusions. Stop at missing provenance. No tier files or real identities.
2. Tiny gradient requirements (W03-START), 35 CPU minutes. Trace the approved architecture and block options against the [detached-start comparator](../w03-parity/HANDOFF.md). Only extend synthetic gradient coverage if the relevant path learns initial states.
3. Combined Big source review (SM237-PORT), 45 CPU minutes. The six [architecture blobs and two carry patches](../PR8_BIG.md) are locally available. Identify conflicts or document compatible source pins as text only. Keep the existing implementation and execution holds.

All three use zero GPU minutes. Withdraw any unstarted step superseded by equivalent evidence. No patch execution, external communication, scoring, training or device work follows. The speed roadmap now reflects the existing within-budget correctness rule (D-1219-01).

### D-1219-13 - Align history order and grade comparisons (Agent)

After [original cost transport](../session-selector/HANDOFF.md) and exact interval ranks passed, ready CPU work fell below three milestones. The independent ranking keeps state formats and paired recall assembly first. The four-week GPU mix remains 79.8% accuracy, 14.5% smaller models, 0.7% speed and 5.0% delivery. Keep all six approved arms unchanged.

1. Roster order (SESSION-ORDER), 25 CPU minutes. The [roster reader](../../scripts/check_session_roster.py) preserves manifest order while the contrast and discrimination checks require sorted keys. Bind each original ID to its roster ordinal and verify joint draws. Reject silent sorting, duplicates or mismatches.
2. Paired grade limits (SESSION-GRADE), 30 CPU minutes. Transport used identical inputs in both report positions. Test unequal synthetic arms against the historical pooled report, including equality at the strict 0.5% and 1% limits. Stop on mismatched evidence or invalid denominators.

Both use zero GPU minutes. Withdraw either unstarted step if equivalent evidence arrives. No real roster, scoring protocol, precision, device budget or release decision.

### D-1219-12 - Bind state formats and paired recall (Agent)

After [ordered evidence](../session-selector/HANDOFF.md) restored 1,949 synthetic events, preserving original costs left two independent CPU preparations ready. The fresh ranking keeps exact interval ranks and wide normalization dispatch. The four-week GPU mix was 79.8% accuracy, 14.5% smaller models, 0.7% speed and 5.0% delivery. Keep all six approved arms unchanged. The Tiny recurrence routing check covers detached starts with six gradients. Learned starts would require an additional gradient comparison.

Add two [independent preparations](../FACTORY_SESSION_RESERVE.md), each at most 35 CPU minutes and zero GPU minutes. Effective state formats (SESSION-SLOTS) tests whether the pinned loader can serve both sizes without bypassing the intended card and note quantizers. Paired recall assembly (SESSION-JOIN) tests whether live and answer-boundary evidence can be joined without changing exclusions or denominators. Use invented events and stubs only. Stop at a missing route or unmatched identity. Remove unstarted steps if replaced by equivalent evidence. No approval for scoring, precision choice, additional training or device work.

### D-1219-11 - Retain original loss and ranking evidence (Agent)

The [grade cost comparison](../session-selector/HANDOFF.md) found a +0.001365 conditional difference across seven synthetic labels. After the CPU reserve fell to two ready milestones, the independent ranking retained all training arms and budgets. Accuracy occupies about 80% of four-week GPU time and speed under 1%. Each preparation costs zero GPU minutes.

1. Historical cost preservation (SESSION-COST). Keep original per-query FP32 losses and per-history reduction totals through serialization. Stop on any changed label, omitted contribution or lost original total.
2. Paired interval ranks (SESSION-INTERVAL). At 2,000 draws the floating-point lower tail for 97.5% coverage is 25.00000000000002, which selects rank 26. Use exact ranks and explicitly supplied resampling inputs. No protocol choices or measured interval changes follow.
3. Wide Tiny dispatch proof (W02-ROUTE). The [collector](../w02-parity/HANDOFF.md) checked declarations. Verify actual control and candidate branching with synthetic stubs. Stop on duplicate routes or unintended fallbacks.

Retire redundant preparations. Keep the existing [session gates](../FACTORY_SESSION_RESERVE.md). No scoring, activation, real data access, kernel execution, timing or release.

### D-1219-10 - Bind recall and execution evidence (Agent)

After the [wide Tiny dry run](../w02-parity/HANDOFF.md), the CPU reserve fell to two ready milestones. The independent ranking retained all six training arms. Accuracy occupies about 80% of four-week GPU time, smaller models 14.5%, speed under 1% and delivery 5%. Each preparation costs zero GPU minutes.

1. Preserve raw recall (SESSION-RECALL). Binary loss clamps can collapse distinct probabilities. Trace the relevant score before changing the evidence schema. Use invented values and stop on ambiguity.
2. Restore original query order (SESSION-UNPACK). Connect synthetic packed batches to the [ordered writer](../session-selector/HANDOFF.md), preserving masks and history identity. Require byte agreement with the source manifest.
3. Distinguish Tiny recurrence implementations (W03-ROUTE). The [tensor collector](../w03-parity/HANDOFF.md) cannot identify two calls to the same implementation. Trace backward and initial-state behavior. Park if no distinct route exists.

Retire redundant preparations. Keep the roster, format, calibration, budget and scoring gates. No new data access, scoring, kernel execution, timing, training or release.

### D-1219-09 - Verify count and scorer implementations (Agent)

After the [long Tiny dry run](../w03-parity/HANDOFF.md), the CPU reserve fell to two ready milestones. The independent ranking retained the [session program](../FACTORY_SESSION_RESERVE.md) and its six unchanged training arms. All three new preparations use zero GPU minutes.

1. Deck browser and reviewer counts (DUE-SCOPE). Establish which counts can be compared after scope, limits and minimums. Stop at runtime dependencies.
2. Effective state formats (SESSION-CODEC). Verify the hook paths beyond the earlier format declaration check. Stop at missing or unsupported routes. Do not select a format.
3. Historical grade cost compatibility (SESSION-LOSS). Compare historical reductions to the ordered writer using invented logits. Retain the first precision, mask or denominator discrepancy.

Accuracy occupied about 80% of four-week GPU time and speed under 1%. Keep the [wide Tiny collector](../w02-parity/HANDOFF.md) as the current speed preparation. Retire a check if equivalent evidence exists. No actual model, evaluation, device, timing, app or release authority added.

### D-1219-08 - Separate schedule eligibility from observed timing (Agent)

The [clock check](../session-clock/HANDOFF.md) found two overlapping show times and confirmed that duration can affect elapsed inputs through the inferred show. When only two independent CPU milestones remained, the fresh ranking selected three preparations under D-1219-02. Each costs zero GPU minutes.

1. Matched scheduling eligibility (SESSION-ENDPOINTS). Freeze the candidate pool at the last answer. Use invented events to separate identifiable shows, new cards, overlaps and deletions. Require the same inclusion rule for every arm.
2. Stale count invalidation (DUE-INVALIDATION). Trace the actual build 126 source paths for undo, repeated card IDs and deck changes. The [event model](../cadence-pack/HANDOFF.md) assumed token changes. Stop where runtime behavior is unknown.
3. Wide Tiny result collection (W02-HARNESS). Training speed accounted for less than 1% of the four-week mix. Check that distinct routes exist before preparing a CPU-only comparison of four output and gradient fields. Retire this step if equivalent evidence exists.

Keep the six session training arms and budgets unchanged. The [roster review](../session-selector/COMPARISONS.md) found no authenticated cohort bound to these arms. Hold evaluation pending the roster, format, calibration, evidence and scoring gates. No new data access, device experiment, app change or release. Drop a preparation if superseded or its prerequisite fails.

### D-1219-07 - Preserve evidence before aggregation (Agent)

The [Instant label trace](../session-selector/HANDOFF.md) matched the whole history and two samples. Its benchmark intersection had a different denominator from the grade selector. Following the CPU reserve warning, the independent ranking selected three deliverables, each at zero GPU minutes.

1. Query-level grade evidence (SESSION-EXPORT). Preserve ordered identities, masks and grade costs before reduction. Test reconstruction from invented logits only.
2. Development eligibility (SESSION-ROSTER). Identify the authorized cohort rule and test deterministic ordering on synthetic records. Historical defaults and eligibility derived from observed scores cannot establish a new evaluation roster.
3. Long Tiny parity harness (W03-HARNESS). Prepare full-sequence gradient checks beyond the [earlier final-window reference](../w03-parity/HANDOFF.md). Training speed accounted for less than 1% of the recent four-week GPU mix. Use CPU dry runs only.

Keep the current session studies first, with unchanged arms and budgets. Retire a deliverable if equivalent evidence is available. The [comparison specification](../session-selector/COMPARISONS.md) identifies the outstanding scoring gates. No prediction access, roster expansion, new GPU budget, timing or release.

### D-1219-06 - Trace queue refresh differences (Agent)

The [historical scorer constructor](../session-mask/HANDOFF.md) accepted every bare preset while dropping the custom mask. Require explicit reconstruction and retain the independent checks before scoring. The six training arms remain valid. No change to their budgets or dispatch.

After the CPU reserve fell below three, the independent ranking selected three deliverables, each at zero GPU minutes. First build a recorder for the earliest difference between sparse and dense refreshes (CADENCE-PACK). Saved counts alone cannot explain the earlier [periodic refresh discrepancy](../session-cadence/HANDOFF.md). Next trace whether a delayed background refresh can change selection after a newer action (DUE-ASYNC). Then isolate the influence of the other clock columns after the session inputs are masked (SESSION-CLOCK). Use source and invented inputs only. No replay, real application access, attribution of the old discrepancy, scoring or rollout. Retire a deliverable if equivalent evidence becomes available.

### D-1219-05 - Prepare session evidence before scoring (Agent)

The [synthetic session history check](../session-prefix/HANDOFF.md) passed. The CPU reserve dropped below three while the Small control was training. An independent review identified three deliverables, each using zero GPU minutes.

1. Session receipts (SESSION-RECEIPT). The earlier reader expects the old arm IDs and preset strings. Build and test a separate reader for both passes and their optimizer continuity before interpreting exits.
2. Instant label selection (SESSION-SELECTOR). Trace how the original review identity, grade and effective label mask survive preprocessing. The existing synthetic join starts downstream of this step.
3. Matched comparisons (SESSION-SCOPE). Specify endpoints, controls and denominators before comparing losses. Distinguish reference and low-rank formats and record any unresolved calibration or precision requirement.

Keep the six session arms, their budgets and the scheduling rollback unchanged. Use source and invented evidence only. Withdraw a task if existing evidence already covers it. No scoring or wider validation. The [mask reload check](../session-mask/HANDOFF.md) proceeds independently.

### D-1219-04 - Require session masks on reload (Agent)

The [historical scoring command](https://github.com/JSchoreels/anki-rwkv/blob/7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090/scripts/small_model_heldout.py) passes a preset name to the model builder. The [training export](https://github.com/JSchoreels/anki-rwkv/blob/5bacb65424d4a5b2c7995c5e2138ad1836fb797c/scripts/gpu_r01_training.py) saves a parameter dictionary. The six [session arms](../FACTORY_SESSION_RESERVE.md) need additional masked columns on both query and update. A successful strict weight load alone cannot demonstrate that. Require an authenticated architecture and evidence of the actual mask before scoring. A verified equivalent construction can replace the proposed adapter.

The CPU reserve fell to two ready milestones. The independent ranking keeps session history at the answer boundary first to check for future inputs, then learning guard exceptions to distinguish queue changes from model effects, then paired discrimination to prevent pooled AUC from concealing within-history regressions. Add the separate mask reconstruction prerequisite. Use invented inputs and source only. All four cost zero GPU minutes. Keep all six training arms and the rollback unchanged. Retire a check if equivalent evidence is verified. No scoring, speed budget, validation or release follows.

### D-1219-03 - Keep the Tiny training control (Agent)

The [Tiny selector comparison (W01-DEVICE)](../w01-device/HANDOFF.md) matched all 25 updates and saved 193 KiB at peak. Six pairs estimated a 0.56% training speed gain, below the 1.10% control variation. The paired 95% interval includes a slowdown. Keep the control, preserve both observer failures as superseded attempts, and close this comparison. Change the recommendation only with new representative evidence. No queued training needs cancellation or resizing.

The independent speed review ranks long carried recurrence (W03) first and wide normalization (W02) second for CPU preparation. Their potential device checks would each require at most five minutes. Only an exact candidate could advance to matched training timing (W05), proposed at 15 minutes. These ceilings are proposals. Verify a separate remaining budget and applicable round limits before admitting any device work. The Tiny selector cap does not transfer. Keep the [session reserve](../FACTORY_SESSION_RESERVE.md) first.

### D-1219-02 - Refill the session research reserve (Agent)

The five approved training packets ran out on 19 December. The early warning and the later floor and exhaustion alerts were acknowledged while the shortage remained open. The operator's execution-only handoff left nobody responsible for preparing the next eligible packets. Jonathan asked for continuous operation with at least 24 hours in reserve. The operator now owns recovery, commissions a fresh design ranking on a shortfall and checks that signed, unstarted work actually restores coverage. Preserve the single dispatcher, stopped work, timing isolation, duplicate guards, scope and exploration limits. A persistent shortage needs an actionable restart condition and a new check, even after acknowledgement.

Under D-1213-01 and D-1217-08, the independent ranking selected the [session reserve](../FACTORY_SESSION_RESERVE.md). First isolate the gap and the two session history inputs on Small (SM238). Next test history alone against a matched control on Tiny (SM239). Then address the cadence discrepancy and the evidence required for paired evaluation. Six distinct training arms reuse eligible public training data and existing all-input controls. The 3,288-minute forecast leaves 2,614 minutes after the first Small start if all six are admitted. Count only live verified permits. No prior arm is redundant. No repeated scoring, validation expansion, donor input, deployment or change to the scheduling rollback. Suspend admission on a failed prerequisite and stop affected arms on a failed receipt. Remove only unstarted work if superseded.

### D-1219-01 - Automatic bounded speed comparisons (You)

Jonathan authorized the Tiny selector device comparison (W01-DEVICE) and removed the separate approval requirement for speed experiments that preserve correctness and stay within budget. This supersedes the timing restriction in D-1217-08 for eligible experiments. Use the existing 30-minute estimate as a conservative hard upper limit for this comparison. Match the control and treatment on the previously checked public prefix, measure training time and memory under exclusive timing conditions, and reject any correctness regression. Keep the prior untimed evidence separate. Stop at the applicable budget or on a failed gate. Obtain approval for a higher budget, a real trade-off or new scope. Preserve the campaign limits, quiet windows, quality gates and validation requirements. Restore the earlier approval rule if Jonathan withdraws this authorization.

### D-1217-12 - Test anchored membership and order (Agent)

The [scheduling comparison](../native-scheduling/HANDOFF.md#small-replay-saved-big-traces-and-policy-decision) favors testing prior Small (SM113) for anchored membership and Ascending R with current Small (SM205) at presentation. Near 82% six session inputs helped live recall but hurt last-answer estimates. In the saved pools a stable count hid swaps and the first card sometimes changed with identical membership. The isolated Small controls matched. In the saved dynamic Big fixture membership stayed fixed while order changed seven times with advancing clocks.

Keep the build 126 rollback. The proposed split adds a second Instant state and lacks end-to-end confirmation of real guards, recovery, desktop agreement, runtime cost and achieved retention. Reconsider if matched evidence favors an alternative on both clocks with stable ordering and acceptable cost. No new fit, broader validation or release. Scheduling retains first priority. Maintain the existing automatic fallback and refill alert.

### D-1217-11 - Put session inputs and stable due counts first (You)

Jonathan asked to keep this the primary research question. At every ranking, including reserve replenishment, prefer work that can preserve session-aware accuracy at question time while keeping both due membership and Ascending R stable between answers. Recompute on a completed answer or a real state change. Verify permitted timer transitions separately. Hold the build 126 rollback until the evidence covers both accuracy and queue behavior. No release or new model training follows from this priority change.

The [Causal Small screen (SM232)](https://github.com/JSchoreels/anki-rwkv/blob/2019f562bb7b5ed1144868141263c65d339820b8/artifacts/small-model/sm232/result.md) found opposite effects on Instant loss at question time and at the preceding answer. The [saved policy comparison](../GPU_OPTIMIZATIONS.md) found that holding only membership left the order unstable. A fresh review ranked these next steps, all with zero GPU minutes.

1. **Accuracy near the due threshold (DUE-NEAR)** · 25 CPU minutes. On the existing matched predictions, define the 80–84% band by the no-session last-answer score before reading outcomes. Compare the four trained arms on live and scheduling loss, calibration and false admissions and deferrals. Use 82% as primary, with bands of the same width around 80% and 85%, and repeat excluding overlaps. Use 2,000 paired history resamples with seed 20261217. Descriptive only. Unshown cards have no observed outcome.
2. **Idle queue movement (DUE-MOTION)** · 25 CPU minutes. Use the same frozen candidate pools and all 14 offsets. Locate entries, exits, hidden swaps, first-card changes and reversals by starting margin. Compare with the published gap-only control separately. Training differences preclude a causal attribution to one input.
3. **Small queue and live predictions (DUE-SMALL)** · 60 CPU minutes. Test same-prefix candidates with prior Small (SM113) for anchored membership and order and current Small (SM205) for live recall. Require unchanged live and Curve outputs through refresh, reopen, restore, undo and real guard changes. Keep the synthetic scratch limits of D-1217-06. Independently test applied targets and hidden order changes on the saved Big traces (DUE-BIG, 35 CPU minutes). The policy decision (DUE-POLICY, 20 CPU minutes) requires all four reports.

The four-week GPU mix at this review was 74.7% accuracy, 18.1% size, 0.7% speed and 6.5% delivery. Preserve the active Small control (SM234-STOCK, 002717) and the existing 27 h 24 min unstarted reserve as fallback. Prefer eligible scheduling work over further grade weighting or speed experiments. Before the next 674-minute dispatch, 470 more eligible GPU minutes would be needed to maintain 24 hours ahead. Keep the refill alert open. Only separately reviewed eligible jobs count. Do not start a fit, repeat a closed comparison or broaden validation to fill the reserve. Reassess at the policy decision or on a new priority from Jonathan.

### D-1217-10 - Hold Tiny scoring and preserve the training reserve (Agent)

The [Tiny grade retention review](../live-training/HANDOFF.md#tiny-grade-retention-review--december-17) found matching counts and a verified checkpoint. Neither matching counts nor the historical binary dump proves the individual grade labels. Keep Tiny grade retention (SM233) parked until independent grade evidence, a matched precision and separate scoring admission are available. No control rerun.

The Small full-grade control (SM234-STOCK) started automatically. Keep the other two Small arms and Tiny lower grade weight (SM235) in order. At this transition the unstarted estimate is 1,644 GPU minutes. The next 674-minute dispatch would leave 970 minutes. Another 470 minutes of independently approved and reviewed work would protect the 24-hour floor. This is a forecast, not approval of any new device work. Keep the planning incident visible. Recompute the deficit after any packet change.

The independent priority review identified three CPU tasks under the existing plan. First determine whether the score records can authenticate grade evidence across the live studies. Then bound the answer-time head buffer and the overlapping Tiny checkpoint payload during restore. Each costs zero GPU minutes. No existing job became invalid. Reverse the hold only after the missing evidence and scope checks are satisfied.

At 19:56 Brussels all three CPU checks were complete. Historical grade totals lack independent event and mask records. The answer-time buffer bound depends on the maximum eligible history length. Paired Tiny restore retains the old maps until both incoming maps and runtimes decode. The approved CPU reserve is empty against a target of three. Resume when a training receipt arrives or an independent approved task becomes eligible. Keep the shortfall visible.

### D-1217-09 - Rank the live training reserve (Agent)

The [frozen protocol](../FACTORY_LIVE_RESERVE.md) implements D-1213-01 and D-1217-08. A fresh ranking put Tiny final-pass grade retention (SM233) first because the earlier extra pass exchanged roughly 0.30% conditional grade loss for 0.02% recall improvement. Live Small weighting (SM234) follows to test transfer against a fresh matched control. Small training state parity (HEAD-TRAIN-PARITY) is the independent CPU priority for scheduling. Tiny loss sensitivity (SM235) probes the remaining margin against the existing grade limits. The last two weeks of results must still be reviewed at the December 28 exploration stop. Existing speed, size, data and scheduling gates remain in force.

Approve five public training packets. Expected GPU minutes and hard limits are 45/65 for the Tiny extra pass, 674/840 per Small arm at K=1, 0.2 and 0.5, and 296/380 for Tiny K=0.1. Initial eligible time is estimated at 39 h 23 min. No extra validation, scoring, installation or deployment. Freeze the launcher, inputs, starting weights, stop checks and protocol before admission. Failures quarantine related arms. Review completed receipts separately. Reverse by disabling new automatic submissions and retaining all evidence.

Maintain a 24-hour eligible GPU reserve and three independent CPU milestones. Open a planning incident below the larger of 30 hours and a day plus the largest eligible arm. A second alert covers an actual shortfall. Do not count running work, gated proposals or hard limits. Keep the existing FIFO as sole resource arbiter. The [watchdog](../FACTORY_GRAPH.md#rolling-reserve-and-automatic-dispatch) owns submission of approved packets. Factory Log owns exceptions and planning.

The second Tiny observer stop (002697) was reproduced as a list-comprehension instrumentation error. After checking explicit semantic hooks, 25 synthetic updates per arm and 1,459 rejected mutations, admit one corrected Tiny check (W01-SEMANTIC) within the remaining 547.9 seconds of the original shared limit. Preserve both failed receipts. No speed claim or counted round.

### D-1217-08 - Maintain a day of eligible GPU work (You)

Jonathan requested a 24-hour reserve of eligible GPU work, automatic dispatch within existing approvals and an independent local watchdog. Count only eligible unstarted work toward the reserve. Preserve the single queue, explicit stops, budgets, data and quality gates. Check for an existing claim and completion before starting anything. The policy is approved. Implementation and activation require a coordinated handoff to prevent duplicate dispatch. Reverse by disabling automatic dispatch and watchdog recovery while preserving receipts and the live queue.

Jonathan also approved one **untimed Tiny coverage check (W01-ELIGIBLE)**. Compare the unchanged carry implementation with the frozen selector on the same seven filtered public training histories as the mixed first pass of Filtered Tiny (SM226), using the prefix from Full Tiny update timing (SM228). Each arm gets 25 updates, 690,115 presentations and 642,510 Instant labels. Match masks, batches, seeds, initialization, optimizer, gradients and weights. Require 22 compact calls and three fallbacks on the candidate. Estimate 2–5 GPU minutes with a ten-minute combined cap. Stop on mismatch. No training beyond the prefix, validation, donor data, model reuse or release. A counted Tiny speed round (W01-DEVICE) remains a separate decision.

**Coverage correction.** The first reference stopped after 25.9 seconds because the observer counted one update multiple times. A CPU reproduction ruled out a measured loss difference. The [corrected check (W01-OBSERVED)](../tiny-coverage/HANDOFF.md) uses the remaining budget once, with identical thresholds. Preserve the failed receipt and stop on any further error.

### D-1217-07 - Classify factory prerequisites (You)

Jonathan requested automatic creation of internal prerequisites at every existing audit. [Graph prerequisites (af64e6ec)](../FACTORY_GRAPH.md) uses public `factory_work` with a verifiable CPU action, or an ordered array with distinct stable IDs. A runtime block keeps `--detail` private and accepts public `--factory-work` JSON. Reserve Blocked for an external owner and restart condition (`--owner`, `--resume-when`). Use On hold for an actionable decision (`--user-action`) once previous steps finish. Pending prerequisites wait. Repeated audits reuse existing work.

The review export memory check (DX01-MEMORY), Tiny runner (W01-MATCH) and paired launcher (W01-LAUNCHER) each have one creation record. Untimed public coverage (W01-ELIGIBLE) and a counted device round (W01-DEVICE) remain separate decisions. No new permission for data, training, timing or release. To revise a dependency, update the registry while preserving receipts and existing claims.

### D-1217-05 - Prioritize work inside training updates (Agent)

**Decision.** Training timeline (SM232-TIME) examined eight saved runs of Causal Small (SM232) and Filtered Tiny (SM226), with zero new device time. Give work inside full updates priority over deeper prefetching. A hypothetical 1% reduction in the duration of full 32,768-review updates alone would improve overall training throughput by 0.77–0.81% across these runs. Moving long stalls one update earlier could recover at most 0.12%. Reconsider if a different loader exposes substantially larger gaps. No training change, counted speed round or new validation approved.

| Run | Reviews/s | Gaps (s) | All gaps removed | One update earlier |
| --- | ---: | ---: | ---: | ---: |
| Small · No sessions | 28,274 | 9.4 | 0.84% | 0.000% |
| Small · Past Only | 27,731 | 10.0 | 0.87% | 0.000% |
| Small · No Gap | 28,649 | 12.9 | 1.17% | 0.116% |
| Small · Six inputs | 28,682 | 12.9 | 1.17% | 0.116% |
| Tiny · Stock pass 1 | 65,586 | 156.9 | 1.81% | 0.111% |
| Tiny · Mixed pass 1 | 65,155 | 150.2 | 1.72% | 0.107% |
| Tiny · Stock pass 2 | 65,453 | 145.8 | 1.67% | 0.079% |
| Tiny · Mixed pass 2 | 65,087 | 135.9 | 1.55% | 0.054% |

**Denominators.** Whole-run reviews per training second, including setup inside the trainer clock. Stock Tiny and no-session Small are the within-family references. The 1,189-update prefix in all four Small runs and both first Tiny passes had identical history order, offsets, review and label counts (400 histories, 31,962,943 reviews). The Tiny second pass used a different order. Seeds differed across families. The rates above are descriptive. No replication-based uncertainty or speed win can be inferred.

**Calculation.** Both trainer copies used identical timing code. Over 92,780 update spans, subtract the sum of CUDA event durations from the interval between the first start and last end in each run. Keep signed differences to avoid bias from rounding event starts, which resolved to 0.125 ms or 1 ms near the end. Separate the residual time before the first start and after the last end. Never add transfer durations to gaps because transfers overlap other work. Device event spans can include host stalls and are not kernel utilization. With elapsed training time T and removed seconds S, the throughput gain is S / (T − S) if all other work stays fixed.

**Why investigate loading.** In the [trainer](https://github.com/JSchoreels/anki-rwkv/blob/ec4e62b44114d8fd1ae4a1e7a47438ab51feb00f/scripts/gpu_r01_training.py#L597-L601), five workers give ten queued preparations. The [transfer loop](https://github.com/JSchoreels/anki-rwkv/blob/ec4e62b44114d8fd1ae4a1e7a47438ab51feb00f/scripts/gpu_b01.py#L188-L200) waits on the next batch before yielding the current one. The [preparation loop](https://github.com/JSchoreels/anki-rwkv/blob/ec4e62b44114d8fd1ae4a1e7a47438ab51feb00f/scripts/gpu_r01_prefetch.py#L92-L110) replenishes before yielding. Every gap of 500 ms or longer (89 of 92,772 gaps) aligned with a new history 11 updates ahead of the upcoming update. All 89 also showed at least half a second between host dispatches. Only 18 long-pause positions recurred across the two matched Tiny arm pairs. The recorded worker wait excludes refill. The saved events cannot separate file loading, feature work, staging and other host delays.

**Sensitivity.** The final column treats long pauses as fully movable and allocates only the preceding update duration. With four earlier updates the maximum rises to 0.39%, with ten to 0.74%. These are optimistic simulations, using one ideal preparation lane, no contention or extra memory cost and no double counting of available time. The allocation matched exhaustive optima in 3,888 small fixtures. Neither the attribution nor the hypothetical gains justify changing the training path without matched device evidence.

**Tiny backward path (W05), December 17 follow-up.** The next speed question was whether earlier alternatives can handle full updates. Keep the existing kernels. The [carried trainer](https://github.com/JSchoreels/anki-rwkv/blob/bf5c05cd15f21cb2c03c694f453fd78987e96621/scripts/state_carry_train.py#L672-L730) uses five streams and reuses the deck stream. We checked 25 saved layouts from Tiny timing (SM228), counting each layer and split once. The 413 calls include 11,589,205 positions with padding. This sample describes shapes only.

| Alternative | What the source and layouts establish | Missing evidence |
| --- | --- | --- |
| [Carried recurrence (W03)](https://github.com/JSchoreels/anki-rwkv/blob/bf5c05cd15f21cb2c03c694f453fd78987e96621/scripts/gpu_row_tiles.py) | Both generated 16-wide state paths fit all saved offsets. Each sequence uses one checkpoint per started 32-step tile. Both restore skipped state, cap reverse traversal at the last real timestep and detach boundary states. | 146 calls covering 6,778,920 positions exceed the archived 700-step limit. The longest has 65,516 steps. A future parity test must include long sequences with padding and skips. The sample has 30 distinct last-tile lengths among those long calls. |
| [Wide normalization (W02)](https://github.com/JSchoreels/anki-rwkv/blob/bf5c05cd15f21cb2c03c694f453fd78987e96621/rwkv/model/exact_group_norm.py) | Seven calls use the native branch through 128 rows. For the other 406, count residual rows in each of 32 chains after blocks of 16. Two of 219 distinct tail patterns match archived wide tests. | 26 calls exceed 70,001 rows, reaching 102,600. Matching tail lengths alone cannot verify gradients, dtype or contiguous inputs. |
| [Ordered indexing (W01)](https://github.com/JSchoreels/anki-rwkv/blob/bf5c05cd15f21cb2c03c694f453fd78987e96621/rwkv/model/exact_index.py#L238-L242) | For T real positions and m padded positions including real rows, gather retains m order entries and T + 1 starts. The reverse selection retains T order entries and m + 1 starts. Five streams add 949,264–12,861,360 bytes per layout with 64-bit indices and shared layer storage. | Excludes sort workspace, allocator overhead and unrelated tensors. No evidence of a throughput gain or peak memory fit. |

If a matched device test becomes eligible, check long carried state first, then normalization tails. Defer ordered indexing until there is memory headroom. No device run, runtime parity claim or change to the speed-round stop.

### D-1217-06 - Test Big and Small in isolated scratch (You)

Jonathan approved test-only adapters and synthetic execution for both sizes. Preserve the unmodified build 126 baseline. For Big Instant (SM188), compare two trace paths on identical candidates, dynamic targets, restore and separate gap and clock movements through ten minutes. For Small, test prior Instant (SM113) alongside current Instant (SM205) and Curve, including restored and cold states and a read-only pre-query check. Stop any affected comparison on mismatched inputs, identities or state. Keep outputs local and publish only aggregate evidence. No production app changes, installations, private profiles, donor data, real training, broader validation, GPU work or release. Reversal means stopping the scratch tests. This supersedes the earlier compilation-only limit for separate copies.

### D-1217-04 - Keep scheduling on the rollback (Agent)

[Paired results for Causal Small (SM232)](https://github.com/JSchoreels/anki-rwkv/blob/2019f562bb7b5ed1144868141263c65d339820b8/artifacts/small-model/sm232/result.md) closed the authorized pilot on all 128 public histories and 5,672,294 outcomes. Past Only minus matched no sessions at the previous answer was +0.0000086 Instant LogLoss [−0.0000051, +0.0000223]. Calibration passed, accuracy failed. No Gap was inconclusive. Six inputs helped controlled live LogLoss by 0.0006094 but hurt at the boundary by 0.0002859. No Curve comparison. Keep the build 126 rollback. Retire confirmation and evidence repair. No release, rerun or expansion.

**Ranking and stability.** In a descriptive follow-up on final summaries, 10,000 paired history draws with seed 20261217 gave a Past Only boundary AUC change of −0.000025 [−0.000065, +0.000012] against no sessions. Six gained 0.001162 live but lost 0.000302 at the boundary. At 82% over ten minutes Past Only and no sessions each changed counts in 43 histories, two unique to each. The difference was 0 percentage points [−3.125, +3.125]. No Gap increased that fraction by 9.375 points [+3.125, +15.625]. Freezing both order and membership prevents movement on fixed pools. It cannot establish recall on unobserved cards.

**Next steps.** The fresh ranking selected the paired trade-off analysis, then pre-query state access and paired restore integrity. The first cold stream defaults to the current query. A scheduler needs an independently verified missing-state representation. Both Small Instant models require the same single Instant slot in the existing paired loader. Require a reviewed isolated path, native cost and parity before considering that fallback. Big still needs native build and adapter admission. Tiny carry coverage checks used synthetic receipts only. The Tiny path rejects a native kernel used on the accepted speed path. Require a matched runner and explicit counted-round permission. Keep January data access separate. Reopen scheduling only on a scoped alternative that passes accuracy, calibration, order and native checks.

**Scheduling cold states (HEAD-COLD), December 17 follow-up.** The original 64 invented histories had 12 prior intervals each. On the first answer, the research helper tried to index an empty list. It now emits zero cadence values and a zero interval count. Two completed answers with identical timestamps have an observed zero interval and a positive count. An empty prefix has no candidates. An absent stream has a zero vector and a separate missing flag. Corrupt vectors must fail.

We froze all previously seen candidates before looking at the next event. Seven lengths, 32 combinations of missing streams and two cadence settings gave 448 cases. Varying the next card, grade, time, duration and assignments left the 329 inputs unchanged. Of 14,336 synthetic joins, 7,680 had a known next card. The other 6,656 attached no label. Unselected candidates stayed unlabeled. Another 4,868 malformed or mismatched inputs were rejected, including stale prefixes and incorrect model or user identities.

Keep the scheduling head (SM230-HEAD) at design stage. Native cold defaults use current query inputs. Require an isolated read-only extractor for the five shift vectors, matching training-side inputs and unchanged live scores and updates before considering a fit. No real data, model run, app change or accuracy claim.

### D-1217-03 - Test past-only session inputs and stable due counts (You)

Jonathan authorized bounded training and scoring for [Causal Small (SM232)](https://github.com/JSchoreels/anki-rwkv/blob/ec4e62b44114d8fd1ae4a1e7a47438ab51feb00f/artifacts/small-model/sm232/design.md) and a separate investigation of stable due counts. This reopens research only. Preserve the earlier scheduling verdict and unchanged live outputs. The independent policy simulation uses existing public scores. The factory owns new model runs, native Big checks and prior Small cost. No app, release, private profile or donor training changes.

**Priority and scope.** Past Only uses completed answers for all session features. Compare against no sessions, all six and No Gap. Use the same historical padded Small start (SM98), fresh optimizer, no teacher and 400 public training histories from the filtered views (DQ08 v2). Pretraining predates the exclusion. Each arm gets one matched decay over 31,962,943 reviews. The initial CPU check matched labels and non-session inputs across 3,786 rows. Training (002663) started at 13:59 Brussels. Limit training to 120 GPU minutes and the gated public scoring pilot to another 120. The first 128 paired histories cannot establish general validation. Require both live and decision-time evidence, calibration, order and native cost. Stop on mismatched lineage, budget or failed controls. Reversal means stopping the pilot and retaining the previous release hold.

**Continuous work.** Jonathan reinforced the continuous-work decision (D-1216-02) after the idle audit. Start the next authorized independent task in the same wake when capacity is available. If genuinely blocked, record the reason, time and restart condition. Keep a single hourly safety check and completion events. Do not repeat completed work.

**Native Big build (BIG-BINARY), December 17 at 17:47 Brussels.** Under the native Big checks above, start only the offline library test compilation for [build 126](https://github.com/JSchoreels/anki/tree/98489228fd3bc12e052bf2cd81dd32ab5f8cdb97). Results verified the translation pins, 2,918 source blobs and all 25 schemas using protobuf 31.1. The dependency missing from whole-workspace metadata is outside the selected Windows package trees. The factory verified the copied sources, lockfile, compiler identity and Big Instant (SM188) weights. Use Rust 1.99 MSVC with default features disabled, four CPU workers, a separate target and descriptor, and a 40-minute compilation limit. No GPU time. Stop at artifact verification or the first build failure. Compilation cannot establish native model behavior. No test execution, installation, adapter, replay, app change or release.

### D-1217-02 - Keep live Small and hold scheduling (Agent)

The [matched six-bit comparison (SM231)](https://github.com/JSchoreels/anki-rwkv/blob/24338d802a2cba46c38eb7ba777d5504719d170b/artifacts/small-model/sm231/result.md) matched all 723 public histories. Current Small (SM205) improved stock live Instant LogLoss by 0.873% versus prior Small (SM113). At the previous answer the paired difference was +0.000653 [95% interval +0.000485, +0.000881]. Both calibration limits failed. That rules out freezing the current boundary estimate. Retain the live model. Reopen scheduling only with a prospective alternative that clears accuracy, calibration, order and native cost checks.

The [idle timing diagnostic (ISSUE40)](../SMALL_IDLE_TIMING.md) used the same saved scores after the primary verdict. At 82%, 59 of 243 initially empty Small pools reopened at five seconds. The gap still helped prediction under strict timing filters. Source and synthetic checks covered Big clock boundaries and stable ordering, but native dynamic targets, cache parity and incremental state cost are unresolved. Hold release. Assess whether a separate scheduling head can use pre-query information, without fitting or opening another ticket. The private Campaign session inputs comparison (CAM-SESSION) completed separately. No app, release or default changes.

### D-1217-01 - Separate idle refresh from the primary comparison (Agent)

Jonathan flagged [delayed reopenings in build 125 (issue 40)](https://github.com/JSchoreels/anki/issues/40). Preserve the registered six-bit Small comparison (SM231). Once its public scores and verdict are final, run a separate CPU analysis of idle refresh and timing (ISSUE40). Compare inclusive fixed 80% and 82% targets and stratify the gap effect by timing. Exact 60-second durations alone cannot identify timer caps. A failed supplement leaves the primary verdict intact.

The report concerns session-aware Big (SM188) with dynamic retention. Before recommending a fix for Big, isolate the gap, the other clocks and normal advance through five and ten minutes. Check delayed reopenings and the same cards’ ranks across the browser and reviewer. A future study could compare removing the current gap with cadence from completed answers. No new ticket, training or release. To withdraw this addition, drop the supplemental analysis and retain the original protocol.

### D-1216-24 - Study campaign session inputs (You)

Campaign session inputs (CAM-SESSION) is queued for a separate internal comparison. Test whether session inputs improve prediction for consenting research contributors whose histories show little evidence of prior SM-2 use. Keep the study separate from public benchmarks. No training or production changes. Keep findings private.

### D-1216-23 - Match six-bit state overnight (You)

Jonathan authorized a new overnight comparison on more users with both Small checkpoints at build 125 six-bit precision. Matched six-bit Small scheduling (SM231) supersedes the pilot-only scoring stop for one new public comparison. No rerun of the prior mixed-precision pilot. Target all 723 standard public histories, beginning with a length-stratified 512-user core. Both arms use the same 2/16/4 low-rank schedule, six-bit factors and compact shifts. Preserve stock live anchors and the controlled answer-boundary conventions, including the 1,000-answer warm-up. Keep prospective and live outcomes separate.

Use one timed GPU ticket capped at 480 minutes with paired progress receipts. Stop at a failed control or the budget. Record every exclusion. No general validation claim below 500 histories. The independent test set remains sealed. No campaign or private data, fit, change of defaults, application edit or release. The discussion owns campaign feasibility. Keep Thursday’s readiness work active. To reverse, stop future blocks and retain only completed matched evidence.

### D-1216-22 - Hold both scheduling estimators (Agent)

**Small scheduling at the answer boundary (SM230).** The [paired report (4414680a)](https://github.com/JSchoreels/anki-rwkv/blob/4414680a8ac2fbf4c16444d65b374fe07623e7c2/artifacts/small-model/sm230/result.md) covers the single approved timed screen (002659), 30.1 seconds. Across 6,203 events after warm-up, prior Small (SM113) had scheduling LogLoss 0.161797 and mean AUC 0.91622. Frozen current Small (SM205) scored 0.163285 and 0.91410. The five-point past-gap mixture scored 0.162851 and 0.91489. The paired 95% resampling intervals for differences from prior were [−0.000238, +0.002827] and [−0.000199, +0.001849]. Both passed pooled calibration but missed the loss gate. One history supplied 855 of 921 lapses. Stock live losses were 0.160744 prior and 0.160851 current. No positive live gain denominator here. Stock live predictions reproduced bitwise. No Curve evaluation or default change.

**Ascending R.** With only the gap moving, six of 384 prefix candidates crossed the 85% threshold in eight transitions, with two reversals and one reopening. No first eligible card changed in 14 comparable steps. Only one pool supported top-ten checks. The moving order reversed 154 common pairs and the hybrid reversed 153 inside fixed membership. Freezing both is stable by construction. Unobserved alternatives have no outcome labels. Controlled proxies use prefix-only encodings and neutral metadata, separate from the stock live comparison.

**Readiness.** Hold both estimators. Prior scheduling would require maintaining another recurrent state alongside current live prediction. GPU replay does not establish native latency. There is no evidence for other sizes or changed-schedule retention. No deployment, training or new ticket. Thursday remains focused on a late-afternoon readiness recommendation.

Next on CPU, assess prior Small fallback cost (SM230-STATE), frozen eligibility and ordering (SM230-ORDER) and prospective head feasibility (SM230-HEAD). The screen budget is spent. No successor was queued. Reconsider release readiness only with implementation evidence, matched accuracy and native costs.

### D-1216-21 - Prioritize stable scheduling (You)

Jonathan reviewed the gap pilot and asked to benchmark a separate scheduling estimate while preserving live recall accuracy. Small scheduling at the answer boundary (SM230) is first priority through Thursday 17 December, Brussels time. Include ascending raw recall with card-ID ties, eligibility and rank among common cards, and a fast fallback. Aim for a late-afternoon readiness recommendation covering accuracy, calibration, cost, stability and limits for other sizes. No automatic release, changes to Anki or private access.

One public GPU screen, three existing histories only, maximum 15 GPU minutes. Compare prior Small (SM113), current Small Instant-only (SM205), a gap-zero diagnostic, a fixed boundary estimate and a mixture using completed gaps only. Preserve the live branch. Distinguish recorded next outcomes from hypothetical scheduling under different timing. Ascending R on unreviewed alternatives has no observed outcome. Do not select a fixed gap or tune on the screen. No training or broader validation under this decision.

Prefix-stable inputs (SM229-PREFIX) passed 128 synthetic comparisons and the clock eligibility check (SM229-ELIGIBILITY) accepted four of 48 fabricated cases. New ID codes differ from the stock full-history builder. Keep the matched show-time restrictions. Only use information available at the last answer for scheduling. The proposed screen tests a distinct prediction endpoint. Unavailable clocks cannot be inferred. No prior ticket is reopened. To reverse, retire this screen and return to the independent delivery checklist.

### D-1216-20 - Isolate the query prefix (Agent)

**Small clock controls (SM229-CLOCK).** [Synthetic evidence (d007fc91)](https://github.com/JSchoreels/anki-rwkv/blob/d007fc91563a98669d0a7fa0cbdfb4f69fd53cf8/docs/GPU_OPTIMIZATIONS.md) matched all six session inputs in 330 cases. The tests used five invented histories, 22 time offsets and three current-answer and later-row variants, including first events, overlapping and tied timestamps, inclusive windows and a 30-minute reset. The stock batch encoder draws random ID vectors for the full set of identifiers before drawing calendar phases. For four seeds, appending an existing card preserved the first three rows. Adding a new card with the other IDs held fixed changed 57–72 of 120 earlier ID entries and 72–84 of 84 day entries.

**Scope.** The [fixed-batch gap pilot (SM229)](#d-1216-18---benchmark-query-gaps-you) remains valid for sensitivity. This separate check establishes a dependency in the full-history input builder. We did not measure changes in model predictions or establish grade leakage. A hypothetical later query can cross a day boundary or the recorded answer. Rounded seconds also lose information before duration subtraction. Keep the actual answer, current grade, duration and later rows out of prospective inputs. Keep counterfactuals separate from observed outcomes.

**Continuation.** Start prefix-stable Small inputs (SM229-PREFIX) on synthetic fixtures. Freeze the answer-only warm-up, then test independence from candidate order, suffix and restart. Prepare Small clock eligibility (SM229-ELIGIBILITY) with explicit rollover, same-card interval and target evidence. Mixed Tiny delivery checks (TIME-GATES) remain the independent fallback. Each uses one CPU worker and zero GPU minutes. No real scoring or production change. No queued successor was invalidated. Reverse by retiring the synthetic controls.

### D-1216-19 - Separate timing effects (Agent)

**Small query-gap sensitivity (SM229).** [Scoring pilot (002658)](https://github.com/JSchoreels/anki-rwkv/blob/6534ccf310687b3667b80a485b1705edc426582f/artifacts/small-model/sm229/result.md) took 20.1 seconds. All 6,790 events on three held-out public histories matched the two reference heads at reported precision. Pooled Instant LogLoss was 0.149788 with recorded gaps and worse at every fixed gap, including 0.151369 at zero and 0.152105 at five seconds. From zero to five seconds, 69 moved below 85% and five moved above. Across all twelve settings, 138 crossed at least once. Ahead predictions and ratings were bitwise unchanged. This measures sensitivity. It cannot establish scheduling accuracy, causation or queue churn.

**Recorded query times (SM229-TIME).** On those same keys, independently reconstructed session inputs matched all six prepared query columns within 1e-6 absolute and relative tolerances. The [export convention](../DATA_QUALITY.md) estimates show time from the answer ID and logged duration. These clocks are dependent. Of 6,790 events, 22 overlapped the preceding answer, 1,461 tied it, 3,049 followed within five positive seconds, 1,850 fell between five seconds and 30 minutes and 408 began a new session. One history supplied 1,373 ties and 2,080 of the 2,177 whole-second shows. Another supplied all 22 overlaps. On those 22, both running window counts included an earlier row whose answer came after the estimated show time. No answer reversals. Exactly 1,164 durations were 60 seconds, including seven overlaps. Cap status unknown. The pilot retained aggregate metrics so crossings cannot be assigned to these flags.

**Decision.** Preserve deployed inputs. Prepare Small clock controls (SM229-CLOCK) on fabricated data, separating query-only interventions from all clocks recomputed using a fixed prefix. Check boundary conditions and independence from the current grade, duration and future. Any future scoring comparison should retain paired per-history effects. No broader validation, new fit, model selection or production change.

**Independent work.** Verified answer-time training reads (TIME-BYTES) and Tiny recurrent carry (W01-CARRY) passed the synthetic checks in the [research ledger](../GPU_OPTIMIZATIONS.md). Keep both isolated. Mixed Tiny delivery checks (TIME-GATES) remain the independent CPU fallback. Four-week GPU shares were 71.65% accuracy, 21.37% size, 0.67% speed and 6.31% delivery. No ready device trial meets the gates. No queued successor was invalidated. To reverse, retire the synthetic plan items. No live rollback is needed.

### D-1216-18 - Benchmark query gaps (You)

Jonathan requested GPU benchmarking of session inputs for scheduling. Start with Small query-gap sensitivity (SM229) on branch codex/sm229. Score Small Instant-only (SM205) with six-bit state (F6) on three established public held-out histories, 6,790 events. Compare observed queries with twelve fixed gaps from zero to 120 seconds. Preserve all remaining clocks and answer updates. Require agreement with both reference heads within 0.0002 LogLoss per user and identical ahead predictions and ratings. Report pooled LogLoss and threshold crossings at 85%.

One scoring ticket with a ten-minute cap. This tests sensitivity only. Stop for review before any expansion, fitting, training or simulation. No production, fork or data changes. To reverse, retire the diagnostic and remove its plan entry.

### D-1216-17 - Consume the verified training bytes (Agent)

**Decision.** The [isolated CPU results](https://github.com/JSchoreels/anki-rwkv/blob/41c3f5201573d8515096ed3e66c02fdc6c78e8dd/docs/GPU_OPTIMIZATIONS.md) expose a consistency gap in the answer-time prototype. Block any fit until planning, features and labels consume the same verified data. Keep the existing trainer and state format.

**Answer-time verification costs (TIME-COST).** The [earlier loader tests](#d-1216-15---keep-the-answer-time-loader-isolated-agent) changed inputs before verification. A new synthetic test changed a grade in both exports after verification but before the planner and worker reopened the files. File lengths, labelled counts and same-day counts stayed the same. The planned priors and the loaded grade changed. A subsequent verification rejected the changed partition. Restoring both files restored the expected grade. This was an isolated experiment with generated records.

A single spawned CPU worker repeatedly loaded the same nine-row fixture. The large manifest used metadata placeholders for unsampled entries. Median milliseconds over seven calls per path follow. The checks are nested, so their times overlap. Worker startup took 2.08 seconds.

| Manifest entries | Verify user | Verify user and plan | Planner | Read control | Checked loader |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 5.89 | 6.53 | 11.03 | 33.87 | 40.23 |
| 1,991 | 8.63 | 11.66 | 14.66 | 33.57 | 45.32 |

At 1,991 entries, checking the user and plan involved 24 Python path opens, eight JSON parses, 186,815 bytes of file hashing and 1,066,754 bytes of buffer hashing. This excludes internal library opens. The control reads the same fixture and constructs labels without repeating verification. The planner and loader each check the user once and both fixed partitions each time. That implies 3,982 user checks and 7,964 fixed partition checks for one pass of each at 1,991 users, before parent checks. No full-run estimate.

**Fixed-size Tiny stream indices (W01-STREAM).** The [stock assembly](https://github.com/JSchoreels/anki-rwkv/blob/bf5c05cd15f21cb2c03c694f453fd78987e96621/scripts/state_carry_train.py#L645-L670) calls a variable-length selection for each split. The CPU candidate uses one stable partition for each padded stream and skips partitioning for unpadded streams. It keeps all padded contributions. Restrict it to a single nonempty window whose flat length matches the known width. Two windows of lengths four and seven occupy 14 slots with only 11 real rows. All multi-window cases retain stock behavior.

Synthetic permutations at the recorded dimensions of 25 updates matched all signed and clamped indices, split positions and targets across 125 streams. Fifty needed no padding. The stock path made 333 variable-length selections. The first prototype replaced them with 125 scans and scatters but increased cumulative tensor storage. The revised version used 75 scans and 75 scatters. Across those shapes, counted CPU tensor operations fell from 3,980 to 1,525. Peak live storage for visible assembly tensors fell from 18,530,592 to 16,234,028 bytes. These counts exclude allocator overhead and internal kernel workspace. No device performance inference.

All 36 reduced CPU cases matched bitwise across nine layouts, two precisions and fresh and carried starts. The harness exercised both deck layers, skipped queries, signed zeros and nonzero padded gradients. This leaves real recurrence, optimizer, device and matched throughput checks open.

**Complete Tiny state snapshots (T24-SNAPSHOT).** The [writer](https://github.com/JSchoreels/anki/blob/fa5418b45d725bdbfc0cfd8b69504d62e3fd2a26/rslib/src/rwkv/engine.rs#L5976-L6000) stores a count, sorted eight-byte identities and four-byte lengths. Five synthetic maps reconstructed exactly under all three encodings. All 120 malformed boundary cases were rejected. A 64-pair dense rank-four map used 96,836 bytes raw, 92,484 with compact headers and 90,948 combined. Both compact variants rebuilt 96,064 bytes of paired records. The current reader can borrow both slices.

For 256 mixed records, sizes were 304,388, 291,332 and 268,110 bytes respectively. Median Python read and reconstruction times over five calls were 0.52, 29.90 and 75.51 ms, including hashing output. Median write times were 0.54, 14.56 and 56.28 ms. Peak traced Python allocation during reads stayed at 1,765, 10,501 and 13,236 bytes respectively across 64 and 256 mixed records. The standalone reference performs extra validation and reconstruction. These measurements establish a copying cost in that implementation only. No native timing, population estimate or adoption.

**Next priorities.** Over four weeks, accuracy, smaller models, training speed and delivery took 71.65%, 21.37%, 0.67% and 6.31% of 474.78 GPU hours against flexible goals of 40%, 30%, 20% and 10%. Prioritize correct training inputs and continue independent speed preparation. Each item takes zero GPU minutes.

1. **Verified answer-time training reads (TIME-BYTES).** Capture immutable bytes once per user. Require independent digests and complete table coverage. Consume those bytes for planning, features and labels. Compute the resume digest from the same plan bytes already checked. Test replacement before and after capture in a spawned worker. Stop if anything reads the wrong version.
2. **Tiny stream indices with carried state (W01-CARRY).** Compare the actual stream method in isolation across synthetic chunks. Retain the stock path for unsupported layouts and exact-index modes. Require bitwise gradients, carry keys, writes and subsequent inputs. Stop on any discrepancy or new host dependency.
3. **Mixed Tiny delivery checks (TIME-GATES).** Exercise the delivery decision on fabricated aggregates using the confirmed mixed pair (SM223), eight-bit state (T24) and frozen 0.68 weight. Expose missing grade, calibration, matched reproduction and loading evidence. No fit or activation.

**Limits and reversal.** The queue was empty with no eligible GPU successor. Park a failing prototype and start the independent fallback. Keep the current writer and defer more layout work until a plausible replay benefit warrants review. No change to training, validation, the counted speed budget, the December 28 exploration review or January readiness.

### D-1216-16 - Retain every padding contribution (Agent)

**Decision.** Close the [three CPU checks](https://github.com/JSchoreels/anki-rwkv/blob/0875eda38ee0eb09057e763f270bcda292f6bdcd/docs/GPU_OPTIMIZATIONS.md). Retain every contribution in training. Keep compact headers and the alternative order builder as local prototypes. Neither has a measured speed or quality effect.

**Padding gradients (W01).** The [batch builder](https://github.com/JSchoreels/anki-rwkv/blob/bf5c05cd15f21cb2c03c694f453fd78987e96621/scripts/gpu_optimizations.py#L213-L270) assigns right padding after computing real indices. Real shifts refer to the current or earlier real positions. The [carried layers](https://github.com/JSchoreels/anki-rwkv/blob/bf5c05cd15f21cb2c03c694f453fd78987e96621/scripts/state_carry_train.py#L434-L555) replace the shift at carried heads. Normalization acts within a position. The second deck layer reads the first layer’s value at the same position. Final state and shift snapshots are detached. [Reverse recurrence](https://github.com/JSchoreels/anki-rwkv/blob/bf5c05cd15f21cb2c03c694f453fd78987e96621/rwkv/model/csrc/cuda/rwkv7_cuda.cu#L129-L243) starts with zero future contribution and traverses the suffix first. Skipped steps still compute intermediate products. A discarded output by itself cannot guarantee finite intermediate arithmetic or positive zero after the residual, dropout and normalization paths.

Adding either signed zero after a single real contribution preserved the accumulated bits for all 65,280 finite BF16 words on CPU. This tests the accumulator only. The [earlier positive-zero requirement](#d-1216-14---investigate-duplicate-reads-in-tiny-training-agent) remains unresolved. No omission. Require separate device parity for stock, ordered and any future skipping variant, including optimizer and carried state.

**Compact Tiny state headers (T24-FRAME).** The [pair writer](https://github.com/JSchoreels/anki/blob/fa5418b45d725bdbfc0cfd8b69504d62e3fd2a26/rslib/src/rwkv/paired.rs#L26-L41) stores a four-byte boundary. For the one-layer default eight-bit layout each member has 32 reconstructible header bytes beyond its retained count, shift payloads and factors. The prototype keeps a 15-byte pair identifier including mode. It checks each member independently because the [reader uses stored rank](https://github.com/JSchoreels/anki/blob/fa5418b45d725bdbfc0cfd8b69504d62e3fd2a26/rslib/src/rwkv/precision.rs#L540-L568) and older schedules can differ. The saving is exactly 68 bytes on each supported synthetic pair. All 361 reconstructed exactly, including mixed ranks and counts. Six unsupported pairs passed through unchanged. All 3,702 malformed compact fixtures were rejected.

| Pair | Original bytes | Prior factor encoding | Headers alone | Combined |
| --- | ---: | ---: | ---: | ---: |
| Dense rank one | 637 | 631 | 569 | 563 |
| Dense rank two | 925 | 913 | 857 | 845 |
| Dense rank four | 1,501 | 1,477 | 1,433 | 1,409 |
| Rank transition with 16 zero vectors | 1,501 | 1,203 | 1,433 | 1,135 |

The rank-four example without eligible extrema still saved 68 bytes. These are record lengths. Real frequencies, collection costs, migration compatibility and replay time remain unknown.

**Stable ordering without sorting (W01-ORDER).** Let M include padding and N count real rows. Require increasing kept positions and a permutation of all N targets. Use their inverse to locate the genuine row zero. For source position i let r be the number of earlier real positions. A positive target t goes to slot M − N + t. Padding and the real zero go to i − r, plus one if the real zero precedes i. This preserves all duplicates in their original order. Kept-position order is identity and offsets are the prefix counts, including the terminal N.

The [stable reference](https://github.com/JSchoreels/anki-rwkv/blob/bf5c05cd15f21cb2c03c694f453fd78987e96621/rwkv/model/exact_index.py#L238-L260) agreed on both orders and offsets for 2,430 layouts. Eight invalid layouts failed the preconditions. On 65 selected layouts across two synthetic layers, all 14,612,096 BF16 words matched after each addition to row zero. Rounding after each source matters. Adding 256, 1 and −256 in order gave 0, while rounding only at the end or moving the 1 last gave 1.

Both constructions retain 2M + 2N + 2 indices, or eight bytes per index with 64-bit offsets. The alternative replaces two sorts and two lower-bound searches with a prefix scan of M entries, an inverse scatter of N entries and slot construction and scatter over M. The CPU implementation also materializes N inverse entries and several length-M intermediates. Reuse across deck layers is possible in either case. Require a device design with bounded scratch, no new host readback or synchronization and a measured benefit before adoption. No speed claim.

**Next priorities.** Over four weeks, accuracy, smaller models, training speed and delivery took 71.65%, 21.37%, 0.67% and 6.31% of 474.78 GPU hours. Speed has the largest gap against the flexible 40%, 30%, 20% and 10% goals. The fresh ranking favors work on the stock path. Each item takes zero GPU minutes.

1. **Fixed-size Tiny stream indices (W01-STREAM).** The [current trainer](https://github.com/JSchoreels/anki-rwkv/blob/bf5c05cd15f21cb2c03c694f453fd78987e96621/scripts/state_carry_train.py#L639-L679) finds real positions separately for each split even with ordered indexing off. Test one stable partition per stream with the existing arithmetic. Require a known real row count before device work. Unequal windows can leave gaps. Fall back to the current path when the count is uncertain.
2. **Answer-time verification costs (TIME-COST).** Measure repeated verification in isolation. Test file replacement between checking and reading. Resolve any stale read before optimizing. Keep the confirmed mixed pair (SM223) and fit gates unchanged.
3. **Complete Tiny state snapshots (T24-SNAPSHOT).** Compare complete synthetic maps including framing, temporary storage, copies and reconstruction time. Require exact streaming recovery including mixed raw and compact records.

**Limits and reversal.** No queued job to change and no eligible GPU successor. Drop a failed prototype and continue independent work. No new training, validation, counted speed round, format change, release or exploration credit. Preserve the December 28 exploration review and January readiness.

### D-1216-15 - Keep the answer-time loader isolated (Agent)

**Decision.** Close the [isolated answer-time loader check (TIME-BIND)](https://github.com/JSchoreels/anki-rwkv/blob/75c84bbeb97718bbe74c969a44f3410302b39629/docs/GPU_OPTIMIZATIONS.md). Keep the patch local. Before considering a fit, review the training path independently and establish how much time repeated file verification adds. The original [answer-time trainer (32dd779e)](https://github.com/JSchoreels/anki-rwkv/blob/32dd779ebcef5ba2d122df4b12b14614eb3738d1/scripts/sm117_head.py#L488-L540) and scoring paths remain unchanged.

**Evidence.** In an early version, changing the partition metadata could leave the feature key unchanged. Binding the independent manifest digest fixed that gap in the prototype. The planner checked both export identities, split, source, cap and feature options. Two synthetic plans matched 35 independently calculated rates each. Both plans had four valid capped labels. Changing a later review moved the full-history 30-second rate from 6/9 to 7/9, as expected. All 12 invalid parent cases stopped. The same spawned worker surfaced six late changes to files, roots, plan or priors and loaded four valid batches after restoration. No real records, model run, evaluation or GPU time. No accuracy or throughput estimate.

**Priorities.** The last four weeks of completed GPU work totalled 474.78 hours. Accuracy, smaller models, speed and delivery took 71.65%, 21.37%, 0.67% and 6.31% against flexible goals of 40%, 30%, 20% and 10%. The fresh review prioritizes speed given the [measured padding share](#d-1216-14---investigate-duplicate-reads-in-tiny-training-agent). Each item uses synthetic inputs and zero GPU minutes.

1. **Tiny padding gradients (W01).** Trace both deck layers, carried shifts and shared values back to the [actual gather](https://github.com/JSchoreels/anki-rwkv/blob/bf5c05cd15f21cb2c03c694f453fd78987e96621/scripts/state_carry_train.py#L705-L730). A reduced CPU graph produced negative zero on an intermediate product and positive zero at the gather. Twelve clean fixtures and twelve deliberate faults covered two precisions and both starting states. The separate bit check rejected negative zero, a nonzero, infinity and NaN in each precision. The recurrence, normalization and actual gradient accumulation still need proof. Keep all contributions.
2. **Compact Tiny state headers (T24-FRAME).** Check whether counts uniquely determine each header. Test asymmetric pairs and malformed boundaries against the original writer layout and the previous synthetic encoder. Require exact bytes and a net saving including framing. Preserve the existing format.
3. **Stable ordering without sorting (W01-ORDER).** Construct the two stable orders directly from kept positions and targets. Compare indices, offsets and each rounded sum with the full ordered control. Preserve the genuine row zero and all duplicates. Reject any discrepancy or hidden synchronization.

**Scope and reversal.** The queue was empty. No GPU successor meets the gates. No job to cancel or resize. No change to training, validation, the speed budget, the December 28 exploration review or January readiness. Discard any failed prototype and continue with the next independent item. Reopen the loader only for a separately reviewed training integration.

### D-1216-14 - Investigate duplicate reads in Tiny training (Agent)

**Decision.** Prioritize a parity proof for ordered row selection (W01) over changing the recurrence or split policy. The [carried trainer](https://github.com/JSchoreels/anki-rwkv/blob/bf5c05cd15f21cb2c03c694f453fd78987e96621/scripts/state_carry_train.py#L639-L733) maps right padding to source row zero. In both groups of full updates, more than 99.99% of reads of that particular row came from padding. The percentage of all gathered positions that were padding was about 31%. No kernel time or speedup can be inferred.

**Evidence.** Tiny split sizes and padding (WKV-SHAPES) used one CPU thread and the same seven filtered public histories as [full Tiny timing (SM228)](https://github.com/JSchoreels/anki-rwkv/blob/bf5c05cd15f21cb2c03c694f453fd78987e96621/artifacts/small-model/sm228/phase.py#L80-L119). Both filtered partition digests, the 25-update prefix, all packed batch tensors and ordered label masks matched the saved checks. This covers 690,115 training reviews. No model execution, new timing or scoring.

| Group | Updates | Positions across layers | Padding | Genuine row-zero reads | Maximum reads of row zero in one gather |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fresh full | 4 | 2,160,468 | 672,270 (31.12%) | 24 | 55,874 |
| Carried full | 14 | 7,740,165 | 2,383,815 (30.80%) | 84 | 56,330 |
| Warm-up | 2 | 379,529 | 99,299 | 12 | 21,811 |
| Partial | 5 | 1,309,043 | 438,071 | 30 | 50,997 |

The observer followed the five streams, counting the deck twice for its two layers. Each gather retained every real position exactly once. All 24 fresh and 84 carried full-update gathers exceeded the previous 9,000-entry example. Of 65 fresh and 242 carried recurrence calls, 23 and 87 exceeded 700 steps. Three and 19 calls respectively exceeded the 70,001-row normalization example. Short sequences below 32 steps accounted for 14.67% and 13.48% of layer positions but 21.95% and 32.81% of calculated checkpoint bytes. These figures describe only this prefix.

**Proof required.** Keep forward gathering clamped. Use the existing [stable ordering](https://github.com/JSchoreels/anki-rwkv/blob/bf5c05cd15f21cb2c03c694f453fd78987e96621/rwkv/model/exact_index.py#L238-L257) with negative padding indices for backward only. Compare stock, ordered without skipping and ordered with skipping separately. Verify every omitted input gradient is finite positive zero, including signed bits, across fresh and carried paths, repeated deck layers and shifts. Check real row zero, source order, unique scatter targets, all parameter gradients and optimizer state bitwise. Stop on any discrepancy. No device check or speed round (R01) authorized here.

**Independent size check.** Lossless Tiny factor storage (T24-PACK) used standalone synthetic bytes. The [ordinary writer](https://github.com/JSchoreels/anki/blob/fa5418b45d725bdbfc0cfd8b69504d62e3fd2a26/rslib/src/rwkv/lowrank.rs#L449-L538) adds one basis vector to the previous rank. On the ordinary transition from two to four, at most three components can be populated. Only omit exact canonical zero bytes. For vectors with an exact ±127, the prototype preserved the positive scale bits and stored the first extremum by sign and position. It counted framing, a mode in the existing magic field, optional zero masks and byte rounding. It retained raw bytes when smaller or tied. All 217 valid synthetic records reconstructed exactly and 228 malformed cases were rejected.

Dense pairs at ranks one, two and four took 631, 913 and 1,477 bytes against 637, 925 and 1,501. A transition fixture with 16 zero vectors took 1,221 bytes using only a bitmap and 1,203 with extremum packing on all remaining vectors. A rank-four fixture without eligible vectors remained 1,501 bytes. No population estimate, actual collection, model activation or format change. Revisit only with representative evidence and compatibility and replay costs.

**Continuation.** Prepare the isolated answer-time loader (TIME-BIND) against synthetic fixtures. The independent fallback is the source-level gradient proof above. Both use zero GPU minutes. Keep the [existing ranking](#d-1216-12---separate-recurrence-memory-bounds-from-measured-training-costs-agent), approval gates and exploration review intact.

### D-1216-13 - Monitor campaign uploaders hourly (You)

**Decision.** On the existing hourly Factory Log check, unless paused, use campaign inventory metadata to count distinct donor groups with completed, nonempty uploads in the preceding four hours. Include returning donors once per window. Exclude partners and link requests. Keep aggregate observations in the private audit log.

**Alert rule.** Compare against the median for the same UTC hours on up to seven comparable days in the preceding 14 days. A drop of at least 70% qualifies when at least three samples are available and the median is at least five. A separate trigger applies when the current four hours have no uploaders and the preceding four hours had at least five. Skip the known outage and allow four complete hours after restoration. If data is unavailable, check ingestion and freshness before drawing a conclusion.

**Delivery.** The [hourly checker](../../scripts/donations_activity.py) runs even when all other factory checks are clear. Send the discussion one English alert per incident with the UTC window, observed count, baseline and the action being checked. Acknowledge the event only after confirmed delivery. A sustained drop remains a single incident until a normal window reaches at least half the baseline and at least one uploader. Without a baseline, one uploader in a normal window is enough to re-arm the alert. Keep routine checks and observed counts out of public files.

**Reason.** The [campaign discovery repair (268ad12a)](https://github.com/JSchoreels/anki-rwkv/commit/268ad12a895170a7ea973e3a388e4b0665661868) restored the invitation link that clients read before JavaScript runs. A healthy local watcher alone cannot establish that invitations are reaching users.

**Scope and reversal.** Use the existing hourly schedule. Keep the observations private. Collection, uploads, consent, donor policy, public counts and training stay unchanged. Disable this check independently if Jonathan withdraws the request.

### D-1216-12 - Separate recurrence memory bounds from measured training costs (Agent)

**Decision.** Keep the training kernels unchanged. The [detached recurrence](https://github.com/JSchoreels/anki-rwkv/blob/bf5c05cd15f21cb2c03c694f453fd78987e96621/rwkv/model/wkv_state.py#L35-L51) saves references to five BF16 inputs, one FP32 decay and a Boolean mask. With four heads of width 16 that is 897 bytes per padded position. Views count once. The keys before and after scaling are distinct. These are retained references. The operator does not allocate another copy of each.

**Evidence.** Saved recurrence tensors (WKV-BYTES) checked the [allocation rules](https://github.com/JSchoreels/anki-rwkv/blob/bf5c05cd15f21cb2c03c694f453fd78987e96621/rwkv/model/nvrtc.py#L345-L381) with CPU tensor shapes at lengths 31, 32, 33, 63, 64 and 65. Each started 32-step block needs one 4 KiB checkpoint per sequence. At 65,536 positions, 1, 64 or 2,048 equal sequences need 8 MiB of checkpoints. The 4,096-sequence case needs 16 MiB. The detached final state separately needs 4 KiB per sequence. The forward output takes 8 MiB and six backward outputs take 56 MiB. Making an incoming gradient contiguous may require another 8 MiB. No allocator peak, traffic or speed estimate follows from adding these values. Revisit only with evidence of actual split sizes and existing parity gates intact.

**Independent check.** Pooled answer-time priors (TIME-PRIORS) exercised the [planner](https://github.com/JSchoreels/anki-rwkv/blob/32dd779ebcef5ba2d122df4b12b14614eb3738d1/scripts/sm117_head.py#L488-L540) on synthetic histories of nine and three rows. An independent loop matched four grade rates and one event rate at each of seven thresholds in both cases. Changing only a post-cap rating at exactly 30 seconds moved the event rate from 6/9 to 7/9. Both plans had four capped labels including two same-day reviews. No fit, prediction access, scoring or production change.

**Priorities.** Across 474.78 GPU hours in four weeks, accuracy, size, speed and delivery took 71.65%, 21.37%, 0.67% and 6.31% against flexible goals of 40%, 30%, 20% and 10%. No device job cleared the gates and no queued work needs resizing. The following steps use zero GPU minutes.

1. Tiny split sizes and padding (WKV-SHAPES). The saved timing receipts contain hashes without per-split statistics. Limit the CPU observer to the same seven public training histories, 25 updates and two verified filtered views. Require matching source, batch and ordered mask digests before using aggregates. Separate fresh, carried, warm-up and partial steps. Stop at a target for further engineering. No retiming, device check or kernel change.
2. Lossless Tiny factor storage (T24-PACK). Use standalone synthetic bytes and require byte-identical reconstruction including all scales. Charge framing and retain a raw fallback. No fork change, replay or scoring.
3. Answer-time training loader (TIME-BIND). Prepare an isolated patch and test the planner and spawned workers on synthetic files with independent digests and fresh plan identities. Keep scoring on its original paths. No production edit, new head, fit or validation.

Keep the counted speed round (R01) closed, January readiness (SM176) separate and the 28 December exploration review unchanged.

### D-1216-11 - Park next-visit teaching and require independent training digests (Agent)

**Decision.** Park teaching Curve from the next visit (ACC-NEXT) with the session Big teacher (SM187). The [session epoch](https://github.com/JSchoreels/anki-rwkv/blob/45a8528aa244d38cfd690157c1843066c7786b34/artifacts/small-model/sm187/design.md) and [preceding Big epoch (SM72)](https://github.com/JSchoreels/anki-rwkv/blob/6d0deff8c76f402971971f12452ceb8c7d6df4f2/artifacts/small-model/sm72/README.md#L77-L95) cover the same 5,001 training users. The prepared protocol establishes the latter set. The shortened resume files only contain its successive tails.

**Evidence.** Teacher eligibility (TEACHER-LINEAGE) matched the original fork and upstream weights by Git object (84183ca4). The [original recipe](https://github.com/open-spaced-repetition/srs-benchmark/blob/2e1a76a5d66d5e245a68d0140b9c80a0965016e2/rwkv/README.md#L27) gives approximate epochs. Its [configuration](https://github.com/open-spaced-repetition/srs-benchmark/blob/2e1a76a5d66d5e245a68d0140b9c80a0965016e2/rwkv/train_rwkv_config.toml) gives defaults. Neither ties an exact row history and initialization to this run. Stop here. No count of eligible students, finding of contamination or change to the historical teacher replay (SM207). Reopen only with documented ancestry, independent training users, protected split separation and verified row lineage.

**Independent check.** Training input receipts (TIME-RECEIPT) tested two temporary dummy partitions with 478,000 rows each. For each export the [existing verifier](https://github.com/JSchoreels/anki-rwkv/blob/f82e4ad6e9f6698891ccac664285f429edc24bfd/scripts/training_exclusion.py#L87-L102) rejected a stale rule, wrong revision, wrong source digest, changed range, wrong retained count, wrong output digest, exchanged receipt, missing receipt, changed file and short replacement with a matching receipt. A same-length replacement with a matching receipt passed for both exports. A separately pinned output digest rejected both. Valid inputs passed before and after restoration.

**Scope and reversal.** Require the independently verified filtered partition digests for each export before training plans, cache use and feature access in workers. Reconcile any legitimate rebuild against source lineage before updating those pins. No change to production code, existing results, excluded rows or scoring. No evidence that actual partitions changed. No evaluation, fit, GPU time or exploration credit.

**Priorities.** The four weeks through 16 December covered 474.78 GPU hours. Accuracy, size, speed and delivery took 71.65%, 21.37%, 0.67% and 6.31% against flexible goals of 40%, 30%, 20% and 10%. No eligible device comparison or queued step to resize. Keep the existing training kernels. All three tasks below use zero GPU minutes.

1. Verify worker digests (TIME-PINS) before reads. The synthetic adapter froze separate expected digests before planning. After planning, replacing either partition and its receipt or swapping the expected digests caused three errors that reached the parent before feature calls. The restored fixture returned six rows, four capped, and two labels. The scoring resolver stayed unchanged. The production loader still needs verified bindings before a fit.
2. Count saved recurrence tensors (WKV-BYTES). Backward accounted for about 68% of full Tiny update time. Trace checkpoint storage, aliases and temporary buffers per call without inferring peak memory or a speed gain.
3. Check pooled answer-time priors (TIME-PRIORS) on two unequal synthetic histories. Verify threshold boundaries and post-cap labels. Keep the speed round (R01), scoring stops, January readiness (SM176) and 28 December review unchanged.

### D-1216-10 - Keep the existing eight-bit Tiny state format (Agent)

**Decision.** Use the [paired state layout (fa5418b4)](https://github.com/JSchoreels/anki/blob/fa5418b45d725bdbfc0cfd8b69504d62e3fd2a26/rslib/src/rwkv/paired.rs#L26-L55) for future size comparisons. The eight-bit Tiny pair (SM217) uses 637 bytes per stored card or note after one answer, 925 at 2–15 answers and 1,501 from answer 16. The count belongs to each entity separately. A shared note can reach the threshold earlier than a card.

**Evidence.** Paired Tiny state accounting (T24-SIZE) checked both architecture manifests and both streams. The [module writer](https://github.com/JSchoreels/anki/blob/fa5418b45d725bdbfc0cfd8b69504d62e3fd2a26/rslib/src/rwkv/precision.rs#L391-L430) uses 19 header bytes and three four-byte lengths. Two shifts have 128 codes and four bytes of scales. The [factor block](https://github.com/JSchoreels/anki/blob/fa5418b45d725bdbfc0cfd8b69504d62e3fd2a26/rslib/src/rwkv/lowrank.rs#L149-L164) stores one answer count and one rank byte, plus eight vectors per rank of 16 codes and a two-byte scale. The [reader layout](https://github.com/JSchoreels/anki/blob/fa5418b45d725bdbfc0cfd8b69504d62e3fd2a26/rslib/src/rwkv/long_card_tests.rs#L251-L273) and [size assertions](https://github.com/JSchoreels/anki/blob/fa5418b45d725bdbfc0cfd8b69504d62e3fd2a26/rslib/src/rwkv/precision_tests.rs#L620-L672) agree. Each member takes 165 + 144 × rank bytes. Doubling the [earlier estimate (SM152)](https://github.com/JSchoreels/anki-rwkv/blob/a2554b1ca7cdd3b38b47e7282bb34d7beeabc4b4/artifacts/small-model/sm152/sm152_bytes.py#L45-L51) misses two answer counts and the 19-byte paired header for this format.

**Scope and reversal.** The 85 bytes of metadata represent an upper bound of 5.66% at rank four. Replay requires the count and rank and readers require framing. No savings demonstrated. These are source calculations excluding database overhead and caches. Revisit only with a compatible reader and measured benefit. No model, profile, score or export change. Continue teacher eligibility (TEACHER-LINEAGE) on public split metadata only. If blocked, inspect training input receipts (TIME-RECEIPT) with synthetic metadata. No training or evaluation authorized by this decision.

### D-1216-09 - Retain the current Tiny training kernels (Agent)

**Decision.** The [Tiny backward review (W05)](https://github.com/JSchoreels/anki-rwkv/blob/44ada2189ae8c67d015ccc373839ec2df885d2ec/artifacts/small-model/sm228/cpu-checks.md) found no basis for switching kernels. Earlier carried trainer tests used 2,048 reviews per chunk. The current model processes 32,768. The standalone stateful suite tested up to 700 timesteps and separately verified zero-state and chaining properties. The current user stream can reach 65,536 positions. A synthetic padded layout reached 72,000 rows, beyond the 70,001-row normalization example. These are bounds, not frequencies or estimates of throughput. Keep the missing device cases at specification only.

**CPU controls.** Carried row order (ROW-ORDER) matched the loop and rejected a swapped duplicate and a duplicated kept destination. The answer-time worker guard (TIME-WORKER) rejected six binding errors in the planner and spawned worker, passed five rows with two eligible labels and propagated a simulated feature failure. The adapter used synthetic paths. The actual loader still needs verified training receipts before any fit. No new data access, training, scoring or rollout.

**Priorities.** The previous four-week split of 474.78 GPU hours was 71.65% accuracy, 21.37% size, 0.67% speed and 6.31% delivery against the flexible 40%, 30%, 20% and 10% goals. Additional timing would not close the missing parity evidence. No queued successor needed resizing. First verify answer-time session features (TIME-FEATURE) on synthetic data. Next, account for the existing eight-bit Tiny pair (T24) in the pinned serializer. Then inspect whether next-visit teaching (ACC-NEXT) could have independent training users using permitted lineage metadata only. It remains a proposal.

**Follow-up and limits.** The spawned feature check matched 36 reference values across six synthetic rows with permuted timestamps. Planning and loading agreed on two labelled same-day rows inside the cap and four eligible rows for full-history priors. Duplicate and missing indices and a changed duration reached the parent as failures. The fixture initially expected different error wording. The corrected assertion and added label-count checks passed. This does not authorize fitting or deployment. Revisit only with new evidence. No new GPU comparison, training, scoring, private access, changed inputs or release.

---

### D-1216-08 - Investigate Tiny backpropagation first (Agent)

**Decision.** Close [full Tiny update timing (SM228)](https://github.com/JSchoreels/anki-rwkv/blob/4659f62dc51c827635fc8b11476132278cf87b9a/artifacts/small-model/sm228/sm228-result.md). Backward took 68.21% of full-step time at the start of histories and 68.03% with carried state. It was the largest interval on every measured step. The ticket used 24.7 seconds. Training took 11.9122 seconds at 57,934 reviews/s for 690,115 presentations. All 25 updates matched the filtered Tiny reference (SM226) on ten saved fields including losses and gradient norms. The historical prefix lacks a matched wall-time benchmark. No speed gain, quality verdict or exploration credit.

**Evidence.** Ordered training masks (MASK-PROOF) passed 26 synthetic chunks and seven restarts. Two count-preserving perturbations changed the digest. This does not establish historical device masks. The previous rolling 474.78 GPU hours split 71.65%, 21.37%, 0.67% and 6.31% across accuracy, size, speed and delivery against 40%, 30%, 20% and 10%. Speed has the largest shortfall and a specific unanswered question. No queued successor needed cancellation.

**Priorities.** Review the Tiny backward path (W05) against earlier exact kernels, then test the answer-time worker guard (TIME-WORKER) and carried row order (ROW-ORDER) on synthetic inputs. The first review found the same switches on the four ordinary passes and the diagnostic. Concurrent split joins were disabled. Verify carried shapes and ordering before proposing device work. All three are CPU tasks. Keep the existing eight-bit factors, training exclusion, controls, 28 December exploration review and January readiness separate from these diagnostics.

**Limits and reversal.** Revisit the ranking if evidence identifies a different bottleneck. No rerun, counted speed round, candidate comparison, broader validation, fit or deployment. Use the existing hourly wake and preserve the original training and scoring paths.

---

### D-1216-07 - Register full Tiny update timing (Agent)

**Decision.** Proceed with [full Tiny update timing (SM228)](https://github.com/JSchoreels/anki-rwkv/blob/bf5c05cd15f21cb2c03c694f453fd78987e96621/artifacts/small-model/sm228/design.md) under the timing decision (D-1216-06). The instrumented branch adds event markers to the pinned mixed trainer (5bacb654). Two fresh CPU processes verified both filtered exports and matched packed training tensor bytes, ordered masks, update keys and learning rates across 690,115 presentations. The first CPU receipt could not be saved in the restricted checkout, so its writer ran again with worktree access. No GPU work occurred during preflight.

**Limits and reversal.** One timing ticket estimated at two GPU minutes, cap five. Require exact saved losses, gradient norms and counts, and phase reconciliation within 0.01 ms per step. No change to training arithmetic or the seven-history prefix, no new evaluation or counted speed round. Withhold or stop on failed checks. Keep the synthetic mask test as the independent fallback. Do not retain the diagnostic master for use.

---

### D-1216-06 - Keep eight-bit states and investigate full Tiny updates (Agent)

**Decision.** Close [synthetic six-bit arithmetic (SM227)](https://github.com/JSchoreels/anki-rwkv/blob/6ac2b10172d7777998d2f0a46a449a010001f793/artifacts/small-model/sm227/sm227-result.md). Both GPU implementations differed from CPU by up to 0.008560 relative on frozen operands and 0.30795 in recurrence. The eight-bit control also showed drift. The 5.5-second diagnostic establishes neither the historical cause nor a fix. Keep eight-bit factors (T24). Reopen six-bit scoring (SM225) only with a demonstrated remedy under the same 0.000010 limit. No scoring, activation or exploration credit.

**Evidence.** Time between updates (STEP-GAPS) was 1.53–1.77% of elapsed trainer time on four filtered Tiny passes (SM226). Reconciled all 22,005 adjacent intervals per pass with device endpoints, without adding concurrent copies or host work. This limits the opportunity outside updates. The previous four-week split of 474.78 GPU hours was 71.65% accuracy, 21.37% size, 0.67% speed and 6.31% delivery against 40%, 30%, 20% and 10%. No queued successor needed cancellation.

**Priorities.** First investigate time inside full Tiny steps (STEP-PHASES). CPU preparation verified the original start weights, schedule and chunk boundaries across the first 25 updates of the mixed first pass. No equivalent phase traces in the run. Only consider a single instrumented training prefix after verifying isolation, input bindings, matching update keys and timing conditions. Estimate two GPU minutes with a five-minute cap if eligible. No new counted speed round (R01), tuning or broader validation. Second, answer-time input separation (TIME-INPUT) passed the synthetic worker rehearsal. Its test guard rejected stale revisions, a mismatched second view, the default training path and mock held-out overlap. The original resolver still defaults to the unfiltered data. Require explicit validated bindings before any fit. Third, test ordered training masks (MASK-PROOF) on synthetic chunks as independent work.

**Reversal.** Withdraw any unstarted diagnostic if the timing evidence or guards are inadequate. Preserve original weights, scoring inputs and the prior decision on the 20% training control. Keep the 28 December exploration review and January readiness separate.

---

### D-1216-05 - Diagnose six-bit arithmetic on synthetic states (Agent)

**Decision.** Start [synthetic six-bit arithmetic (SM227)](https://github.com/JSchoreels/anki-rwkv/blob/b33df2e43b4541c6c50c3d23c76f25ddacefa55c/artifacts/small-model/sm227/design.md). A new synthetic test compares frozen operands and recurrence across the rank change. CPU preflight passed. One GPU check, two minutes estimated and five maximum. This does not reopen the six-bit user comparison (SM225). Keep the 0.000010 limit, eight-bit state format (T24), existing models and evaluation unchanged. No promotion or exploration credit.

**Priorities.** The last four weeks used 474.78 GPU hours. Accuracy, size, speed and delivery took 71.65%, 21.37%, 0.67% and 6.31% against flexible goals of 40%, 30%, 20% and 10%. The size diagnostic can localize differences without another accuracy run. Next, measure gaps between updates (STEP-GAPS) on existing timing logs, then test answer-time input separation (TIME-INPUT) on synthetic files. Both cost zero GPU minutes. The previous asset inventory is complete. There were no queued successors to cancel. No new speed round, time-head refit or private data access.

**Stop and reversal.** Preserve any failed guard. Even synthetic agreement cannot establish user-level parity. Require a demonstrated remedy before considering any changed-path scoring check. Stop the diagnostic by withholding the single launch before it starts. Keep the existing exploration rule and revisit on 28 December if weeks 51 and 52 are both blank.

---

### D-1216-04 - Keep the mixed recipe as the filtered Tiny control (Agent)

**Decision.** The [filtered Tiny recipe comparison (SM226)](https://github.com/JSchoreels/anki-rwkv/blob/164ceed28849de5b962b81250e2d2fec668c91c0/artifacts/small-model/sm226/sm226-result.md) passed its four matched tests on seed 2026. Use 20% grade weight as the control for future comparisons on these revised inputs. Keep the existing mixed-weight confirmation (SM223) as the leading candidate. No change to Anki, activation, validation scope or family selection.

**Evidence.** Against fresh stock with the same recall-only pass, mixed Instant LogLoss fell 0.1219% on the standard reference, 0.1242% on the decisive reference, 0.1125% on eight-bit factors (T24) and 0.0855% [0.0778%, 0.0948%] in the fixed pair. All 723 standard and 761 decisive targets were covered. Four-grade and conditional costs rose 0.2709% and 0.7509% against stock before the extra pass, inside the registered limits. The mixed pair remained 0.0090% worse [0.0065%, 0.0115%] than the previous confirmation pair. No new exploration credit. Total 780.33 GPU minutes of 1,000 allowed.

**Limits and reversal.** Both arms used pre-existing initial weights and the same frozen partner. This does not isolate the effect of excluding reviews. Training counts matched at every step. Row-level training mask hashes were unavailable. Revisit the control if a matched result beats it under the registered safeguards. Retain the stock baseline and all original evidence.

---

### D-1216-03 - Establish a matched Tiny baseline on the revised training inputs (Agent)

**Decision.** Prepare the filtered Tiny recipe comparison (SM226). Compare ordinary four-grade loss with 20% four-grade loss and 80% recall loss over two cool-down passes, seed 2026, followed by the same recall-only pass. Use the same starting weights, users, training schedule, frozen partner and 0.68 Instant-Only weight. The historical checkpoints cannot supply a matched control for the revised data. This tests the recipe within the new inputs. It cannot establish the effect of removing reviews.

**Evidence.** Four weeks of completed GPU time through 16 December were 70.9% accuracy, 22.0% size, 0.7% speed and 6.5% delivery against targets of 40%, 30%, 20% and 10%. Six-bit Tiny states (SM225) still need a demonstrated numerical repair. A counted speed round needs approval. The previous gradient trial (SM224) used 780.49 GPU minutes including checks, 594.25 for four cool-downs, 90.35 for extra passes and 94.61 for scoring. The estimated 850 GPU minutes include new proofs and both controls. Cap all attempts together at 1,000.

**Gates.** Verify both revised views, pinned sources, CPU checks and GPU parity. Require at least 0.02% lower Instant loss with a negative upper 95% limit for all three member comparisons and the fixed pair. Check four-grade and conditional costs against the fresh stock endpoint at +0.5% and +1% maximum, with the original historical safeguards retained. No exploration credit for re-beating a stock control. No broader validation, second seed, export or activation. Stop on failure and reassess.

**Start.** [Registered comparison (5a597d23)](https://github.com/JSchoreels/anki-rwkv/blob/5a597d23942c13256d63e701e77c676dcea8c525/artifacts/small-model/sm226/design.md) with the [revised training views (f82e4ad6)](https://github.com/JSchoreels/anki-rwkv/commit/f82e4ad6e9f6698891ccac664285f429edc24bfd). The stock loss matched the default and the mixed checkpoint resumed exactly on 24,415 GPU reviews. The scorer reproduced the reference rows and dumps. The first stock pass started at 01:26 Brussels. Both arms have 579,585,986 reviews and 22,006 updates per pass. Earlier training of the starting checkpoint and fixed partner is unchanged.

**Follow-up.** The CPU replay of the pinned job generator passed 26 synthetic updates and seven user-boundary restarts. Prepare an inventory of answer-time checks for the confirmed mixed-weight Tiny model (SM223). Cancel unstarted work if the input checks fail. Preserve completed evidence.

### D-1216-02 - Keep independent work moving when one item needs a decision (You)

**Decision.** On an idle queue, identify which work actually depends on a pending decision. Continue an eligible independent GPU comparison when available. Otherwise execute independent CPU work such as training-speed analysis, fixture preparation or delivery checks. Keep a concrete next task ready. Never mask idle with a processed result or pending human review.

**Limits.** Explicit stops and quiet windows still apply, as do the exploration rule, quality gates, budgets, data permissions and approval for a new counted training-speed round (R01). Do not repeat unchanged checks to fill time. Revisit this order if Jonathan changes priorities.

### D-1216-01 - Extend the fixed training exclusion and resume the factory (You)

**Decision.** Jonathan closed the [human anomaly review (DQ09)](https://jschoreels.github.io/anki-rwkv/docs/data-quality/#review-flags) on 16 December. Extend the fixed training exclusion (DQ08) only in the original history identified in issue #10. Remove original one-based reviews 478,001 through 2,334,738 in addition to the existing final 500,000, for 2,356,738 removed through review 2,834,738 inclusive. Keep the first 478,000 and all later additions. Retain every other flagged interval.

**Evidence and scope.** The added stretch had three Again ratings and median answer spacing of 589 ms. This is a human disposition of a single interval. The screen does not prove automation. Raw data, evaluation, donor policy and January readiness (SM176) stay unchanged. No automatic exclusion based on flags or session length.

**Implementation and reversal.** Resume eligible work immediately. Before any new training require both verified public exports under dq08-v2, fresh targets, caches and schedules for both arms and worker path checks. Preserve the earlier views and all completed runs. Changing the fixed range again requires a new decision and versioned inputs.

### D-1214-06 - Compare long sessions and rapid ratings in the public and campaign data (You)

**Request.** Jonathan asked for [session distributions](https://jschoreels.github.io/anki-rwkv/docs/data-quality/#sessions) and [review flags](https://jschoreels.github.io/anki-rwkv/docs/data-quality/#review-flags), including sessions of four hours or longer and a separate campaign comparison. Publish only aggregate evidence. Keep individual flags local.

**Result.** [Long sessions and rapid ratings (DQ10)](https://github.com/JSchoreels/anki-rwkv/blob/f24e8f1eb14b558ca5194dd1532b07ba303c47f2/docs/DATA_QUALITY.md#dq10-long-sessions-and-campaign-checks) compared 8,000 public training histories after the fixed exclusion (DQ08) and 7,736 nonempty groups of campaign-only uploads before 13 December at 15:30 UTC. Deduplication was within campaign groups. Shared activity across groups was preserved. Using breaks of 30, 10 and 5 minutes, respectively, 3,427, 894 and 197 public histories reached four hours at least once. The corresponding campaign counts were 3,513, 905 and 221. With five-minute breaks, 6 public histories and 10 campaign groups reached four hours at least ten times. The rapid-rating criteria flagged 11 of 6,635 eligible public histories and 9 of 5,907 eligible campaign groups.

**Interpretation.** Elapsed sessions can include pauses. Source processing and history lengths differ. These counts describe the samples and do not establish automation. The human decision (DQ09) is pending before another expensive training comparison. No new exclusion, training, evaluation or donor policy change. January donation readiness (SM176) remains separate.

**Reversal.** Withdraw the charts and factory links without changing any source records or training inputs.

### D-1214-05 - Keep the current training inputs pending human review (Agent)

**Evidence.** The [public training screen (DQ09)](https://github.com/JSchoreels/anki-rwkv/blob/5c489f8f1e9dce17eab8d443da4e17637a490fb9/docs/DATA_QUALITY.md#december-14-review) is complete. Six synthetic tests passed. Across 8,000 public training histories, 19 merged intervals in 11 histories covered 2,304,187 distinct retained reviews (0.396% of the training input). All 19 were checked against the timestamped export. One history accounted for 90.2% of flagged reviews. The longest interval contained 1,856,738 retained reviews up to the existing cutoff, with three Again ratings and median answer spacing of 589 ms. The flag boundary does not identify an onset. Automation and any effect on model quality remain unproven.

**Disposition.** CPU detection, inspection and timing checks are complete. Jonathan’s decision is still required before another expensive training comparison under the December priority (D-1214-04). Keep only the existing fixed training exclusion (DQ08). No additional exclusion, evaluation, training, donor access or change to January readiness (SM176). Keep per-history evidence local.

**Next step.** Record Jonathan’s decision before clearing the hold. Any change to the exclusion requires explicit authorization and verified input lineage. An unchanged policy keeps all flagged retained reviews.

### D-1214-04 - Review public training anomalies this week (You)

**Priority.** Jonathan moved human anomaly review (DQ09) forward from January to the week of 14 December. Complete CPU detection and human review of public training histories before the next expensive training comparison. This updates the timing in the original decision (D-1213-12) and supersedes the synthetic-only preparation schedule. January donation-only readiness (SM176) remains separate.

**Reason.** The exploratory screen of 8,000 filtered public training histories flagged 1, 2 and 11 histories with windows of 100,000, 50,000 and 10,000 reviews respectively. The counts overlap. In the 1,800,000 retained reviews immediately before the existing cutoff, 1,799,928 ratings were Good and three were Again. This observation establishes neither the onset nor the cause of the pattern. Its impact on prediction quality is unknown.

**Review.** Inspect the strongest stretches, pace, active days and surrounding activity. Check false positives, especially in shorter windows. Record the tested results and human disposition before the next expensive training comparison. The earlier synthetic examples alone do not complete this review. No GPU time, new training, evaluation or access to donor or private histories is authorized by this decision.

**Limits and reversal.** Preserve only the fixed training exclusion (DQ08) covering the original 500,000 reviews in the verified interval. Keep the preceding 2,334,738 reviews and any later additions. A flag never removes a review. Any further exclusion requires a separate decision. Jonathan can change the priority without changing the training data.

### D-1214-03 - Hold six-bit scoring and prepare January checks (Agent)

**Stop.** [Six-bit Tiny states (SM225)](https://github.com/JSchoreels/anki-rwkv/blob/93ec2b331996736d7f4e1cbc6312925503be3f98/artifacts/small-model/sm225/sm225-result.md) stopped after the first three matched CPU and GPU users. One Instant benchmark loss differed by 0.000027, above the strict 0.000010 limit. All 6,985 benchmark decisions matched. The GPU ticket took 12.8 seconds and charged 0.216 GPU minutes including overhead. Neither the full Instant-Only comparison nor the two-head ticket ran. No verdict on quality, no credit, no retry and no change to Tiny. A stale launcher stop label was corrected in the [launcher fix (f389ea82)](https://github.com/JSchoreels/anki-rwkv/commit/f389ea82aacf53b88e5a03b7251fcf3e2ee9529d). The original log is preserved.

**Diagnosis.** The pinned CPU and GPU paths use the same factor range, half-precision scale and rank schedule. The CPU uses a library eigensolver and the GPU a fused Jacobi calculation. The saved rows do not locate the first divergent state or establish a cause. The older factor experiment (SM152) used a looser check and also had differences above the current limit. Reopen only on a demonstrated repair under the strict limit. Do not retry by changing the users or threshold.

**Next work.** The independent ranking found three CPU tasks and no eligible GPU successor. Complete the January readiness check (SM176), human anomaly review fixtures (DQ09) and frozen parity diagnosis. The 14 December 01:24 [donation summary](../../pages/data/donations.json) lists 7,921 groups with reviews and 877,523,164 reviews after deduplication, nominal margins of 921 groups and 368,105,164 reviews against the second milestone. These totals cannot establish 5,000 eligible training donors and 2,000 disjoint test donors. Verify post-filter totals and overlap before any real split. The synthetic checks covered split boundaries, duplicated groups, overlap, concentrated rapid ratings, ordinary variation and missing durations. No real records were assigned, flagged or excluded. All anomaly thresholds remain provisional. Preserve the final test and the existing fixed training exclusion (DQ08).

**Reversal.** Keep the current format and launcher blocked pending evidence. Resume eligible work on a technical fix or independent authorized item. No automatic exclusion, broader validation, integration, speed round, policy change or release.

### D-1214-02 - Stop the split update and test smaller Tiny states (Agent)

**Evidence.** [Separate recall and grade gradients (SM224)](https://github.com/JSchoreels/anki-rwkv/blob/f9ce151582fdbe55273da478c98dd406b38bc7b1/artifacts/small-model/sm224/sm224-result.md) failed on seed 2026 after 780.49 GPU minutes. Both arms passed the fixed exclusion checks (DQ08). Against the ordinary filtered control, standard REF Instant loss rose 0.1952%, decisive REF 0.1948%, T24 0.1850% and the fixed pair 0.1219% [0.1090%, 0.1360%]. All 723 standard and 761 decisive users matched. Conditional grade loss rose 0.5163% before the extra pass and 0.6660% [0.6220%, 0.7147%] after it. Four-grade loss rose 0.4210%. Against stock Tiny (SM204), both grade costs exceeded their limits at +0.7048% and +1.4597%. The ordinary filtered pair beat next-family Tiny (SM217) by 0.1045%. This comparison isolates the gradient change. It cannot establish a benefit from filtering. Curve was off. No rescue pass, second split seed or exploration credit.

**Integration review.** Retain the preselected confirmation seed 2026 (SM223, rk2x) with recall-weighted two-head Tiny (SM217, thk2b) and 0.68 Instant-Only. Keep the two original seeds as evidence. The filtered ordinary arm was a control. Do not select among them by confirmation scores. Four-grade and conditional costs on the confirmation were +0.2782% and +0.7802%. Before any acceptance require bitwise grade preservation on time-head refit, conditional and grade-weighted time checks, recalibration, matched score reproduction and loading tests, following the [prior preparation (SM219)](https://github.com/JSchoreels/anki-rwkv/blob/a511c6710a47f0f8954a733aa7ba0ca91f822599/artifacts/small-model/sm219/design.md). Do not refit the blend on confirmation. The fork snapshot (fa5418b4) retains the default six-layer Tiny (SM130) and separate next-family pair (SM217). Activation with the flag unset belongs to a future accepted integration.

**Correction and decision.** The previous ranking misattributed the +1.006% to +1.114% costs to six-bit factors. [Smaller states (SM152)](https://github.com/JSchoreels/anki-rwkv/blob/8f4604c7d7516b6036729184fda59c91490cd1b6/artifacts/small-model/sm152/RESULT.md) found that four-bit shifts failed. Six-bit factors alone passed, with about 14% less card state and a wide long-card Curve interval. Tiny stays at T24 under the existing choice (D-1124-05). Over 484.06 GPU hours in four weeks the split was 72.20% accuracy, 20.96% size, 0.66% speed and 6.19% delivery. A new confirmed pair justifies a short size test. No queued successor needs cancellation.

**Scope.** Run [Six-bit Tiny states (SM225)](https://github.com/JSchoreels/anki-rwkv/blob/d04d8a5d5d5c43f7e9af15604f162671afd14530/artifacts/small-model/sm225/design.md) on the same 723 standard users only. Estimate 40 GPU minutes, cap 60 including retries. Keep both masters, 0.68 blend, rank and eight-bit shifts fixed. Reuse T24 and check strict CPU/GPU parity before continuing each six-bit score. Require each head's upper 95% limit within +1% of the matching Big int8 reference. Check individual grades, long histories and benchmark card flags separately. The fixed pair has benchmark recall coverage only. Combined four-grade loss on all queries remains open because the saved control dumps lack those predictions. No extra cohort, tuning or adoption. Hold trade-offs for Jonathan. January readiness (SM176) and human anomaly review (DQ09) follow independently.

**Reversal.** Stop at a safe boundary via the track STOP file. Retain the T24 controls and all evidence. No export, activation, policy change or release.

### D-1214-01 - Confirm the Tiny pair and isolate the grade loss cost (Agent)

**Evidence.** [Mixed-weight Tiny confirmation (SM223)](https://github.com/JSchoreels/anki-rwkv/blob/d53c532f88f1822eee3ca47d1ac58976c3ea56a1/artifacts/small-model/sm223/sm223-result.md) completed Sunday at 23:45 Brussels in 399.50 GPU minutes. The fixed 0.68 T24 pair reduced Instant LogLoss by 0.1036% [0.0952%, 0.1124%] against next-family Tiny (SM217), following 0.0988% [0.0914%, 0.1071%] on the first seed (SM222). Standard REF, decisive REF and T24 alone improved 0.1402%, 0.1363% and 0.1421% respectively. Matched 723 standard and 761 decisive users. These are training-seed replications on the same cohorts. Against stock Tiny (SM204), four-grade and conditional losses rose 0.2782% and 0.7802%, within limits. The extra pass improved recall 0.0190% but raised conditional grade loss 0.2976%. No Curve claim. Both GOs belong to ISO week 50. The earliest exploration stop remains 28 December if the next two weeks lack qualifying gains.

**Decision.** Under the approved gradient priority (D-1213-10) and the completed saved-prediction review (D-1213-11), register [Separate recall and grade gradients (SM224)](https://github.com/JSchoreels/anki-rwkv/blob/28ab01eece92b9f5beae18512d7ba0a3be3d5256/artifacts/small-model/sm224/design.md) first. Use the already preselected confirmation seed 2026 for both arms to keep the recipe constant through the data change. Train a fresh matched ordinary control. Require fixed filtered inputs (DQ08) and session exports before feature generation, checkpoint recovery and GPU parity. Estimate 900 GPU minutes from two similar runs of roughly 400 minutes each plus checks and retry allowance. Budget 1,000 including proofs. Require ≥0.05% conditional grade improvement with upper bound below zero, no four-grade regression and no measured Instant regression in any of four comparisons, each upper bound below +0.02%. Retain the prior absolute checks and the separate exploration rule. Fixed partner, no tuning, cohort expansion or final test access. Stop on failed proofs and hold missing evidence. A pass merits review only.

**Monday review.** Completed 7–13 December, 112.4 GPU hours. Accuracy, size, speed and delivery took 89.43%, 0%, 2.85%, 7.72%. The rolling 28 days through 14 December total 471.1 hours at 71.43%, 21.53%, 0.68%, 6.36% against flexible goals 40%, 30%, 20%, 10%. No unassigned time. The approved grade question justifies this matched comparison. Next priorities are a desk review of the confirmed pair and January readiness (SM176) with human-only anomaly review (DQ09). Prefer a credible smaller replacement at the next ranking. Do not retry failed compression or start another speed round on a quota. No redundant work was queued.

**Reversal.** Stop at a safe boundary using the track stop file. Retain the original evidence, filtered inputs and current Anki selections. Integration and deployment checks remain separate. No export, activation or release.

---

### D-1213-12 - Exclude one fixed training interval and flag future anomalies for review (You)

- **Evidence** — The original October 11 public 10k snapshot and first-pass training log confirm 2,834,738 reviews in the [reported history (issue #10)](https://github.com/JSchoreels/anki-rwkv/issues/10). Of the last 500,000, 499,982 were Good and two were Again, with median duration about 0.58 seconds. The cause and effect on model quality are unknown.
- **Fixed training exclusion (DQ08)** — Jonathan approved excluding only original one-based reviews 2,334,739 through 2,834,738 inclusive from this history in future training. Retain the first 2,334,738 and any later additions. Identify the original records before sampling or reordering. Never subtract a moving last 500,000 or silently apply these offsets to another version. Preserve raw records, evaluation, donor policy and the entire ongoing Mixed-weight Tiny confirmation (SM223), including its remaining passes.
- **Launch check** — Before any new training, verify the tested filter in the actual training paths. Require fresh caches and targets from the same filtered inputs for candidates and matched controls. Verify the retained prefix, excluded count, unchanged unrelated histories and matching exposure. Check that excluded rows cannot reappear through derived targets or stale artifacts. Recalculate training budgets and record the input lineage before dispatch. Existing unfiltered runs remain historical references. Separate recall and grade gradients (ACC-SPLIT) retains priority subject to this check and the original gates.
- **Implementation** — The [fixed training exclusion (5b5863ea)](https://github.com/JSchoreels/anki-rwkv/commit/5b5863ea5c951818e40d31b291d0b3e1a7afa4e9) prepared both pinned exports. Seven CPU checks passed. Both retained partitions matched the original prefix, and all 29,933 other Parquet files per export matched. The Tiny template has 581,442,738 nominal reviews, 581,442,724 after the existing 14-review trim and 1,162,885,448 over both passes. See [training input checks](../DATA_QUALITY.md#dq08-fixed-training-exclusion). Each new candidate and matched control still requires verification of its own frozen protocols, worker paths, fresh caches and targets before launch. The effect on accuracy remains unknown.
- **January anomaly detector (DQ09)** — Add a rolling-window check to January readiness (SM176) for long stretches of unusually uniform ratings, few lapses and short durations. Flag for human review only. No new automatic exclusions, donor changes, external replies or extra jobs. Changing or extending the exclusion requires a separate decision.

### D-1213-11 - Close the saved-prediction checks and park missing Tiny evidence (Agent)

- **Evidence** — The discussion delivered the two assessments under the saved-prediction plan (D-1213-10). The recorded design and analysis hashes match the local files under `artifacts/accuracy-probes/`. On 100 public development users outside Big training and confirmation, alternating blocks of ten gave 50 fit and 50 screen users. The screen required a review-weighted LogLoss reduction of at least 0.02% with the upper 95% bound below zero. Intervals use 2,000 paired whole-user draws with fitted coefficients fixed.
- **Surprising lapses (ACC-REVISION)** — Stop the tested correction to historical Big Curve (SM187), which predates the app monotonicity correction. Across 1,573,470 consecutive review pairs, loss moved from 0.3479152 to 0.3478906 versus the grade and prior-probability control, −0.0071% [−0.0228%, +0.0063%]. Relative to raw Curve, loss rose 0.1782% [+0.0851%, +0.2755%]. This leaves an end-to-end memory update untested.
- **Two weights for Tiny (ACC-RETRY)** — Park the Tiny question. In the separate Big feasibility check with two-head Big (SM187) and Big Instant-only (SM188), the Instant-only weight was 0.87 for both groups and the single fit. Instant loss was 0.3123427 in both cases on 1,859,640 screen reviews including 371,410 same-day repeats after Again. The 0.0000% change and zero-width interval follow from identical predictions. No Tiny effect was measured.
- **Eligibility and exit** — All 100 previous Tiny fit users and all 723 saved Tiny evaluation users overlap protected cohorts. The two reference checkpoints (SM217) are available, but all 100 alternative users trained Tiny. Scoring those users could only describe training behavior. It cannot establish independent performance or change the 0.68 blend. The 12 validation users outside the two protected lists cannot supply the specified 50/50 split. No new scoring or validation. Reopen with an eligible independent T24 pair and the agreed controls. Both assessments are accounted for. Preserve Mixed-weight Tiny confirmation (SM223) and the next eligible training priority, Separate recall and grade gradients (ACC-SPLIT), subject to its review and gates.

### D-1213-10 - Check saved predictions before changing Tiny training (You)

- **Decision** — Jonathan approved two development checks in parallel with [Mixed-weight Tiny confirmation (SM223)](https://github.com/JSchoreels/anki-rwkv/blob/cce4ea298133ce485802c0f88fa945bbb118ca11/artifacts/small-model/sm223/design.md). Keep its seed, 0.68 blend, controls, coverage, grade limits and 570 GPU minute cap unchanged. The two checks use saved predictions and require no training. Keep confirmation users out of fitting and selection and the final test sealed.
- **Checks** — For Surprising lapses (ACC-REVISION), verify chronological user, card and review alignment. Test whether the pre-answer Instant minus elapsed-time Curve gap interacts with the rating to predict next-visit error beyond both recalibration and prior recall plus rating. For Two weights for Tiny (ACC-RETRY), fit a same-day repeat after Again weight and an all-other weight on training users. Compare with one fitted weight and the frozen T24 blend on disjoint development users. Report coverage, review-weighted losses and uncertainty. Record missing evidence as inconclusive. Any necessary later scoring needs a separate eligibility and queue check.
- **Next training priority** — The [first mixed-weight screen (SM222)](https://github.com/JSchoreels/anki-rwkv/blob/2fc1aabe94ce07f9c1e8d86f8daf4327ba0b1d5f/artifacts/small-model/sm222/sm222-result.md) gained 0.0988% in pair Instant LogLoss while conditional grade loss rose 0.7747% against stock Tiny (SM204). After both assessments and the confirmation read-out, prioritize Separate recall and grade gradients (ACC-SPLIT). Test whether redistributing the binary recall gradient across the three passing logits reduces that grade cost. Keep the 20% grade weight, starting checkpoint, seed, batches, exposure, precision and extra pass matched to ordinary mixed training. Compare grade loss before and after the extra pass. No model result yet.
- **Scope and exit** — This sets priority only. Review the evidence, register a bounded comparison and verify its proofs before dispatch. Preserve the existing exploration rule (D-1207-01), quiet windows, validation and release limits. January split feasibility (SM176) remains independent preparation. Teach Curve from the next visit (ACC-NEXT) remains an idea. If blocked, record the missing evidence and reassess eligible work without changing the running experiment or Anki defaults.

### D-1213-09 - Confirm Mixed-weight Tiny on a second seed (Agent)

- **Evidence** — The [Mixed-weight Tiny result (SM222)](https://github.com/JSchoreels/anki-rwkv/blob/2fc1aabe94ce07f9c1e8d86f8daf4327ba0b1d5f/artifacts/small-model/sm222/sm222-result.md) passed every registered check. Instant LogLoss fell 0.1334% on standard REF, 0.1303% on decisive REF and 0.1352% on T24 vs next-family Tiny (SM217). The fixed 0.68 T24 pair gained 0.0988% [0.0914%, 0.1071%] with 723 matched users. All 761 decisive targets were covered. Four-grade and conditional grade loss rose 0.2789% and 0.7747% vs stock Tiny (SM204), within the original limits. The extra pass added 0.0103% recall improvement at a cost of 0.3092% conditional grade loss. Curve was outside scope. This qualifies in week 50 under the exploration rule (D-1207-01).
- **Decision** — Run the [same-screen confirmation (SM223)](https://github.com/JSchoreels/anki-rwkv/blob/cce4ea298133ce485802c0f88fa945bbb118ca11/artifacts/small-model/sm223/design.md) under automatic continuation (D-1213-01). Change the candidate cool-down seed to 2026 and hold fixed the starting master, cohorts, row order, extra pass, controls, pair weight and thresholds. The stock control retains its original seed. Require an independent pass. Budget 505 GPU minutes estimated, cap 570. No wider validation or use of the sealed cohort.
- **Priorities** — Four weeks of completed GPU time gave accuracy 72.1%, size 21.0%, speed 0.7% and delivery 6.2% against 40/30/20/10. Prioritize a reproducible gain at unchanged size. No new speed round is authorized. The six-bit Tiny state exceeded the quality cap. Next is January split feasibility (SM176) using aggregate evidence, then a size review if there is a concrete deployment question. No queued work needs cancellation. Keep the frozen-head fallback parked.
- **Exit** — Preserve the original Tiny pair and defaults. Neither a single seed nor this decision authorizes export, integration, or release. On failure retain the original result as unconfirmed and rerank. An explicit stop suspends further launches.

### D-1213-08 - Share the frontend across the interactive site (You and Agent)

- **Decision** — Jonathan requested a consistent implementation for the other factory pages, including Models. Keep the existing URLs and GitHub Pages workflow. Vite discovers every top-level HTML entry in [factory-ui](../../factory-ui/).
- **Implementation** — All eight interactive pages use the same React section navigation and error handling. The hub and Models use the same distilled Small configuration (w64). Render the speed charts locally with SVG. Keep both donation guides readable without JavaScript, the legacy redirect intact and the separately generated data-quality report under its existing publisher.
- **Checks** — Test the production pages at phone and desktop widths. Cover model sizes, read-only memory queries, published metrics, consent thresholds and projections. Existing data sources, training jobs, consent rules and model selection stay unchanged.
- **Recovery** — Revert the frontend migration as a unit to restore the prior HTML and scripts. No snapshot conversion is required.

### D-1213-07 - Test factory interactions before publishing (Agent)

- **Decision** — Run the [browser checks](../../factory-ui/tests/browser.html) on the assembled site before the Pages workflow uploads it. Use the runner's Chrome and the existing Vite server. The test page stays outside the deployment.
- **Evidence** — During the requested architecture review, selecting an empty category could show unrelated search results. A repeated plan link could leave the panel closed. A fixed plan entry without queue state could also break rendering. The tests now cover these cases and recovery after a malformed snapshot.
- **Deployment** — The [first run with browser checks](https://github.com/JSchoreels/anki-rwkv/actions/runs/49113876007) passed with a runtime deprecation warning. Update the Pages actions to use Node 24 directly. Keep the frontend build on Node 22 and preserve the deployment retry.
- **Scope** — Keep the URLs, publisher, research data and training schedule unchanged. To remove the browser check, revert its workflow step independently of the React fixes.

### D-1213-06 - Build the factory pages with React, TypeScript and Vite (You and Agent)

- **Decision** — Jonathan approved migrating the two factory pages while retaining their URLs and GitHub Pages hosting. Vite builds two HTML entry points in [factory-ui](../../factory-ui/). Each page uses a single ordered list of React components for its menu and sections.
- **Operation** — The existing Pages workflow installs locked dependencies, tests the rendered components against the current snapshot, type-checks the code and builds static files. The [local guide](../../pages/README.md#preview-locally) covers development and preview. Other pages and the Python publisher retain their existing files and roles.
- **Scope** — No new production service or polling. The 48-hour cutoff, historical exclusions and percentage-point comparisons are unchanged. The frontend and workflow can be rolled back together independently of the research data.

### D-1213-05 - Separate the research archive and add leaderboard gaps (You and Agent)

- **Decision** — Jonathan chose separate archives and a rolling 48-hour results view. Keep the overview and archive at distinct URLs with shared data, page-specific menus and redirects for old links. Keep the current publisher and add tests before Pages deployment. The browser uses completion timestamps and retains date-only records in the archive.
- **Comparison** — Jonathan requested percentage-point gaps to the category leader and Big two-head. Treat each size and metric as a category. Normalize LogLoss to 100% for Big two-head with session inputs (SM187) separately for each metric. Subtract the comparison model's normalized loss to obtain each gap. Lower is better. The figures come from the existing 716-user comparison.
- **Scope** — Presentation only. No changes to the evaluation, training, selection, promotion or Anki defaults. The [page guide](../../pages/README.md#factory-navigation-and-archive) describes the menu, cutoff, tests and calculation.

### D-1213-04 - Rank recent models below the integrated family (You and Agent)

- **Decision** — Jonathan requested a ranked list, simpler family cards, visible navigation for all sections and shorter long sections. Show five recent models by default. Allow filtering by size and switching between Instant and Curve. Keep the family comparison in scoring details and the full history accessible.
- **Evidence** — The [comparison script](../../scripts/factory_leaders.py) uses 15 selected individual models, seven with a Curve head. All share 716 users and 28,053,335 reviews at reference 8-bit precision, with show-time inputs and no blend. The [historical report](https://github.com/JSchoreels/anki-rwkv/blob/3965efb27d5af447debdbcc0074dbef0d2ae1312/artifacts/small-model/best-rescore/best-table.md) and Big Instant-Only evaluation (SM188) support the 18 matched historical entries. Four separate rows used deleted-card information unavailable at prediction time. Keep them outside model comparisons.
- **Finding** — Small Instant-Only trained on labels alone (SM205) has Instant LogLoss 0.271071 versus 0.271249 for the Small extra pass (SM197), a change of −0.0656% (95% interval −0.0846% to −0.0482%). Big with session inputs (SM187) has Curve LogLoss 0.297654 versus 0.298195 for the Small two-head extra pass (SM195), a change of −0.1816% (−0.3758% to −0.0051%). These are descriptive comparisons with the runners-up, using 2,000 paired user bootstrap draws with seed zero. Intervals do not adjust for model selection.
- **Scope** — The integrated pairs still use their own formats and blending. No training, promotion, stopping credit or default switch. Refresh the pinned shortlist when selecting a new comparable model. Remove a row by dropping its entry and rebuilding the aggregate snapshot.

### D-1213-03 - Show the current family before work and plans (You and Agent)

- **Decision** — Jonathan requested three sections, in order. Current leaders shows the integrated models and their accuracy. What's going on shows the live queue and links to results. What's the plan covers priorities, milestones and allocation. Keep past evidence accessible.
- **Evidence** — The [Anki size mapping](https://github.com/JSchoreels/anki/blob/fa5418b45d725bdbfc0cfd8b69504d62e3fd2a26/qt/aqt/rwkv_model.py) still distinguishes default and opt-in pairs. The [comparison](../../scripts/factory_leaders.py) uses 28,053,335 reviews from 716 common users of the standard 732-user pool, with both schedulers. Big uses the corrected app curve and int8 reference state, Small uses F6 and Tiny uses T24 with Instant-Only weights 0.69 by default and 0.68 for opt-in.
- **Finding** — Opt-in vs default Instant LogLoss changes are −0.785% for Big, −0.877% for Small and −0.852% for Tiny. Curve changes are −0.017%, −0.052% and −0.074%, respectively. All paired 95% intervals exclude zero except Big Curve. Among opt-in pairs Big has the lowest Curve loss. Small vs Big Instant is −0.010% (95% interval −0.038% to +0.017%). These are descriptive estimates across the stated formats.
- **Scope** — Reuse existing outputs. No training, promotion, stopping credit or default switch follows from this comparison. Refresh the snapshot and selection labels at integration. The archived tables and prior results remain available.

### D-1213-02 - English updates and rolling factory priorities (You and Agent)

- **Decision** — Jonathan requested English. Use it for direct answers, completion events, audits and scheduled updates. Keep the descriptive names and one report per new finding.
- **Planning** — The owner interpreted Jonathan’s agreement to the proposed plan as accepting flexible targets of 40% accuracy, 30% smaller models, 20% training speed and 10% confirmation and delivery. The first review found about 88% of completed GPU time spent on accuracy and evaluation since Monday morning, with no dedicated compression run. Use the existing event and hourly checks to review actual time on Mondays and set milestones at the start of each month.
- **Scope** — Count time held by completed GPU tickets, including failed attempts. Assign each experiment once by its main question. Show unknown work separately. The roadmap informs ranking only. Retain the active protocol, evidence requirements, quiet windows, exploration stop, authorization for individual training rounds and all release restrictions. No additional polling.
- **Reversal** — Adjust the guidance and roadmap together or remove the planning review. The live queue and its launcher remain independent.

### D-1213-01 - Automatic factory continuation and mixed-weight Tiny Instant-Only (SM222, You)

- **Decision** — Jonathan confirmed automatic continuation after a new ranking within the established factory scope, including the mixed-weight Tiny experiment (SM222, proposal SM221-MIX). The October 15 approval step had blocked dispatch after the recall-only Tiny run (SM221), despite the subsequent instructions to keep the backlog moving. A completed result is recorded once. An empty queue continues to trigger a dispatch check.
- **Operation** — One event watcher wakes the owning chat on ticket completion. One hourly fallback checks health, missed work and idle recovery. Audit each newly finished ticket and review only new push ranges, including statistics updates. Keep routine checks quiet. Use descriptive names followed by IDs in user-facing updates. The previous five-minute polling arrangement in D-1212-01 is historical.
- **Limits** — The designer ranks options. The owner selects eligible work, logs it and reports it. Explicit stops and quiet windows, D-1207-01, frozen budgets and quality gates still apply. New priorities, true trade-offs, R01 round authorizations, broader validation, installs, private profiles and release actions retain their approval boundaries.
- **Test** — [Mixed-weight Tiny protocol](https://github.com/JSchoreels/anki-rwkv/blob/7c8e6d86be875eed45129e77871efbaa640ed9fd/artifacts/small-model/sm222/design.md). Retain 20% of conditional grade loss during both cool-down passes, with the original recall-only extra pass and ensemble weight 0.68. The previous pure-recall recipe remains closed. One seed, about 505 GPU minutes with a 570-minute budget. No export or broad validation.
- **Reversal** — Jonathan can stop dispatch or restore per-ranking approval. An explicit stop holds until he resumes. Keep Claude paused until transfer.

### D-1212-03 - Close the recall-only Tiny cool-down (SM221, Agent)

- **Decision** — NO GO under the [registered rule](https://github.com/JSchoreels/anki-rwkv/blob/014d2727355a19ea7c69f68ac87aab9100ced08d/artifacts/small-model/sm221/design.md). Keep the Tiny pair from SM217 with Instant-Only weight 0.68 for the next family. No second seed, export, fork change or qualifying GO for D-1207-01.
- **Evidence** — The [SM221 report](https://github.com/JSchoreels/anki-rwkv/blob/9a8357abcce3fe89ecb0017e41f9dc8457fa2ea8/artifacts/small-model/sm221/sm221-result.md) covers all eligible users. Instant LogLoss vs sm217tio fell by 0.1796% on 732 REF, 0.1860% on decisive REF and 0.1762% on 732 T24. The T24 pair with sm217tth gained 0.1490% (change −0.1628% to −0.1366% at 95% confidence, 723 users). Curve was outside this Instant-Only test.
- **Reason** — On 732 REF vs sm204tio, four-grade cross-entropy rose 64.0993% (limit 0.5%) and its grade-given-recall component rose 133.5361% (limit 1%). This component was already up 135.5544% before the extra pass. The pass changed recall LogLoss by +0.0019% [−0.0031%, +0.0067%] vs the same model before the pass. It did not resolve the trade-off.
- **Scope** — Close this full recall-only recipe. Reopening requires a new approved design. Keep the original thresholds and the current Anki defaults.

### D-1212-01 - Factory supervision and audits transferred to Codex (You)

- **Decision** — Keep one active orchestrator. Claude confirmed it stopped its hourly check and SM221 completion waiter. Codex follows the same detached run, with a five-minute check for completions and an hourly service check. The queue, run budget, experiment gates and donation watcher are unchanged.
- **Coverage** — The new flow audit starts at 002592, the first SM221 ticket. Post-push review starts with the SM221 run branch. The previous flow log ends at 000419 and the previous post-push marker is dated November 8. No retrospective clearance is implied. The shared pre-push checks remain in force.
- **Publisher** — The last automatic cycle was December 7. A restart exposed a risk of pushing unrelated commits from main. The publisher now retries only its own recorded page commit and leaves divergence for review. A disposable local remote verified that staged files, local dashboard edits and unrelated commits stay untouched.
- **Hand back** — Pause Codex supervision before rearming another orchestrator. Leave detached work intact and reconcile the live queue, handoff and audit records first.

### D-1210-03 - `sm209tth` exported as the next family's Tiny two-head (Agent)

- **What:** per D-1209-03 / D-1210-01, SM209 arm X2 seed a (master sha256 `ec767ed6...2bc33`; seed a had the lower
  instant + curve sum on 732 REF: -0.1020% vs -0.0830%) replaces `sm197tth`. SM214 (106 GPU min): H1 head gate pass
  (grades bit-identical, head -19.9% vs the user median); H2 vs the `sm197tth` head -0.142% [-0.224, -0.073] (722
  users); R1 recalibration go; ensemble weight 0.66 (fit = oracle), ensemble vs `sm204tio` alone -0.0909%
  [-0.1004, -0.0813] (723 users), vs the current pair at 0.70 -0.0116% [-0.0156, -0.0078].
- **Where:** fork `sm209tth-export` aa68c49c6, fast-forwarded into fork main and next-family. New `ModelKind::Sm209Tth`,
  ensemble weight constant 0.66 for (`Sm209Tth`, `Sm204Tio`); older pairs keep 0.70 / 0.72; `sm197tth` stays bundled.
  Synthetic fixtures; package parity within 1.6e-6; `cargo test -p anki --lib rwkv::` 489 passed (both feature sets).
  rc-next-family folder updated (72 files in SHA256SUMS).
- **Pending:** the Mac runs the Python RWKV tests; the kuma3 port (one PR after the phone test) takes the new pair and
  weight 0.66.
- **Undo:** point `RWKV_NEXT_TINY_TWO_HEAD_MODEL` back to `sm197tth` (still bundled).

### D-1210-02 - Big app curve fix integrated, docs aligned, mcgrizzz credited (You)

- **Decision:** Jonathan 12-10 morning: "let's integrate it to Anki and align all documents about this issue as hugging
  face. Push on Anki main ... communicate we're proceeding with the fix and credit them." The fix is D-1209-06 (Big's
  trained ahead residual in the app, never rising after 1 day), reported by mcgrizzz in issue #5; SM213 scored it.
- **Done (fork, branch `curve-fix-align` merged into fork main):** `qt/aqt/rwkv_inference/app_curve.py` implements the
  rule in PyTorch; `RwkvInferenceProcess.predict_func` and the optional srs-benchmark bridge use it (before, they added
  the residual without the rule; neither ships in the app). New Python test on the synthetic vectors
  `big-app-curve-vectors.json.gz` (within 2.7e-6, never rising after 1 day). Docs: `RELEASE.md` Unreleased entry with
  the credit, `docs/rwkv.MD`, `RWKV_FAQ.md`, the next-family report (SM213 table), `HANDOFF-next-family.md`.
- **Done (this repository, branch `curve-fix-docs`):** credit in `release/package/big/INTEGRATION.md` and the
  small-vs-big page; `docs/SMALL_MODEL_INTEGRATION.md` and the Hugging Face staging copies
  (`artifacts/hf-family/repo-new/`: README, top-level and per-model `INTEGRATION.md`) describe the app curve (Big:
  residual + 1-day rule, with SM213's numbers; Small and Tiny: the full formula with the constant 1e-5 residual).
- **Blocked:** the Hugging Face upload. The only HF credential on the PC (`artifacts/cache/huggingface/token`, OAuth
  login of 10-11 for the dataset download) has expired, `huggingface_hub` is not installed, and no public model repo
  of the account was found; no token was created. Needs Jonathan: a write token or upload from the Mac, and the
  mirror's repo id.
- **Undo:** revert the fork merge commit and this repository's merge commit.

### D-1210-01 - SM210: the Small session-teacher recipe is a no go; Tiny's SM209 ships alone (Agent)

- **Finding (one seed; control = committed SM195 th-ctl rows `sth`, G1 near: first difference at 700 users, 1e-5):**
  instant -0.0374% [-0.0550, -0.0212] (732 REF), -0.0388% (732 F6), -0.0366% (decisive REF); curve +0.0235%
  [-0.0062, +0.0646] (732 REF), +0.0224% [-0.0099, +0.0670] (732 F6), -0.0200% [-0.0378, -0.0050] (decisive REF).
  Training 0.99-1.05x of the references; 800 GPU min. The same 4 longest decisive users are missing for both models.
- **Decision:** no go (curve over +0.02% and CI upper over +0.05% on both 732 sets). No second seed (about 12 GPU h):
  even a pass would gain about 0.04% instant, under the 0.05% stopping-rule bar.
- **Consequence:** D-1209-03's joint export becomes Tiny only: SM209 arm X2 (one seed, both passed alone) replaces
  `sm197tth`, after an answer-time head refit and a new Tiny instant ensemble weight (as D-1208-02). Small keeps `sth`.
- **Evidence:** branch sm210, RESULT.md cdc47d0c.

### D-1209-06 - PR #4 merged; Big's curve residual applied in the fork runtime (You)

- **Decision:** Jonathan 12-09 ~22:40, "yep ok to all", on the three proposals of D-1209-05.
- **PR #4:** squash-merged (98a39e97). Follow-up 7f79b0d2: `upstream.json` moves `rwkv/model/srs_model.py` and
  `srs_model_rnn.py` to the adapted list, `expertium/upstream.json` gets the new adapted hashes, and the packaged NumPy
  reference (big, w64) gets the same top-knot guard. `scripts/check.py` passes; package test vectors pass in CI.
- **Fork runtime (fork main 55b007114, branch big-app-curve):** `predict_curve` adds Big's interpolated residual and a
  rule that keeps the curve from rising after 1 day (a floor over 68 grid points: 1 day and the 67 residual knots
  above it; exact in float32, continuous at 1 day, never above the scored curve). Reference: anki-rwkv
  `release/package/big/reference/app_curve.py` (branch big-app-curve 7d8ef2f6). Rust vs Python max error 3.0e-7;
  `cargo test -p anki --lib` 1,835 passed. Small and Tiny bit-identical (test). SM211's own running-minimum still rose
  between knots on 23% of curves; the shipped rule is exactly monotone and scores the same (-0.116% vs -0.111%, 30
  users).
- **Pending:** SM213 scores the three Big curves on the 732 set and the decisive users (after SM210); then the results
  tables and the integration notes show Big's app curve next to the published one. The Mac pulls fork main and runs
  `just build`. The kuma3 port follows later with the rest.
- **Undo:** revert fork 55b007114 (the old test asserted the residual was ignored).

### D-1209-05 - Outside PR #4 (SM212) and issue #5 (SM211) tested; Big app-curve gap found (Agent, fix pending)

- **Authority:** Jonathan 12-09 evening: run experiments for the issues where useful, comment the experiment IDs, then
  results and tentative conclusions to validate later. Issue #3 needs card text (none in our data or donations): no
  experiment, no comment.
- **SM212 (PR #4, interp() upper clamp):** ported by hand; bit-identical on about 22,000 intervals per class, four
  classes, eager and TorchScript; the old code raised above the top knot (41.79 years). Longest real interval 12.5 years
  (732 set), 19.6 years (all 10,000 users): 0% effect. Merging needs `upstream.json` hash pins updated; the packaged
  NumPy reference has the same unguarded lookup. Branch sm212 b7a2d9a3. Merge: Jonathan.
- **SM211 step 1 (issue #5):** Big trains a 128-knot residual (`ahead_linear`) with a 50/50 curve loss and our scorer
  reports the residual curve (`rwkv/model/srs_model.py` curve_probs), but the fork's `predict_curve` ignores it (fork
  test `predict_curve_ignores_ahead_logits_and_is_monotonic`). App vs scored Big curve: +0.241% [+0.159, +0.350]
  (SM91s2, 732), +0.245% (SM187, 732), +0.147% / +0.151% (765 held-out). Small and Tiny have no residual (power mixture,
  dummy `ahead_linear`): no gap. Float32 kinks: 0 rises in 220,486 real curves (CPU). No-retraining fix on 30 small
  users: residual + running minimum from 1 day -0.111% [-0.211, -0.013] vs the app curve; from 1 s +0.393%.
  The fork side had measured +0.234% on 12-04 (fork HANDOFF-next-family.md open question 4); it was not in this log.
- **Proposal (needs Jonathan):** apply Big's residual in the fork runtime with a running minimum from 1 day (about 30
  lines + parity tests against the existing reference vectors); show Big's app curve next to the scored curve in
  published tables. The GPU replication of the issue's recipe (about 8 GPU h) is on hold: expected about +0.05-0.08%
  above the free fix.
- **Evidence:** branch sm211 `artifacts/diagnostics/sm211/REVIEW.md` (5b9ecbb9). Comments posted on PR #4 and issue #5.
- **Undo:** none needed (nothing changed).

### D-1209-04 - F22 becomes the default training mode (You)

- **Decision:** Jonathan, 12-09 evening: "F22 ok". `scripts/expertium_decay.py` now calls
  `torch.use_deterministic_algorithms(not case.get("nondeterministic", True))`, so training runs without PyTorch's
  deterministic mode unless the options set `"nondeterministic": false`.
- **Evidence:** SPEED0093 (D-1209 short log) and SPEED0094 (D-1209-02): bit-identical updates and weights on Big
  (400 users), Tiny (1,200) and Small (400); Tiny +10.9%, Small +9.0%, Big +6.7% reviews/s. 8k 10-epoch: Tiny 25.1 h to
  22.6 h, Small 57.4 h to 52.6 h.
- **Scope:** the cool-down / epoch trainer only. Scorers (`scripts/accuracy_eval.py`) and GPU check scripts keep
  deterministic mode. Run trees pick the change up only when they merge main between tickets; SM210 (running in
  `wt/sm179-run`) is unchanged.
- **Not covered:** one run per model on this GPU and PyTorch 2.9.1; a future G1 matched-control check that fails
  bit-for-bit should first be rerun with `"nondeterministic": false`.
- **Undo:** set the default back to `False` in that line.

### D-1209-03 - SM209: the session-teacher Tiny two-head with a curve-weighted extra pass is a go (Agent)

- **Finding (two seeds, mean; control = SM197's extra pass retrained in this run, G1 near: first difference at 600
  users, scores within 0.0003% of `sm197tth`):** arm X2 (SM207 arm T + SM197's extra pass, curve loss weight 2)
  instant -0.0897% [-0.1222, -0.0620] (732 REF, 723 users), -0.0886% (732 T24), -0.1014% [-0.1638, -0.0590]
  (decisive REF, 761 users); curve -0.0028% [-0.0221, +0.0148], -0.0030%, +0.0052% [-0.0067, +0.0192]. Each seed
  passes alone. Arm X1 (curve weight 1) also passes (instant -0.096%, decisive curve +0.0142% [+0.0020, +0.0283]).
  Arm C2 (SM183 + extra pass, curve weight 2): no go (+0.012% instant, -0.012% curve). Training 0.99-1.01x SM197's
  81,589 reviews/s; 501 GPU min. The same 4 longest decisive users do not fit in memory for any model.
- **Decision:** go (free change, 0.02% bar). X2 (pre-registered lowest instant + curve sum) replaces `sm197tth` as
  the next family's Tiny two-head candidate. Counts for the stopping rule D-1207-01 (instant >= 0.05% on 732 REF):
  week 50 has a go.
- **Next (agent's call, as D-1206-01 waited for SM205):** run the same recipe for Small (SM210: a Small two-head
  cool-down with the SM187 teacher, then the curve-weighted extra pass), then export Tiny and Small together (one
  seed each, answer-time head refit, new Tiny instant ensemble weight) so the fork changes once.
- **Evidence:** branch sm209, RESULT.md 17b91ad8, `sm209-result.json`.
- **Undo:** keep `sm197tth` (nothing exported yet).

### D-1209-02 - Speed checks 0094: F22 is exact on the cool-down path (Agent, default pending)

- **Finding:** training with `"nondeterministic": true` (`torch.use_deterministic_algorithms(False)`, F22) on run tree
  speed-run cd220759 matched the exact path in every update (loss, gradient norm, labels, learning rate, user, offset,
  seed) and in every weight and optimizer tensor at the end:
  - Big two-head with session inputs (SM187 recipe): 400 users, 1,958 updates, identical to both the SM187 run and its
    SM208 reproduction; 16,263 vs 15,237 reviews/s (+6.73%, reference from 12-08, indicative only).
  - six-layer Tiny with session inputs (SM183 recipe): 1,200 users, 3,199 updates, identical to the recorded run and to
    an exact arm of the same session; 71,393 vs 64,362 reviews/s (+10.92%).
  - Small with session inputs (SM185 recipe): 400 users, 954 updates, identical to the recorded run and to an exact
    arm of the same session; 30,718 vs 28,175 reviews/s (+9.03%).
  - 8k 10-epoch time: Tiny 25.1 h to 22.6 h, Small 57.4 h to 52.6 h; Big 10 epochs 67.5 h to 63.2 h. 101 GPU minutes.
- **Decision:** none taken. F22 is ready to be proposed as the default training mode; the change waits for Jonathan's OK.
- **Limits:** one run per model; a pass covers these stretches, not every user (longest users, other recipes).
- **Evidence:** branch speed-0094 (RESULT.md db07a71c), `speed0094-result.json`; SPEED0093 on branch speed-0093 (8507ead0).
- **Undo:** none needed (nothing changed).

### D-1209-01 - SM208: Big keeps reading the review type (Agent)

- **Finding (one seed; G1 reproduced SM187 bit for bit on its first 400 users, so the committed SM187 is the control):**
  instant +0.054% [+0.043, +0.066] (732 REF, 715 users), +0.057% (T24), +0.056% (F6), +0.045% [+0.035, +0.055]
  (decisive, 765 users); curve +0.072% [-0.072, +0.284] (732 REF), +0.027% [-0.036, +0.100] (decisive). RESULT.md b87945e8. About two
  thirds of users worse on instant. 571 GPU min; training 1.02x SM187's reviews/s.
- **Decision:** no go under the pre-registered rule (every cell, both heads, <= +0.02% and CI upper <= +0.05%). The
  launcher stopped on a pending check (T24 and F6 one user short of the 715 minimum: Big's longest users never fit at
  the 0.8 cap); not rerun, because the decided cells (732 REF, decisive REF) already fail and the pending ones point the
  same way.
- **Reading:** the evaluation-only check (SM206, +3.0% instant) overstated the cost about 60-fold; most of the
  information is recoverable from intervals and grades. The remaining trade-off (Big ignoring the review type for the
  same behaviour as Small and Tiny in every app, at +0.05% instant) is the user's to make.
- **Evidence:** branch sm208 (3c427bc5 design, RESULT.md pending), `sm208-result.json`.
- **Undo:** none needed (nothing shipped).

### D-1208-02 - New Instant-Only models exported to fork main (Agent)

- **What:** per D-1206-01/02, `sm204tio` and `sm205sio` replace `sm189tio` / `sm197sio` as the next family's Tiny and
  Small Instant-Only models (the old keys stay in the fork). Answer-time heads refit (SM200LO, 198 GPU min): grades
  unchanged bit for bit; answer-time LogLoss -0.09% (Tiny) / -0.17% (Small) vs the heads they replace; recalibration go
  for both. Tiny instant ensemble (sm197tth + sm204tio): weight 0.70 (fit = oracle), -0.079% [-0.089, -0.069] vs the
  Instant-Only alone on 723 users; the old pair keeps 0.72.
- **Where:** fork `instant-labels-only` 17d26594f, merged with fork main eeb33543b as 4a7997c87, pushed to main and
  next-family (fast-forward). Fork main's new wheel rule ships `aqt/rwkv_inference/` directly, so the per-model copy
  list edit was dropped in the merge. Rust tests 481 passed in both feature sets after the merge. rc-next-family
  updated locally (packages, fixtures, SHA256SUMS, notes). anki-rwkv branch export-instant-lo ab42c6fc, 26f9ab7c.
- **Still open:** the Mac Python suites; the kuma3 port (one PR after the phone test and the user's OK); no release.
- **Undo:** point the next-family mappings back to `sm189tio` / `sm197sio` in the fork.

### D-1208-01 - SM207: a session-aware teacher is a no go on both arms (Agent)

- **Finding (two seeds pooled, paired user bootstrap 95%):**
  - Arm T, six-layer Tiny two-head with session inputs distilled from Big with session inputs (SM187), vs SM183
    (teacher SM91s2 without session inputs): instant -0.217% [-0.278, -0.164] (732 REF), -0.218% (T24), -0.216%
    [-0.313, -0.148] (decisive); curve +0.012% [-0.007, +0.034] (732 REF), +0.013% (T24), +0.021% [+0.009, +0.035]
    (decisive). The decisive curve point is over the +0.02% limit, so the arm fails. Instant agrees across seeds
    (-0.220% / -0.215%); the curve does not (seed 2025 alone passed, hence the interim "GO" at 12-07 21:30).
  - Arm I2, Tiny Instant-Only with session inputs distilled from Big Instant-Only with session inputs (SM188), vs the
    no-teacher Tiny Instant-Only (SM204 arm I): -0.011% [-0.019, -0.002] (732 REF), -0.016% [-0.025, -0.007] (T24),
    -0.018% [-0.025, -0.011] (decisive). Real but under the 0.02% bar for free changes.
- **Decision:** no go on both (the launcher's own rule). The next family keeps the no-teacher Instant-Only models
  (SM204 arm I `sm204tio`, SM205 `sm205sio`) and its current two-heads. A session-aware teacher removes most of the
  curve cost of dropping the teacher (SM203: +0.06%) but not all; for instant, no teacher is as good and needs no
  target export (about 222 GPU min per teacher).
- **Cost:** 1,714 GPU min; training 0.993-0.999x SM183's reviews/s. An unclean PC reboot (12-07 14:22) cost 7 hours;
  the run resumed from snapshots.
- **Follow-up:** the results go to issue #2 (7huig) as the one authorized comment.
- **Evidence:** branch sm207, RESULT.md 8e8872f4; `artifacts/small-model/sm207/sm207-result.json`.
- **Undo:** none needed (nothing shipped).

### D-1207-01 - Stopping rule for exploration screens; January: first fully MIT models on donated data (You)

- **Decision:** user 12-07 agreed: if two weeks in a row produce no go worth at least 0.05% LogLoss (either head, on
  the standard pool, against the current best of that size), no new exploration screens are opened. The GPU then goes
  to finishing exports and the release, and to training on donated data.
- **Context:** throughput 20-44 results a week, GPU 95-150 h a week; the no-go share rose from about 1 in 10 (weeks
  45-47) to about half (weeks 48-49), and recent gos are small (SM204 -0.05%, SM205 -0.07% vs the next family).
- **January:** the user expects enough donated data in January to train the first fully MIT-licensed models (trained
  only on donations, no research-terms dataset rows). That retrain is the next generation's main lever.
- **How it is applied:** the hourly check counts, per ISO week, gos of at least 0.05%; running screens (SM207, a
  confirmed SM208) finish normally. The rule week starts Mon 12-07.
- **Undo:** the user can reopen exploration at any time.

### D-1206-02 - SM205: Small Instant-Only without the teacher is a go; Instant-Only export starts (Agent)

- **Finding:** SM185's two-pass cool-down of the Small Instant-Only with session inputs, rerun without the SM99
  teacher (G1 bit-identical to SM185 on its first 400 users): instant -0.253% [-0.304, -0.208] (732 REF), -0.253%
  (F6), -0.236% (decisive) vs SM185; report only vs the next-family Small Instant-Only (SM197 `sm197sio`): -0.067%
  [-0.086, -0.049] (732 REF), -0.068% (F6, decisive). Training speed 1.003-1.006x; 740 GPU min.
- **Decision:** go (free change, 0.02% bar, all three sets). It replaces `sm197sio` as the next family's Small
  Instant-Only, as SM204 arm I replaces `sm189tio` for Tiny (D-1206-01).
- **Export:** both Instant-Only models go to fork main together (models, answer-time heads, fixtures), then
  rc-next-family and the kuma3 port; the answer-time heads must be re-fitted on the new checkpoints first.
- **Undo:** keep `sm197sio` / `sm189tio`. Branch sm205.

### D-1206-01 - SM204: Instant-Only Tiny without the teacher is a go; teacher on the curve only is a no go; SM205 next (Agent)

- **Finding:** arm I (SM183's cool-down of the six-layer Tiny Instant-Only with session inputs, rerun without the
  SM99 teacher; G1 bit-identical to SM183 on its first 400 users): instant -0.199% [-0.254, -0.148] (732 REF),
  -0.197% (T24), -0.192% (decisive) vs SM183; report only vs the next-family Tiny Instant-Only (SM189 `sm189tio`):
  -0.048% [-0.071, -0.026] (732 REF), -0.046% (T24), -0.051% (decisive). Arm C (teacher on the curve head only, two
  seeds): instant -0.28%, curve +0.052% [+0.027, +0.082] / +0.055% / +0.057%; vs SM203 (no teacher) curve -0.007%
  [-0.030, +0.016]. Training speed 0.99-1.005x SM183; 1,036 GPU min.
- **Decision:** arm I go (free change, 0.02% bar, all three sets); arm C no go (curve limit). Arm I becomes the Tiny
  Instant-Only candidate of the next family, replacing `sm189tio` (it also beats it, with one pass fewer).
- **Export timing:** wait for SM205 (the same labels-only cool-down for the Small Instant-Only, SM185) and export the
  Instant-Only changes to fork main together, so the fork, rc-next-family and the kuma3 port change once.
- **Next (taken alone, per the 11-27 exploration mandate):** SM205. Credit: issue #2 (7huig).
- **Undo:** keep `sm189tio` in the next family. Branch sm204.

### D-1205-04 - Labels-only cool-down (SM203): no go for two-head (curve), large instant gain; SM204 next (Agent)

- **Finding:** SM183's two-pass cool-down of the Tiny two-head with session inputs rerun with the distillation block
  removed (retrain proven bit-identical to SM183 on its first 400 users). Arm A vs SM183: instant -0.250%
  [-0.323, -0.186] (732 REF), -0.255% (T24), -0.247% (decisive); curve +0.059% [+0.033, +0.088], +0.059%, +0.096%.
  Arm D (+ SM197's extra pass) vs SM197 tth: instant -0.111% / -0.116% / -0.119%, curve +0.065% / +0.062% / +0.096%.
  The extra pass adds nothing after a labels-only cool-down (instant +0.004%). Training speed unchanged. 429 GPU min.
- **Decision:** no go for both arms (pre-registered curve limit +0.02%, CI upper bound +0.05%). The teacher helps the
  curve head and holds the instant head back.
- **Next (taken alone, per the 11-27 exploration mandate):** SM204: (1) the Tiny Instant-Only with session inputs
  cooled down without the teacher (no curve head to lose); (2) the Tiny two-head with the teacher kept only on the
  curve head's loss. Credit: issue #2 (7huig).
- **Undo:** none (a screen). Branch sm203 (a89471f7).

### D-1205-03 - Wider card and note adapters (SM202): no go; next screen labels-only extra pass (SM203) (Agent)

- **Finding:** rank 16 instead of 4 for the card:0 / note:0 a/d/g adapters, SM189's extra pass from the SM183
  Instant-Only base vs a matched retrained control: -0.0030% [-0.0048, -0.0015] (732 REF, 723 users), -0.0035% (T24),
  -0.0028% (decisive, 761); costed bar 0.05%. +9,216 parameters, 0 B per card, training 0.96x. Matches Logic's
  warm-start EXP-018 (-0.0017%). Same-seed control retrain differs from SM189 by +0.003% (GPU training not
  bit-reproducible): screens retrain their control in the same run.
- **Next:** SM203 tests the extra pass with the teacher term off (idea from issue #2: a labels-only cool-down gave a
  larger session-input gain than our teacher-on recipe). Free change, 0.02% bar.
- **Undo:** none (a screen). Branch sm202 (4984b335).

### D-1205-02 - Grade order in training (SM201): no go on cost; the app's pooling stays the guarantee (Agent)

- **Finding:** hinge penalty on Again <= Hard <= Good <= Easy at 20 horizons, in the extra pass of the Small and Tiny
  two-head candidates. Pooling changes a button on 0.40% (Tiny, weight 0.3), 0.058% (Tiny, weight 1.0 + margin) and
  0.33% (Small, weight 0.3) of reviews vs about 18-19% for the references; but curve +0.366% / +0.607% / +0.446%
  (732 REF), instant +0.012% to +0.032%; budget curve <= +0.15% (CI upper +0.25%). Shipped formats and decisive users
  agree. Inversions remain at other grid times on about 6% of reviews. 450 GPU minutes.
- **Decision:** no go for every arm (pre-registered rule). The user's "ideally 0% broken" is met for what users see
  by the app's display-time pooling (PAVA, on by default), which keeps the shown order 0% broken.
- **Next:** next-family two-head checkpoints and their answer-time heads (SM200) stay; the kuma3 port no longer waits
  on this. Big (SM187) not run.
- **Undo:** none (a screen). Branch sm201 (8e967f93).

### D-1205-01 - Shared write-back into the deck state: no go on speed; speed budget for proposals (You)

- **Decision:** user 12-05: "such slowdown for so little accuracy is no go for me". The shared-bottleneck writer that
  writes into deck:0 (Logic's EXP-016, EXP-020; our five-layer screen SM199 and the Rust port on the fork branch
  `shared-writer`) is not adopted. Measured: replay 0.68-0.74x on 1 thread and 0.46-0.67x on 4 threads, training
  about 0.45x (71-78k -> 33-36k reviews/s), for -0.16% at T24 (six layers + writer) and -0.013% at T24 (five layers).
  The cost is the review-to-review chain the deck write creates, not the writer's arithmetic.
- **Speed budget (working rule, set by the assistant from the user's verdict, user may change it):** a proposal
  must keep full-history replay at >= 0.9x (1 and 4 threads, shipped format) and training at >= 0.8x of its matched
  control; show-time latency is reported too. Changes inside a layer (e.g. adapter rank, inputs) are judged on
  accuracy and size as before.
- **Next:** Logic's separable "r16cn" part (card:0 / note:0 adapter rank 4 -> 16, +9k parameters, 0 B per card) can
  be screened alone on the six-layer candidate (planned SM202 after SM201). A card + note writer (no deck write) is
  only screened if a CPU replay benchmark of the Rust port first shows it within the budget.
- **Undo:** the branch stays as a record; a later change of the budget needs the user.

### D-1204-03 - Answer-time heads for the next family (SM200): all six pass, export to fork main (Agent)

- **Finding:** six heads, one per frozen next-family model (SM197tth, SM189tio, SM195th, SM197sio, SM187, SM188),
  11-28 recipe. Grade predictions unchanged bitwise; answer-time LogLoss 19.8-21.9% below the user's running median
  (CI clear of zero), 0.07-0.09 nats better than the 11-28 head of each size. Recalibration go for all six. 584 GPU
  minutes. Big heads: 69 of 1,991 training users skipped (GPU memory), 710 scored users.
- **Next:** package the heads (11-28 packager) into fork main and rc-next-family (fork rule: tested work goes to
  main). If the grade-order screen (SM201) changes the Small or Tiny two-head checkpoints, their two heads are
  retrained (about 3.2 GPU h). kuma3 port continues once the heads are on fork main.
- **Undo:** the next-family switch stays opt-in (ANKI_RWKV_NEXT_FAMILY=1). Branch sm200 (a9dacf52).

### D-1204-02 - PR #1 merged; lessons: PR watch, in-repo package sources, CI, CONTRIBUTING (You)

- **Decision:** the user merged outside PR #1 (7huig, merge commit 7165b266): the packaged NumPy reference script
  read each `.npz` member once instead of on every row (4.2 times faster, outputs bit-identical, 8/8 checks PASS).
  It had waited four days without an answer. The user approved four follow-ups, done by an agent:
  1. **PR watch.** `scripts/factory_idle_check.py` (hourly cron) prints, after its unchanged BUSY / QUIET / IDLE
     line, one `ATTENTION: <PR|issue> #<n> "<title>" by <author>, <age> h old, last activity by <login> <h> h ago`
     line per open PR or issue whose last comment or review (or the opening) is not by JSchoreels. If gh fails it
     prints `ATTENTION: PR/issue check failed: <reason>`; the exit code depends only on the verdict.
  2. **In-repo package sources.** The hand-written package files were canonical only in git-ignored worktree folders
     (`wt/fork-rc-export/artifacts/models/sm130th` and siblings). They now live in `release/package/` (`common/`,
     `big/`, `w64/`, `makers/<family>-<arch>/`, `WEIGHTS-NOTICE.md`, stored byte for byte with `-text`), with
     `release/package/sources.py` (profiles `2026-11-28-big`, `2026-11-28-w64`, `next-big`, `next-w64`; `install`,
     `check`, `list`). `artifacts/small-model/sm166/build_release.py` copies only generated files from the source
     folders and the scripts from there (the PR #1 overlay line is gone; its `run_reference.py` is the canonical
     one); it gained `--record-dir` so a check build does not overwrite the release records.
     `WEIGHTS-NOTICE.next.md` and `sm166/package_files/` moved into `release/package/`.
     Check build (CPU, scratch folder) vs the 11-28 package: the only differing file is `reference/run_reference.py`
     in each of the six packages (PR #1); INTEGRATION.md, notice and every other file identical; zips differ only in
     that member. The rebuilt Tiny and Big two-head packages pass both checkers.
  3. **CI.** `.github/workflows/package-check.yml` (pull requests, pushes to main; `contents: read`; actions pinned
     by commit) downloads the six published `rwkv-family-2026-11-28` zips, checks them against
     `artifacts/small-model/sm166/SHA256SUMS`, installs the in-repo files and runs `check_testvectors.py` and
     `check_time_vectors.py` on CPU. No `.npz` is committed.
  4. **CONTRIBUTING.md** at the repo root (canonical code, bit-identity, the agent skill, PR #1 as the example); the
     skill's section 6 points to it.
- **Open:** the next-family RC packages (`rc-next-family/models/*`) still carry the old `run_reference.py`
  (`sources.py check` shows it as the only differing file); their build should run `sources.py install --profile
  next-big|next-w64`.
- **Undo:** revert the commits; the old overlay files are in git history (`artifacts/small-model/sm166/package_files/`).

### D-1204-01 - Five-layer Tiny with a shared write-back (SM199): no go at T24; six layers + shared writer is the lead (Agent)

- **Finding:** matched from-scratch screen (session-input base, 5,000 users, one pass). Five layers + shared writer
  vs the six-layer control: -0.111% / -0.165% (two seeds, 732 set REF), about -0.15% decisive, but -0.013%
  [-0.049, +0.025] at the shipped T24 format: fails the pre-registered rule. Six layers + the same shared writer
  (report only): -0.257% (732 REF), -0.286% (decisive), -0.161% at T24, +18k parameters, 0 B per card. Removing
  deck:1 with the writer in costs +0.146% (unlike Logic's runs).
- **Next:** do not run Logic's full five-layer recipe (Option A). The lead is six layers + shared writer; a
  confirmatory test on a trained base (and a K=3 vs online check, being done on CPU) would come after the answer-time
  heads (SM200) and needs to be proposed to the user (costed change: +10% Tiny parameters).
- **Undo:** none (a screen). Branch sm199.

### D-1203-05 - One extra training pass on Big (SM198): no go; next family keeps the existing Big models (Agent)

- **Decision:** Big Instant-Only with session inputs (SM188) + pass: instant -0.000% [-0.006, +0.005] (732 set),
  -0.001% (held-out users). Big two-head with session inputs (SM187) + pass: instant -0.008%, curve +0.069%
  [+0.036, +0.110]: no go for both. Big was already converged; the extra pass is a Small and Tiny recipe only (SM197).
- **Next:** the five-layer Tiny with a shared write-back screen (SM199) started 18:45 as queued.
- **Undo:** none (a screen). Branch sm198.

### D-1203-04 - Logic's five-layer Tiny with a shared write-back: matched screen first (SM199 Option B) (Agent)

- **Context:** the user shared Logic's EXP-016 diagram (Anki RWKV Discord): five layers (deck:1 removed) + one
  shared-bottleneck writer (B 24, 18k parameters) on card, deck and note states, trained from scratch 10 epochs with
  distillation from SM99: -0.215% vs the frozen release Tiny (SM130), 1.3k fewer parameters. His baseline is not a
  matched control; his own matched 5k from-scratch tests point to the architecture (-0.24%, -0.15% on two seeds).
- **Decision:** a faithful reproduction costs 69-87 GPU hours here (writers 2.4x slower, 10 epochs). Run the matched
  screen first (Option B, about 13 GPU hours): from scratch on the session-input base, 5,000 users, one pass, five
  layers + writer vs six-layer control, two seeds, six layers + writer report only; queued after SM198. Option A
  (full recipe) is proposed to the user only if B passes.
- **Undo:** none (a screen). Branch sm199; code ported by hand from Logiquo/anki-rwkv@08fc4c59, untrusted.

### D-1203-03 - One extra training pass (SM197): go for every Small and Tiny session-input candidate; Big next (SM198) (Agent)

- **Decision:** one extra continued-training pass (SM189 control recipe: 5,000 own training users, hard labels, no
  teacher, 45-65 GPU minutes) improves instant LogLoss on both held-out sets and at the shipped formats, curve not
  worse: Small Instant-Only with session inputs (SM185) -0.186% (732) / -0.168% (decisive) / -0.185% (F6); Tiny
  two-head with session inputs (SM183) -0.135% / -0.121% / -0.133% (T24); Small two-head -0.167% / -0.155% / -0.165%
  and Tiny Instant-Only -0.151% / -0.141% / -0.151% (post hoc). The release Tiny without session inputs (SM130) does
  not move (-0.001%): the session-input models were under-trained (session weights started at zero).
- **Consequence:** the next-family Small and Tiny candidates are the extra-pass checkpoints (branch sm197 lists them).
  Shipping still needs the fork to pass the show time (bridge passes show_millis None today) and the user's OK.
- **Next:** the same pass on Big with session inputs (SM198: SM188 first, SM187 if time allows).
- **Undo:** keep the pre-pass checkpoints (unchanged on their branches).

### D-1203-02 - Donated reviews train as well as the 10k dataset (SM196); campaign timezone gap; extra-pass check (SM197) next (Agent)

- **Finding:** the six-layer Tiny Instant-Only with session inputs (SM183) continued on 2,500 size-matched donors vs
  2,500 10k users (same recipe, steps and review count): +0.028% [+0.018, +0.039] on the 732 set, +0.026% decisive,
  +0.030% at T24: "donations train as well" (report-only bound +0.05%). The small penalty is on deleted cards
  (+0.063%): donors have 1.2% deleted-card reviews vs 26.8%. The bias favours donations (10k users already seen).
- **Side finding:** campaign uploads lack localOffset and rollover (the fork exporter copies only crt and
  creationOffset), so about 2.5% of a donor's reviews fall on the wrong day; documented in docs/DONATIONS_DATASET.md;
  the fix belongs in the fork exporter (Mac side). Existing uploads stay as they are (no reliable reconstruction).
- **Next:** SM195's control showed one extra continued-training pass at -0.167% instant on Small two-head; SM197
  checks this from committed rows, and runs the pass on the other candidates only if it holds.
- **Undo:** none (a screen). Branch sm196.

### D-1203-01 - Write-back on Small (SM195): no go; donor-data screen (SM196) next (Agent)

- **Decision:** the top-down write-back on Small two-head with session inputs (SM185) gives -0.019% instant on the
  732 set, -0.013% decisive, -0.012% at F6 (costed bar 0.05%); the curve does not move ("not worse"). On Tiny it gave
  -0.090% (SM189): the gain shrinks with model size and does not close the small models' curve gap. Write-back stays a
  Tiny-only candidate; the Small Instant-Only arm is not run.
- **Next:** donated reviews vs the 10k dataset (SM196): same recipe and review count, donors overlapping evaluation
  users excluded; report only, weights never published.
- **Undo:** none (a screen). Branch sm195.

### D-1202-12 - obezag's creation-time inputs (SM194): no go; DQ07 needs no fix; write-back on Small (SM195) next (Agent)

- **Decision:** creation delay + batch flag (obezag's v2-xab, v2-xabdf batch part) -0.0075% on the 732 set,
  -0.0068% decisive, -0.0076% at T24, -0.0055% on existing cards; siblings (v2-xabd) about -0.005%. CIs below 0 but
  about a third of the 0.02% free bar: no go. The premade-deck part is not testable leak-free on this dataset.
  Together with SM193, obezag's input ideas each give at most about 0.01% on our base (which already has show-time
  intervals and session inputs); the remaining items of his list are not worth GPU time now.
- **DQ07:** separate ID codes at scoring change nothing (-0.0015%); the scorer matches training; no fix.
- **Next:** top-down write-back on Small (SM195), two-head (curve and instant) and, if it fits, Instant-Only, at the
  0.05% costed bar, overnight.
- **Undo:** none (screens). Branch sm194.

### D-1202-11 - Donation folders hold the revlog-only copies; originals move to a Collection Archive (You)

- **Decision:** user 12-02: "maybe we can keep in the main folder incoming only the revlogs and move the colpkg in
  another folder 'collection archive'". Choices: the main folders hold the revlog-only copies under the original
  names (the add-on's .revlog uploads stay); the archive is D:/Dropbox/Collection Archive; applies to Anki Data,
  Jarrett User Collections and Expertium Survey Collections; the Fushi folder stays as it is (the sync writes there).
  New arrivals are conformed, their original moved to the archive and the copy placed under the same name.
- **Scope of the rule change:** those three folders are no longer read-only for this one purpose (move a verified
  original into the archive, place its verified copy); nothing is deleted; originals' bytes never change.
- **Opt-out and duplicates (user question):** copies keep file names and times, the random donor collection id and
  the Fushi donor id; a private manifest maps original, archive path, input and output SHA-256; review ids are
  exact answer times, so a re-sent collection matches its copy; review dedup uses review ids, card ids and times,
  all kept (dedup counts identical on copies).
- **Status:** being built (branch donations-archive), then applied with before/after hash and totals checks.
- **Undo:** move the originals back from the archive (manifest).

### D-1202-10 - obezag's free inputs (SM193): no go for both; creation-time inputs (SM194) next (Agent)

- **Decision:** the wider clock (obezag's v2-xa: time since the note's, deck's and preset's last answer) gives
  -0.0086% [-0.0114, -0.0060] on the 732 set, -0.0101% on decisive users, -0.0075% at T24: CI below 0 but at the size
  of the seed noise (0.0075%) and under the 0.02% free bar. The card history summaries (v2-xabdfhijklmn) are slightly
  worse (+0.002%). Both no go. Our base already has show-time intervals and session inputs, which obezag's v1 lacked.
- **Next:** obezag's creation-time inputs (SM194: v2-xab, v2-xabd, v2-xabdf from the -id data) and a scoring-only
  check of DQ07 (int64 IDs at scoring).
- **Undo:** none (a screen). Branch sm193.

### D-1202-09 - Revlog-only copies live: inventory, campaign page and training read only them (Agent)

- **Done (implements D-1202-05):** every received donation has a revlog-only copy in D:/anki-rwkv-revlog-only
  (3,506 files, 46.6 GB in, 17.1 GB out); 3,491 packages pass scripts/check_revlog_only.py (15 .revlog research files
  are text-free by construction); review data equal to the original in 3,505 of 3,506 files (one collection loses
  371 notes without cards, by rule); the campaign history rebuilt from originals and from copies is identical
  (242 points, 3,125 donors, 366,453,469 reviews at 12:00Z). Switch merged at 342d7ca7; the watcher conforms new
  arrivals before each refresh; content categories removed from the page. Originals untouched; nothing but the
  conformer and the Fushi sync reads them.
- **Rule choices taken by the agent (revlog-only-v1, docs/REVLOG_ONLY_EXPORT.md):** notetype, field and template names
  are renamed (Notetype <id>, Field <n>, Card <n>) because they often name the copied product; card data limited to
  10 numeric keys; a config whitelist keeps day boundaries; missing deck levels named after the smallest deck id
  below (fixes a deck-tree bug in both exporters).
- **Open for the user:** the Mac-side add-on (#665, now uploads the .revlog research dataset) and fork (blanked
  collection, keeps notetype/field/template names) diverge: one upload format or two, and whether those names may stay
  (that would be revlog-only-v2).
- **Undo:** paths back to ORIGINAL_FOLDERS in scripts/publish_donations_page.py while the originals exist.

### D-1202-08 - ID-leak audit (SM192): no memorisation of card identity; next screen obezag's free inputs (SM193) (Agent)

- **Finding:** asked by the user (fear that the model learns "this card is difficult" from card identity). The random
  card, note, deck and preset codes stayed fixed over about 27 training passes, so memorisation was possible in
  principle. Scoring the six-layer Tiny Instant-Only with session inputs (SM183, SM189 control) with its exact
  training codes vs every code redrawn: training users +0.001%, held-out users -0.001%; difference +0.002%
  [0.000, +0.004] against the pre-registered bound +0.05%, and under the seed noise (0.0075%, SM191). No memorisation;
  every published number was already on users never trained on.
- **Consequence:** no need to redraw codes every epoch (the proposed 5-GPU-hour arm is not run). Side finding DQ07
  (scorer int32 IDs collapse deleted cards' note states) stays open, to be measured.
- **Next:** obezag's free inputs (SM193): wider clock (time since the note's, deck's, preset's and user's last
  review, v2-xa) and card history summaries (v2-xabdfhijklmn), against the SM189 control, at the 0.02% free bar.
- **Undo:** none (a measurement). Branch sm192.

### D-1202-07 - Seed-noise check (SM191): the 0.02% free-change bar stands (Agent)

- **Decision:** the condition of D-1202-01 is met. The SM189 control (six-layer Tiny Instant-Only with session inputs
  (SM183), no writers) retrained with seeds 100000 and 200000 differs from the seed-2025 copy and from each other by
  at most 0.0075% instant LogLoss over 9 comparisons (732 set and decisive users at REF, 732 set at T24); largest CI
  bound 0.012%. Pre-registered rule: bar stays 0.02% if the largest difference is at most 0.010%.
- **Note:** some single-pair user-bootstrap CIs exclude 0 (e.g. +0.0056% [+0.0019, +0.0091]), so a CI below 0 alone
  does not prove an effect at the 0.005% scale; the 0.02% point-value bar covers it.
- **Applies:** from now on to free changes (0 extra bytes per card, negligible compute), e.g. obezag's flags and
  history summaries (docs/OBEZAG_V2O_TRACKING.md); costed changes keep 0.05%.
- **Undo:** none (a measurement). Branch sm191.

### D-1202-06 - FSRS Helper consent version dx-consent-v2 counts as releasable, per upload (You)

- **Decision:** asked whether uploads under the new FSRS Helper MIT License notice (PR #665, header
  `X-Campaign-Consent-Text: dx-consent-v2`, `X-Campaign-Public-Sharing: yes`) may be released, the user answered
  12-02: "I think I said OK for the new consent that is being created right now". Releasable consent versions:
  `dx-consent-v1` (fork) and `dx-consent-v2` (Helper). Consent is counted per upload, not per collection id: a file is
  releasable only if its own upload carried `yes` with a releasable version; a later `no` withdraws everything; files
  without the header are never released (D-1202-02).
- **Who implements:** the Mac session handling Helper PR #665 (donation-worker release rule, dx_export filter and
  its cross-client test); a schema or D1 migration and any deploy still need the user's explicit OK.
- **Undo:** remove dx-consent-v2 from the releasable list before any release.

### D-1202-05 - Donations kept revlog-only: conform every received collection, drop content categories (You)

- **Decision:** user 12-02, after fsrs4anki-helper issue #667 (donors do not own the copyright of most card text, e.g.
  commercial or shared decks): "top priority" to conform received collections to the add-on's revlog-only export.
  Answers the same day: "yeah we can switch folder for the new files" (inventory, campaign page and training read
  the conformed copies; new arrivals are conformed on arrival); "For the originals we'll keep them for a bit just to
  be sure we don't lose anything straight away but we'll remove them soon" (originals untouched; the user removes
  them); "we'll have to drop those too" (the content categories on the campaign page, computed from card text and
  deck names, are dropped); "The addon/fork are made from another agent on my macos" (the add-on and fork PRs are
  done on the Mac; this repo publishes the shared rule set docs/REVLOG_ONLY_EXPORT.md and a conformance checker).
- **Rule set:** revlog-only-v1: review logs, card scheduling, note/notetype ids, deck hierarchy and presets kept;
  all field text, tags, template text, CSS, deck and preset names and media removed.
- **Status:** conformer, checker and rule set being built (branch revlog-only), then the batch over all donations,
  review-equality check, and the pipeline switch.
- **Undo:** the originals stay until the user deletes them; switching back is a path change.

### D-1202-04 - Five-layer Tiny with write-back (SM190): no go; seed-noise check (SM191) next (Agent)

- **Decision:** the five-layer Tiny with write-back (SM190) fails its pre-registered rule: against the six-layer control
  without writers it is +0.243% instant LogLoss [+0.215, +0.274] on the 732 set, +0.242% [+0.210, +0.276] on 757
  decisive users and +0.298% [+0.268, +0.330] at T24 (go needed a CI upper bound at most +0.05%). The five-layer model
  without writers is not enough either (+0.348%). Removing deck:1 costs about +0.35% with or without writers; the
  writers gain -0.105% on five layers, about what they gain on six (-0.090%, SM189), so they do not replace deck:1.
  Same picture on the release Tiny (SM130) base (+0.213% at REF).
- **Why:** pre-registered rule in artifacts/small-model/sm190/design.md (branch sm190). The six-layer Tiny with
  write-back (SM189) stays the write-back candidate for the next family (+46% Tiny parameters, 0 B per card).
- **Next:** the seed-noise check (SM191) that D-1202-01 requires before the 0.02% free-change bar applies: the SM189
  control retrained with two new seeds (about 3.5 GPU hours); then obezag's screens (docs/OBEZAG_V2O_TRACKING.md).
- **Undo:** none (a measurement).

### D-1202-03 - Incremental campaign refresh, history by upload time, 5-donor points (Agent)

- **Decision (approved by the user 12-02):** the donations watcher no longer reruns the full inventory. Each
  donation file is read once into a per-file cache outside the repo (`%LOCALAPPDATA%/anki-rwkv-donations/
  inventory-cache`, keyed by folder + name + size + mtime + version); a refresh reads only new or changed files that
  have not changed for 2 minutes, and the cross-file steps (donor grouping D-1129-01, shared-deck copies, review
  dedup D-1129-02) run from cached per-file and per-donor results by review-id and hash ranges
  (`scripts/donations_incremental.py`). `donor_inventory.py`'s full run uses the same code with a fresh cache.
- **History:** every file gets an arrival time (campaign: local creation time; Fushi: upload time of the feed state;
  LMSherlock and Expertium: the first day); a review counts from the earliest file holding it, a donor from its first
  file with reviews. Rebuilt from the first day once; published points then stay as they are (a late file counts in
  the next point; `--rebuild-history` recomputes all).
- **Privacy:** points only on a 15-minute UTC grid, each adding at least 5 donors (bins merged forward), never a single
  file's arrival time; donations.json shows the totals of the last point (files before it), so its commits also move
  in 5+ donor steps. `privacy_problems` / `history_problems` refuse any other history (step < 5 donors, off-grid
  time, extra fields, last point different from the totals). A withdrawn file is purged from the cache.
- **Evidence (12-02, counts only):** equality: a fresh full run (every package re-read) and the incremental cache
  (built in four steps: 1,979, +1,097, +18, +18 files) give the identical aggregate on the same 3,110 collections
  (all published fields and the review-dedup counts); the pre-change in-memory code and the new code are identical on
  the 242 partner collections and on a 1,002-collection subset. A first full run counted 3 collections as unreadable:
  a scanner briefly blocked renaming new cache files (access denied); reads now retry, and a renamed folder waits.
  Cost: the old full run took 50-75 min on 12-01 (and 9.8 GB at 1,002 collections, so about 25+ GB at 3,000); the new
  full run 21.5 min with 4 reader processes and 4.1 GB; a refresh reads one new file in 1-4 s and compares it with
  the other ~3,100 collections in about 5 s (one bulk pass of about 40 s from 3 new files up); adding a point
  (cross-donor steps from the cache) about 2-4 min, under 4.1 GB. History rebuilt from the first day: 206 points,
  each adding 5-42 donors (median 13); the old history had mostly 1-4 donor steps.
- **Undo:** revert the commit and restart the watcher (the old full run took 50-100 minutes and 46 GB on 12-02).
- **Status:** live (watcher restarted on the new code, see the commit).

### D-1202-02 - Public review-log dataset: new donors only, existing donors stay training-only (You)

- **Decision:** user 12-02: "no let's not do that 30d opt out, let's just do for new donors". Donations received under
  the current promise ("the files themselves are never shared") are never published in any form: no opt-out window and
  no request to existing donors. Only donors who upload after a publication opt-in exists, and tick it, can enter the
  public review-log dataset (Tier A of docs/DATA_EXPORT.md).
- **Why:** keeps the promise made to every current donor; the dataset grows from new uploads only.
- **Scope:** the consent ledger records an opt-in only for uploads made under the new wording; every file that arrived
  before it is training-only for good, even if the same person later opts in (only their new uploads count, unless they
  re-upload).
- **Undo:** none needed; a later change would need the user.
- **Status:** wording and per-upload consent mechanism not live yet (open: how each upload channel records the opt-in).

### D-1202-01 - Go threshold 0.02% for free changes, after a seed-noise check (You)

- **Decision:** user 12-02 "maybe we can lower to 0.02 the threshold", then "sure" to the proposal: a change that is
  free in the runtime (0 extra bytes per card, negligible compute in the Rust runtime) passes with a gain of at least
  0.02% (95% CI below 0 on the 732 set AND the decisive users, holding at the shipped T24 format); anything costing
  size, compute or per-card state keeps the 0.05% bar (min-effect rule of 11-07).
- **Why:** obezag's v2o inputs (docs/OBEZAG_V2O_TRACKING.md) are each worth 0.02% to 0.04%; Tiny CIs are about
  +-0.01% (SM189), so such effects are measurable on users; but the user bootstrap does not cover training-seed noise.
- **Condition:** a one-off seed-noise check first: SM189's Tiny control retrained with another seed and scored against
  the original; if the seed-to-seed difference is not well below 0.02%, the free-change bar is set just above it.
- **Undo:** back to 0.05% for everything.
- **Status:** seed-noise check queued after SM190 (Wed 12-02).

### D-1201-04 - Top-down write-back: go (SM189); five-layer Tiny with write-back follows (SM190) (Agent)

- **Decision:** the write-back is a go on the Tiny with session inputs (SM183) and reproduces on the release Tiny
  (SM130); the next screen tries to turn the gain into a smaller Tiny by dropping the last layer step (deck:1): the
  five-layer Tiny with write-back (SM190), pre-sketched in SM189's design.
- **Evidence:** branch sm189 (sm189-result.md): SM183 base vs matched control, instant: 732 set (720 users) -0.090%
  [-0.103, -0.080]; 757 decisive users -0.079% [-0.090, -0.069]; T24 732 set -0.058% [-0.066, -0.052]. SM130 base:
  -0.100% [-0.113, -0.087] REF, -0.067% [-0.075, -0.060] T24. T24 costs the write-back model +0.117% vs +0.086% for the
  control. 525 GPU minutes. Idea and code: Logic (Logiquo/anki-rwkv@e3ea08ff).
- **Scope:** Tiny only so far; cost +46% Tiny parameters, 0 B per card. Not in the fork.
- **Undo:** keep the six-layer Tiny without writers.
- **Status:** done 23:18 Tue 12-01. SM190 launched 23:36 (branch sm190 aa8affd3 / 9b0badcf, run tree sm190-run
  9ed021a8), smoke passed. Pre-registered rule: go if five-layer with writers vs six-layer control without writers has
  instant CI upper bound <= +0.05% on the 732 set and decisive users (REF) and the 732 set (T24). Note: with writers
  the five-layer Tiny (251k parameters) is still 35% larger than today's Tiny (186k); the five-layer model without
  writers (166k) is scored as a second model. SM189's six-layer rows are reused after an identity check.

### D-1201-03 - Data export design (DX00): premise of a publishable dataset of donations; nothing published (Agent)

- **Decision:** start a data export track (DX tasks, factory track "data export") with the premise in
  docs/DATA_EXPORT.md: review logs only (Tier A) is the first release path, in the anki-revlogs-10k layout with ids
  re-keyed per export, no absolute dates and k-anonymity suppression (factor-4 cells, k = 5 proposed); card content
  (Tier B) only later, as filtered, reduced and quantized embeddings with a separate content consent and an inversion
  test gate; media never. Only donors with an explicit publication consent in a local ledger
  (%LOCALAPPDATA%/anki-rwkv-donations/consent-ledger.json, does not exist yet) can be exported; the LMSherlock and
  Expertium shares and the 10k rows are refused whatever the ledger says; Fushi donors wait for a decision.
- **Why:** donors agreed to training only ("the files themselves are never shared"), so publication needs a new,
  separate opt-in; review logs carry the least risk and are what other scheduler researchers use. A full-size
  embedding from a public model is roughly equal to the text (inversion, retrieval), so content waits.
- **Requirements from the user (12-01):** the health filter flags first-person or named-person health framing, never
  medical study vocabulary (medical students are a large share of Anki users); the same for the explicit-content
  filter; shared medical decks fall under the copyright (shared-deck) check. Go criterion of the content filters task
  (DX03): at most 1% false positives on 500+ labelled medical study notes. Tier B exports a reduced representation
  (16-64 dimensions, int8 or lower), never the raw vector, and passes an inversion test before any publication.
- **Evidence:** branch dx. Self-tests pass (scripts/check_dx_export.py 8 tests, synthetic collections through the real
  converter; scripts/check_dx_content.py 9 tests, medical-curriculum set 0 of 50 dropped, personal health 20 of 20
  caught). Real sample build (every 12th campaign file plus Expertium and Fushi, 307 users, 33.1M reviews, peak 2.6
  GB): empty-ledger dry run exports 0 users and passes the scanner; local pretend-consent run exports 181 of 201
  campaign users (20 suppressed), passes all scanner gates, and two users load in get_rwkv_data. All outputs deleted.
- **Finding:** the converter on all four folders (2,657 collections, the campaign folder now 2,415 files) exceeded 6
  GB in the donor grouping step after reading every file (stopped at 6.1 GB, scratch deleted): a full rebuild of the
  donations dataset needs a lower-memory grouping first.
- **Scope:** new scripts dx_export.py, dx_scan.py, dx_content.py and their checks; one new converter option
  (--donor-map); no change to training data, pages or the live donations page.
- **Undo:** delete the dx scripts and docs/DATA_EXPORT.md; the converter option is inert unless given.
- **Open for you (Jonathan):** (1) consent wording on the campaign page and whether and how to ask existing donors
  (drafts in docs/DATA_EXPORT.md section 8); (2) withdrawal policy (published versions immutable, removal from the next
  version); (3) which tier first (review logs only is the proposal); (4) installs (embedding model and runtime, NER,
  inversion test tools; list in section 11); (5) where and when to publish (host, licence, minimum donor count, the
  optional relative-time column); (6) Fushi donors.
- **Status:** design done 12-01; the review-log export (DX01) skeleton works; consent and page wording (DX02),
  content embeddings (DX04) and the first publication (DX05) wait for you.

### D-1201-02 - Top-down write-back (SM189): scorer device fix and zero-gate tolerance (Agent)

- **Decision:** (1) fix the scorer hook so the writers follow the model to the GPU (they were installed before
  `model.to(device)` and are not a submodule); (2) the GPU smoke's zero-gate check on the REF format accepts one rounding
  unit of the 6-decimal LogLoss rows (1.5e-6 instead of 1e-6).
- **Evidence:** smoke 13:47: G3 failed, `RuntimeError: Expected all tensors to be on the same device` in
  work/sm189-gpu-check/g3-REF-zero.log. After the fix (sm189-run 37b5561b, CPU proofs rerun ALL OK) smoke 14:34: G1 and
  G2 pass (training fits at 81,920 reviews per user, 3,505 reviews/s on the longest gate user), T24 passes, REF
  zero-gate max difference 1.000000000001e-06 (mean -3.3e-7) on rows rounded to 6 decimals: one rounding unit, failing
  `<= 1e-6` only on float noise. Writers with real init change LogLoss by up to 0.0017, so the hook is live.
- **Scope:** SM189 only (branch sm189 edd51709, run tree 37b5561b).
- **Undo:** set the limit back in sm189_gpu_check.py; the fix has no effect without SM189_WRITERS.
- **Also:** the first training ticket then exited 127 at once: the launcher ran `env SM179_INPUTS=session -u ...`, and
  GNU env treats everything after the first assignment as the command. The `-u` options now come first (both input
  modes checked; the scoring tickets already had that order). Launcher sm189 120fcd6b.
- **Status:** smoke passed 14:38; training since 14:40 Tue 12-01 (control arm about 120,000 reviews/s).

### D-1201-01 - Big Instant-Only with session inputs: go (SM188); write-back test follows (SM189) (Agent)

- **Decision:** the session inputs are a go for the Big Instant-Only model (SM99), the last of the six released
  models; the next family's recipe uses them for every size and head. The queued top-down write-back test (SM189)
  starts right after.
- **Evidence:** branch sm188 (RESULT.md, f62a13a3): 732 set (716 users) instant -0.785% [-0.951, -0.639];
  765 held-out users the Big model never trained on instant -0.606% [-0.689, -0.525]; within-user instant AUC
  +0.33% on both sets (report only). The curve head, not trained by an Instant-Only cool-down, drifts +0.175% /
  +0.159% (report only, not part of the rule). Control = the release Big Instant-Only, its two epochs reproduced bit
  for bit (G0 PASS). Training 14,812 / 15,135 reviews/s vs 11,334 / 11,737 for the release epochs. Epoch 1 was
  interrupted twice (a CUDA crash, then the planned stop for the 11-30 reboot) and resumed from its saved offset. As for SM187, the 7 longest 732-set
  users do not fit in GPU memory with the Big model.
- **Scope:** recipe for the next family; the fork has the session inputs (5ea1e2612) but not yet the model key or the
  Python side that sends show times.
- **Undo:** keep the release Big Instant-Only (SM99).
- **Status:** done 13:43 Tue 12-01; SM189 running since 13:44 (branch sm189, run tree sm189-run 43ed0f07, done about
  01:00 Wed 12-02).

### D-1130-04 - Session inputs in the fork's Rust feature builder, merged into fork main (Agent)

- **Decision:** the six session inputs (SM179) are computed by the fork's Rust feature builder for models trained with
  them; merged into fork main (standing rule D-1124-10). A model uses them when its first layer takes 98 inputs; its
  model key must agree (`ModelKind::session_inputs`, false for every released key) or the runtime refuses it.
  `architecture.json` of a session model says `card_features` 98 and `extra_inputs` "session".
- **Evidence:** artifacts/fork/session-inputs/RESULT.md. Fork e824ebf67 + 5ea1e2612 (fast-forward of 3083f288f).
  Rust suites 1,743 passed before and 1,750 after (+7 new) on both feature sets; synthetic parity (4,620 reviews) with
  the training code: counts exact, inputs within 2.4e-7; a zero-weight session copy of the release model predicts bit
  for bit; feature builder +90 ns CPU per review with session inputs, unchanged without.
- **Open:** the Python scheduler does not send show times yet (inputs, packed formats, rsbridge; Python tests on the
  Mac); a model key and package for the first session model.
- **Undo:** revert 5ea1e2612 and e824ebf67 on fork main.

### D-1130-03 - Big with session inputs: go (SM187); Big Instant-Only follows (SM188) (Agent)

- **Decision:** the session inputs are a go for the Big two-head model (SM91s2); the Big Instant-Only model (SM99) gets
  the same treatment next (SM188).
- **Evidence:** branch sm187 (RESULT.md, 45a8528a): 732 set (716 users) instant -0.610% [-0.739, -0.496], curve
  -0.018% [-0.066, +0.029]; 765 held-out users the Big model never trained on instant -0.449% [-0.517, -0.383], curve
  -0.032% [-0.075, +0.003]; within-user instant AUC +0.29% / +0.26% (report only). Control = the release epoch,
  reproduced bit for bit (G0 PASS). The held-out set first scored 0 users (labels missing from the scorer's database);
  labels were built with the same builder, checked bit for bit, and the set rescored. The 7 longest 732-set users do not
  fit in GPU memory with the Big model.
- **Scope:** recipe for the next family; the fork needs the session inputs computed in Rust first.
- **Undo:** keep the release Big (SM91s2).
- **Status:** done; SM188 done 13:43 Tue 12-01: go (D-1201-01).

- Next screen: Big two-head cool-down with session inputs (SM187) (Agent)

- **Decision:** repeat the Big two-head model's last training step (the show-time big model (SM91s2): one labels-only
  epoch from the leak-free big model (SM72)) with the six session inputs, against the release step as control after a
  bit-for-bit recipe check, or a matched control arm in the same tree if that check fails.
- **Why:** session inputs gave -0.50% to -0.62% instant LogLoss on all four small models (SM183, SM185) and the gains
  survive the shipped formats (SM186); Small two-head with session inputs now beats Big at int8 on the instant head,
  so the next family needs Big with the same inputs. Follows the user's 11-27 request to keep exploring LogLoss features.
- **Scope:** Big two-head only; Big Instant-Only (SM99) follows if this is a go. Budget cap ~30 GPU h, else stop
  after the design and ask.
- **Undo:** touch the launcher's STOP file; nothing ships from this experiment without a release decision.
- **Held-out users:** SM185's 761 decisive users (ids 5000 and above) are all training users of the Big model, so
  scoring Big on them would measure fit on its own training data; SM187 uses 765 users the Big model never saw
  (ids below 5000, from the 2,225 pool, none in the 732 set; `users-decisive-big.json`).
- **Status:** launched 10:49; the recipe check passed (the release step reproduced bit for bit), so the show-time big
  model (SM91s2) is the control; about 14 GPU h, done about 01:00 Tue 12-01 (branch sm187, 9d5890cc).

### D-1130-01 - Small Instant-Only with session inputs: go (SM185) (Agent)

- **Decision:** the session inputs are a go for Small Instant-Only (SM113) and join the next family's recipe for all
  small models.
- **Evidence:** branch sm185 (`sm185-result.md`): 732 set (723 users) instant -0.619% [-0.743, -0.505], 761 more users
  -0.595% [-0.758, -0.476]; within-user instant AUC 0.8447 -> 0.8472 (report only). Control: a matched arm in the
  same run tree (same data order and seed, flag off), because the release pass did not reproduce bit for bit (G0
  failed); the user approved the control arm on 11-29. The curve number (+0.018%) is not used: Instant-Only models train
  the curve head with weight 0. Speed equal between arms (~28,700-28,860 reviews/s per pass); ~24 GPU h.
- **Scope:** recipe only; nothing changes in the fork until the session inputs are computed there (Rust feature
  builder with parity tests) and a family release is decided.
- **Undo:** keep the release Small Instant-Only (SM113).
- **Status:** done.

### D-1129-02 - Review-level dedup of the donations, Fushi in the converter (You)
- **Decision (user request):** `scripts/review_dedup.py` removes review-level duplicates after the donors' exact-id
  union: (a) the same answer second, rating and duration in two donors, counted once when the pair shares an
  uninterrupted block of 20+ such reviews or the same ms id, kept by the donor with most own reviews within 30 days;
  (b) same card and rating within 1 s, one row kept; (c) whole-second copies of ms reviews (same rating and
  duration, truncated id) in donors with a systematic copy (50+ matches, 10x chance). New published aggregate
  `reviews_after_review_dedup` (milestones use it when lower); `donations_to_dataset.py` applies the same rules and
  reads `D:/Dropbox/Fushi Collections` (label Fushi). The page replaces "Duplicates removed" (4 exact duplicate
  files) with duplicate reviews removed (raw minus the deduplicated total) and files merged (collections minus
  donors).
- **Evidence (359 collections, counts only):** (a) 10,260 copies, 99 donors, 31 related pairs (longest block 2,568),
  all also with the same ms id; 1,516 chance matches kept. (b) 9,385 rows, 166 donors. (c) 7,060 rows, 1 donor.
  53,421,254 union -> 53,394,549. Details: `docs/DATA_QUALITY.md` DQ06. Tests: `scripts/check_review_dedup.py`.
- **Scope:** donations only; the 10k dataset keeps its inherited reviews (DQ05 decision unchanged). **Undo:** skip
  `within_donor` / `cross_donor` in the inventory and the converter. **Status:** done.

### D-1129-01 - Donor grouping: stricter window rule, shared-deck copies counted once (Agent)
- **Decision:** `donor_inventory.group_donors` window rule (same person, disjoint review ids) now needs, besides
  50% of the smaller file's 10-minute windows, at least 30 shared windows and 1.5x the shared windows of the same
  pair with one file shifted by 1, 2 or 3 days. `reviews_unique` subtracts reviews held by two donors as the same
  row (id + rating + duration: shared decks exported with history), new aggregate field
  `reviews_copied_across_donors` (not published). Card / note ids are not used as evidence.
- **Why / evidence (11-29 audit, 359 collections, counts only):** 21 window-only pairs; 9 were false: a 124-review
  2-day file (5 windows) chained 4 heavy users with no shared ids or cards into one donor, a 160-review 5-day file
  joined an unrelated donor, and 3 pairs had a shift lift of 1.0-1.1 (a 1M-review user covers about 45% of anyone's windows). The 12
  kept pairs have lift 2.1-20.7 and 1-3 profile switches per window. Shared ids: 5,944 pairs, nearly all chance
  collisions (different rows; one client writes whole-second ids, 49% of its ids end in 000); every unmerged
  true copy is a shared-deck history (max 4.5% of the smaller file, the same 70-1,140 rows in 5-10 unrelated
  collections); no missed subset or backup (all >= 99% containments merged). 495 unrelated pairs share 50%+ card ids
  (shared decks); Fushi remaps card ids (its one real overlap was found by review ids). Totals (same folders):
  donors with reviews 289 -> 297, unique reviews 53,421,235 -> 53,410,970 (-10,284 copies, +19 chance ids now in
  separate donors). Tests: `scripts/check_donor_grouping.py` (8 synthetic cases).
- **Scope:** page stats and `donations_to_dataset.py` grouping (same function); the converter keeps a copied review
  in each user. **Undo:** `WINDOW_MIN_SHARED = 0`, `WINDOW_MIN_LIFT = 0`; drop the subtraction. **Status:** done.

### D-1127-02 - Donor reviews before 2006 dropped; SM178 keeps its 218-donor snapshot (Agent)
- **Decision:** `scripts/donations_to_dataset.py` drops answered reviews whose review id is before 2006-01-01 UTC
  (Anki did not exist yet), after the inventory count check and before the dataset-builder rules. For the scoring of
  the release models on donor data (SM178) the same rule is applied to the 11-26 snapshot itself
  (`sm178_timefix.py` -> `data/donations-20261126-timefix`), not by a fresh conversion: the donation folders grew
  to 284 collections / 227 donors since 11-26, which renumbers donors and would throw away the 106 users already scored.
- **Why:** one donor has a single review with a zeroed id (1970): a 55-year interval, past the model's interval grid
  (exp(21) s, about 42 years), so `interp` indexes off the grid and the GPU scorer hits a device-side assert
  (ticket 001790, after 106 of 218 users). Another donor has 105 reviews from a clock set to May 2000.
- **Evidence:** the snapshot rebuild without dropping equals the 11-26 build bit for bit on all 218 users (both layouts);
  with dropping, the two donors equal a fresh conversion with the fixed converter bit for bit. Rows: 106 bad
  reviews, plus 274 reviews of 74 cards whose only Learning start was in 2000 (builder rule: no Learning start =
  card dropped); 39,891,421 -> 39,891,041 reviews. Fresh conversion (`data/donations-20261127`, 284 collections,
  227 donors, 115 bad rows dropped): count check 0 mismatches.
- **Undo:** remove `MIN_REVIEW_MS` filter; point SM178 back at `data/donations-20261126`. **Status:** done.

## 2026-11-24

### D-1125-08 - Family release rwkv-family-2026-11-28 published (You)
- **Decision:** user "Yes" (publish, notice precise) and "yes perfect" on the notice wording.
- **Done:** GitHub release rwkv-family-2026-11-28 (Latest) on JSchoreels/anki-rwkv, 13:14 11-25: 6 zips + INTEGRATION.md +
  WEIGHTS-NOTICE.md + SHA256SUMS; downloaded back and all checksums OK. Fork main 6cb164606 (Tiny ensemble SM170,
  batched codec SM168, new notice; 1,607 Rust tests both suites); rc-2026-11 = 6cb164606; anki-rwkv 24978a40.
- **Still open:** Mac Python/TS tests + just check (user retests later); fork release build (needs the user); Anki
  permission for shipping weights to other users (anki.tenderapp.com, user's call); HF upload not done.

### D-1125-06 - Fork main merges and release packages rebuilt with the final notice (Agent, under D-1125-05 "You")
- **Done (fork):** `tiny-ensemble` (62f10ed42, the Tiny instant ensemble (SM170)) and `codec-batch` (39e8b308f, the
  batched low-rank codec (SM168), same bytes) merged into fork main; `WEIGHTS-NOTICE.md` replaced by the exact text of
  `artifacts/small-model/sm166/WEIGHTS-NOTICE.next.md`. Fork main = 6cb164606; `cargo test -p anki --lib` 1,607 passed
  with default features and with `--no-default-features`. `rc-2026-11` fast-forwarded to the same commit.
- **Done (packages):** `build_release.py` ships `WEIGHTS-NOTICE.next.md` verbatim (no build-time patching) and stops
  unless fork main holds the same bytes; `verify_release.py` checks every copy. The six-layer Tiny manuals (section
  A.2) and the notes describe the ensemble; the Big long-card read-out (SM165) replaces "running"; the speed section
  mentions the batched codec (SM168) as a fork speed change. All six zips pass from a clean extract; packaged weights
  and heads match fork main 6cb164606 byte for byte. The repository's own notice copies (top level and
  `artifacts/hf-family/repo-new/`) carry the same text.
- **Call taken:** the DRAFT heading and "publishing needs the user's OK" line were removed from `RELEASE_NOTES.md` so
  the file can be used as the release body as is; the status lives in `artifacts/small-model/sm166/README.md`.
- **Open for you:** confirm the notice wording; then the main session publishes.
- **Undo:** revert the fork merge commits / notice commit; rebuild with the old `run_all.sh`.

### D-1125-07 - Weekend release packages (SM166) built, not published (Agent)
- **Done:** six packages in the 13 November layout in `work/release-2026-11-28/dist` (uncommitted), built by
  `artifacts/small-model/sm166/build_release.py`. The packages are Big two-head (SM91s2), Big Instant-Only (SM99),
  Small two-head (SM118), Small Instant-Only (SM113), six-layer Tiny two-head (SM130) and six-layer Tiny Instant-Only
  (SM130). Every zip also has `WEIGHTS-NOTICE.md`, the answer-time head files of fork main eda153ddb and synthetic
  answer-time test vectors; `SHA256SUMS` covers all 8 assets.
- **Calls taken:**
  - The answer-time heads ship, since fork main uses one for every model.
  - Each `INTEGRATION.md` is a new Part A (this release: scores, F6/T24 state format, head, files, speed) plus the
    13 November manual of the same slot as Part B. This follows the 13 November precedent of a note on top of the
    sm92 manual.
  - `master.pth` is now in every package.
- **Evidence:** all weights and head files match fork main byte for byte (Big `weights.int8.bin` is not in the fork).
  The answer-time vectors equal the fork's own fixtures (largest difference 0). Every zip passes both checks from a
  clean extract (`artifacts/small-model/sm166/logs/verify-summary.json`).
- **Open for you:** publishing (tag, title, notes). The Big long-card check with 6-bit factors (SM165) is pending.
  The Tiny ensemble (SM160) is left out until you decide. The weights notice does not name `time_head.*.bin`.
- **Undo:** delete `work/release-2026-11-28`; nothing was published.

### D-1125-03 - Speed is no release blocker; codec batching after the release (Agent)
- **Result:** SM163 (anki-rwkv 97128eb8), quiet machine, median of 3 ABAB runs: full rebuild with the new default Big 14,346
  reviews/s (+38.8% vs int8 rows), Small 45,156 (-3.9%), Tiny 80,569 (-3.9%); 6-bit factors cost <= ~2% end to end.
- **Decision:** the pre-registered 15% rule triggers only on the one-thread long-history replay (Small -17.2%, Tiny -23.9%
  vs int8 rows); on the realistic rebuild the gap is 3.9%. Batching the codec across cards goes to the backlog for after
  the release instead of a late hot-path change now.
- **Undo:** start the batching now if the user wants it in the release.

### D-1125-05 - Tiny ensemble ships; everything to fork main; release approved pending notice wording (You)
- **Decisions (user ~13:00):** (1) the Tiny ensemble (SM170) goes in; (2) "push everything to main": tiny-ensemble and
  codec-batch (SM168) merge into fork main, the user retests on the Mac later and said to assume it is OK; (3) publish
  the release, provided the weights notice is precise that the weights stay under Anki's terms.
- **Notice:** the dataset LICENSE names no owner; it says the data was provided to the FSRS project for memory research
  and sends other uses to anki.tenderapp.com. New wording (artifacts/small-model/sm166/WEIGHTS-NOTICE.next.md): this
  project grants no license to the weights; they stay under the data's terms; other uses need Anki's permission via
  anki.tenderapp.com. Not worded as legal ownership by Anki because the license does not say that; user confirms.
- **Status:** fork merges + package rebuild running; gh release create after the user confirms the wording.

### D-1125-04 - Big long-card check with 6-bit factors (SM165) and release packages (SM166) started (Agent)
- **Why:** Big F6 was the only final format without a long-card read-out (warning only); packages are the next plan step
  (prepared only; publishing needs the user). The Tiny ensemble (SM160) is not in the packages until the user decides.

### D-1125-02 - Final state formats pass the release-candidate re-check (Agent, pre-registered rule)
- **Result:** SM164 (branch sm164, c30a0070): Big F6, Small F6, six-layer Tiny T24 all GO, 9 of 9 cells pass on the
  732 set and the 1,500 rule. Tightest: Small two-head curve +0.412% (ceiling +0.5%), Tiny two-head curve +0.908%
  (ceiling +1.0%), Big Instant-Only instant +0.084% (ceiling +0.15%).
- **Rule note:** on the 1,500 set Small/Tiny use upper(own int8 vs Big int8, 732) + upper(final vs own int8, 1,500),
  because ids >= 5000 are Big's training users (direct comparison there: Small two-head curve +1.6%, in-sample effect).
- **Open:** Big F6 has no long-card read-out (Big T24 passed, SM155). Next: SM163 speed, packages.

### D-1125-01 - 6-bit factors (SM162) merged into fork main (Agent, under D-1124-10 and the user's 11-24 choice)
- **Done:** fork main eda153ddb (merge of rc-int6 6bbd23b18; rc-2026-11 fast-forwarded to 6bbd23b18). Precision byte 0x26,
  default profile `compact_lowrank` (factor width per size from the card layers: Tiny int8, Big/Small int6),
  `compact_lowrank_int8`/`_int6` stay valid; cache version 16; old 0x28 states decode; downgrade rebuilds with int8.
- **Evidence:** both Rust suites 1,603 passed; 504/504 synthetic head writes bit-identical to the scorer; SM91s2 end to end
  on 2 synthetic users within 1.0e-4 per-user LogLoss (limit 3e-4); live vs rebuild identical bytes on every size.
  The one-ulp floor gate for low-rank formats was replaced by the LogLoss rule (int6 failed the floor, passes the rule).
- **Open:** Small has no end-to-end model check against the scorer (codec is bit-exact); Mac Python/TS tests + just check;
  clean speed re-measure SM163 (int6 decode 23-33% slower in a noisy sanity run).
- **Undo:** revert merge eda153ddb.

### D-1124-13 - Ensemble of the two instant predictions: go for Tiny only (Agent, pre-registered rule)
- **Result:** the deploy-time ensemble test (SM160), branch sm160 commit 3a5530cc. Logit average with a fixed weight on the
  Instant-Only model, against the Instant-Only model alone, instant head, chosen format (T24), the 732 set:
  six-layer Tiny (SM130) -0.067% [-0.072, -0.061] w 0.69 = go; Small (SM118 + SM113) -0.022% w 0.78 = no go;
  Big (SM91s2 + SM99) -0.012% w 0.80 = no go (also 5 Big users never fit in GPU memory, as in SM148).
- **Next:** a small fork change for Tiny's default two-model mode (one weight, w = 0.69); it touches the same fork files
  as the 6-bit factor work (SM162), so it waits until SM162 lands. Whether it ships in the weekend release is the user's call.
- **Undo:** nothing changed yet.

### D-1124-12 - 6-bit factor fork work (SM162) resumed (You)
- **Decision:** "yep implement it" (23:40). Agent resumes from the partial edits in wt/fork-int6 (branch rc-int6) and lands
  on fork main + rc-2026-11 when both Rust suites, the vectors and the end-to-end check pass.

### D-1124-11 - Hourly factory idle check; SM160 read-out and release-candidate re-check started (Agent, asked by You)
- **Why:** the deploy-time ensemble test (SM160) finished its GPU work at 15:26; the watcher that should have woken
  the main session died at the interrupt, so the GPU sat idle about 8 hours. User: "we should have a simple 1h/2h check".
- **Done:** `scripts/factory_idle_check.py` (78fcebe7) prints BUSY / QUIET / IDLE (exit 0 / 3 / 4) from the queue,
  nvidia-smi, live launcher/scorer processes and quiet.json. Session cron at :17 every hour runs it; IDLE means read
  out finished work and start the next backlog item. The cron is session-only: recreate it after any restart.
- **Also started (23:20):** SM160 read-out (CPU, Sonnet agent) and the release-candidate re-check of the final
  formats (SM164: Big and Small T24 + 6-bit factors, Tiny T24, 732 + 1,500 users, GPU).
- **Undo:** CronDelete the job; the script is harmless on its own.

### D-1124-10 - Fork work goes to fork main; release candidate merged into main (You)
- **Decision:** "For Anki you can just push straight to main, otherwise the other Mac won't see it". Finished,
  tested fork work is merged into fork `main` and pushed; `rc-2026-11` was only visible as a side branch.
- **Done:** fork main afa298cbe..fb9f59a18 (merge of rc-2026-11 b04e3d117 into main, which had 21 commits from the
  other machine). Only conflict: `RELEASE.md` bullet lists, resolved as the union of both sides; the older
  "Explore recall by answer time" bullet (still said estimates need the Small Curve model) dropped for the
  release-candidate version. Rust `cargo test -p anki --lib` 1,596 passed, `--no-default-features` 1,596 passed
  (run in `wt/fork-lowrank-speed` detached at fb9f59a18; the main checkout lacks the extracted `protoc`).
- **Still needs the user:** fork release build, releases, tags. Python/TS tests and `just check` on the Mac.
- **Undo:** revert merge fb9f59a18 (first parent afa298cbe).

### D-1124-09 - Old Tiny weights dropped from the weekend packages (Agent, confirmed by You)
- **Decision:** the weekend packages ship only the six-layer Tiny two-head and Instant-Only models (SM130). The
  older Tiny two-head (SM106), Tiny Instant-Only (SM101) and the Tiny Instant-Only candidate (SM115) are not packaged.
- **Why:** six-layer Tiny (SM130) replaced them in the family on 11-21; it has its own answer-time heads (SM138);
  the fork runs each size only with its own models, so nothing falls back to old weights. No real trade-off.
- **Scope:** weekend release packages and release notes ("six-layer Tiny replaces the 13 Nov Tiny"). The
  `rwkv-family-2026-11-13` release assets are not touched.
- **Undo:** add the old files back to the package list before upload.
- **Status:** decided; applies when packages are built.
- **Lesson:** this was asked as a question although it had no trade-off; obvious calls are now taken and logged.

### D-1124-08 - Per-user recalibration waits (You)
- **Decision:** rolling per-user Platt recalibration of the timed predictions ("Good or Easy answered within S s,
  reading the back included") is not in the weekend release; its fork work comes after the state-minimization work.
- **Evidence:** go for every model: rolling recalibration on the 732 set (SM125), for the Big models (SM128),
  for the six-layer Tiny (SM140, branch sm140 f7a32b48): all 21 timed cells (2 to 10 s) reliable after
  recalibration (raw 13 and 14 of 21 for the six-layer Tiny two-head and Instant-Only (SM130)); "Good or Easy
  within 4 s" ECE 0.0143 → 0.0016 and 0.0131 → 0.0022, LogLoss −1.24% and −1.09% vs raw.
- **Fork work needed later:** per-user Platt parameters, refit every 7 days on the latest 30,000 earlier reviews,
  raw model below 1,000 reviews, repair step as in SM125.
- **Status:** deferred to the next release.

### D-1124-07 - Training is done for this family (Agent)
- **Decision:** no more training for this family release. Release-candidate models: Big two-head (SM91s2),
  Big Instant-Only (SM99), Small two-head (SM118), Small Instant-Only (SM113), six-layer Tiny two-head and
  Instant-Only (SM130), with their answer-time heads.
- **Why:** all state-format work since 11-23 is post-training; the short rank-2 cool-down on Small (SM149) gave no
  useful effect, so no retrain is needed for T24 or 6-bit factors.
- **Next-family training ideas (parked):** training with a penalty on the state energy the truncation drops (the
  outside-research recipe that makes rank 2 nearly free), fixing the collapsed placeholder note ids of deleted cards
  in our pipeline (found by SM161: 485 cards on 35 notes; changes training inputs), a sharpness-aware cool-down,
  session inputs for the answer-time head.
- **Status:** in effect.

### D-1124-06 - Clean re-measure of state-building speed (Agent)
- **Decision:** run SM163 on a quiet machine (no GPU job) after SM160 ends and SM162 merges: `rc-2026-11` before
  and after, int8 / T24 / T24 + 6-bit factors per size: full first-launch rebuild of a large collection, per-review
  answer and show-time latency (Learning cards included), Deck Options replay with four threads, plus a query
  batch-size sweep (32 to 1,024).
- **Why:** every T24 speed number so far was measured with a GPU job running; since then the codec (SM156), the
  Learning fix (SM161) and 6-bit factors (SM162) changed the hot paths. Last under-load numbers (int8 / T24 before
  SM156 / T24 with SM156, reviews/s): Big ~3,960 / 3,316 / 4,219; Small ~16,900 / 11,075 / 13,804; Tiny ~32,200 /
  18,334 / 25,541.
- **Follow-up rule:** if Small or Tiny still trail int8 by more than about 15% on the clean run, batch the codec
  across several cards during the rebuild (SM156 write-up).
- **Status:** planned for the night of 11-24.

### D-1124-05 - 6-bit factors for Big and Small, Tiny stays on T24 (You)
- **Decision:** Big and Small: `w8+lr2.16.4q6x8` (T24 with int6 factors). Tiny: `w8+lr2.16.4q8x8` (T24).
- **Evidence:** smaller shift vectors and factors on T24 states (SM152, branch sm152 8f4604c7), 732 set:
  - Big two-head (SM91s2) 6-bit factors: curve / instant CI upper +0.056% / +0.076% vs own int8 (budget +0.15%);
    bytes −84.6% vs int8 (T24 −81.7%).
  - Small two-head (SM118): +0.409% / +0.238% vs Big two-head (SM91s2) at int8 (budget +0.5%); Small
    Instant-Only (SM113) +0.106%; bytes −71.4% (T24 −66.3%).
  - Six-layer Tiny two-head (SM130): +0.911% / +0.826% (budget +1.0%), Instant-Only +0.739%; bytes −69.7%
    (T24 −64.7%). Long-card warning: curve on 128+ cards +0.205% [−0.129, +1.852] vs T24 +0.002% [−0.085, +0.371].
  - Extra cost of 6-bit factors beyond T24: at most +0.023% on every model.
- **Fork work:** SM162 (fork branch `rc-int6` from rc-2026-11, worktree `wt/fork-int6`; write-up branch sm162).
  Approved to merge into `rc-2026-11` and push once every check passes (rc-2026-11 only).
- **Undo:** per-size default back to T24 int8 factors (the format keeps reading old layouts).
- **Status:** fork work running.

### D-1124-04 - Learning-time fix merged (You)
- **Problem (fork input parity, SM161, branch sm161 e8ab44d4):** the fork's history rebuild matches the training
  rows exactly (24 columns + 28 day inputs, 62,758 reviews of 8 benchmark users, max diff 8.3e-7), but the live
  path gave a Learning card shown on a later day Anki's whole-day learning interval instead of the real seconds since
  its last review. 4,258 of 51,970 show-time queries (8.2%); also the state written by the live answer.
  Cost: instant LogLoss +0.054% Small two-head (SM118), +0.059% Small Instant-Only (SM113) on 12 users.
- **Fix:** fork branch `rc-learning-elapsed` dcd0f3fcf: Learning added to the states that use the real elapsed time
  (`qt/aqt/rwkv_scheduler.py`), batch path calendar days for Learning (`rslib/src/scheduler/rwkv.rs`), stats-graph
  twin. 6 synthetic tests. Parity re-run with the fixed rules: live drift 4,258 → 0, batch 2,674 → 57 (the 57 are
  shown before the rollover, answered after).
- **Merged:** rc-2026-11 b04e3d117 (merge commit), pushed 11-24 ~13:30. Rust `cargo test -p anki --lib` 1,565
  passed, `--no-default-features` 1,565 passed.
- **Open:** fork Python/TS tests must run on the Mac (this PC's fork Python env is broken).
- **Undo:** revert merge b04e3d117's second parent.

### D-1124-03 - Faster low-rank codec merged (You)
- **Decision:** SM156 (fork 47163a997, bit-identical to the frozen reference: 9,900 layer writes + 1,332 solves)
  fast-forwarded into rc-2026-11, then the Learning fix merged on top (b04e3d117), pushed.
- **Undo:** revert 47163a997 (format unchanged).

### D-1124-02 - Not adopted: output-aware truncation, energy-triggered rank growth, 4-bit shifts (Agent)
- **Output-aware T24 on the 732 set (SM158, branch sm158 821f4845):** no go under the pre-registered rule.
  Weighted minus plain T24: Big two-head (SM91s2) instant −0.008%, Big Instant-Only (SM99) −0.012% (bar −0.05%);
  other heads −0.027% to +0.006%; half the GPU scoring speed; worse on 128+ cards on 8 of 9 heads.
- **Energy-triggered rank growth (SM159, branch sm159 2d758502):** no go; at matched bytes no better than T24,
  worse on the instant heads of Big two-head (SM91s2) +0.022%, six-layer Tiny two-head (SM130) +0.050%,
  six-layer Tiny Instant-Only (SM130) +0.043% (8 probe users). First run failed on a CRLF bug in the launcher,
  fixed in 283c5422.
- **4-bit shift vectors (SM152):** break the Small and Tiny budgets (Small two-head (SM118) curve upper +0.507%;
  Tiny +1.006% to +1.114%); per-card flags above 1% for Small Instant-Only (SM113) and both Tiny models.
- **Answer-time spread shrink (SM153):** no go (held-out −0.015% to −0.084%, every CI includes 0).

### D-1124-01 - Experiments started to avoid idle time (Agent)
- Instant-prediction ensemble (SM160, branch sm160): logit average of the two instant predictions the fork already
  computes, one weight per size fitted on 100 users outside the pools; go = CI below 0 and ≤ −0.05% vs
  Instant-Only alone. GPU, verdict ~14:00 to 15:00 11-24. If go, hold for the next release unless the fork change
  is trivial.
- Fork input parity (SM161): done, see D-1124-04.
- Bounded-memory scorer first use (SM155, branch sm155 cdb38316): Big long-card coverage 37 → 50 of 50 users;
  T24 on 128+ cards −0.016% / +0.026% (Big two-head (SM91s2)), +0.006% (Big Instant-Only (SM99)), uppers ≤ +0.11%.
  Launcher hung in its final `wait` on its own memory guard; released by hand (bug noted in its RESULT.md).
- SM152 long-card CPU part launched 06:46 once the CPU was free; done 10:18.

---

## 2026-11-23

### D-1123-04 - T24 for every size (You)
- "Yeah let's go T24": `w8+lr2.16.4q8x8` for all sizes, post-training ("do we need to retrain?" → no: QAT SM149
  did not help). Low-rank int8 states (SM148) T24 vs Big int8 (CI upper): Big two-head (SM91s2) +0.043% / +0.059%,
  Big Instant-Only (SM99) +0.065%, Small two-head (SM118) +0.405% / +0.227%, Small Instant-Only (SM113) +0.096%,
  six-layer Tiny two-head (SM130) +0.899% / +0.802%, Instant-Only +0.717%.
- "ok let's integrate in anki and push when finished": fork SM151 `rc-lowrank` merged into rc-2026-11 514f3a41d,
  pushed (rc-2026-11 only). Cache version 14 → 15 (one rebuild).

### D-1123-03 - Rank 2 acceptable; rank 1 rejected (You / evidence SM150)
- "I think we can implement Rank 2 for anki"; rank 1 (R1) and rank 1 then 2 (R12) fail every size (SM150).

### D-1123-02 - State-format budgets vs Big (You)
- Small ≤ +0.5%, Tiny ≤ +1.0% total vs the matching Big model at int8 (two-head vs Big two-head (SM91s2),
  Instant-Only vs Big Instant-Only (SM99)); Big ≤ +0.15% vs its own int8; CI upper per head. Long-card and
  per-card |dR| are warnings only. Replaces the +0.05% per-step bar for formats.

### D-1123-01 - No down time (You)
- "better explore stuff than to have to wait for me": start the next backlog item, tell the user, let them redirect.

---

## Earlier (backfilled from notes; see the factory page for evidence)

- 11-22 (You): cards with 128+ answers may lose about 0.5% (point) / 1% (CI upper) under int4/int8 tiers.
- 11-21 (You): release date 11-28 soft ("do things properly"); state format int8 card rows + compact notes for all
  sizes (robustness: no user without a valid prediction); six-layer Tiny (SM130) replaces the previous Tiny;
  simulator bias fix + full run approved.
- 11-20 (You): compact state format approved for the release candidate (superseded 11-21 by int8 card rows).
- 11-18 (You): Tiny may cost up to +1% vs Small (CI upper, both heads) to be clearly smaller.
- 11-16 (You): new models in the fork ahead of the release, with an answer-time head for every model.
- 11-13 (You): `rwkv-family-2026-11-13` published; 11-14: no new release soon.
