# The MIT RWKV-Instant models for Tiny and Small (SM248)

Written on 2026-12-28 before any training. Asked by Jonathan the same night: MIT Tiny's own RWKV-Instant model, then Small's, one
after the other; the MIT family ready in one to two weeks.

**Same recipe as today's Anki RWKV-Instant models, on donations only.** Donors, order rule, held-out groups and inputs are SM247's:
no session inputs, no teacher, no public data for training, choosing or stopping.
1. Start: the last constant epoch of the MIT two-head model of that size, with its optimizer state.
2. Four more constant epochs with RWKV-Curve's loss switched off (`curve_loss_weight` 0). Fixed number: four gained 0.07% on Small in
   SM57, and one more was worse for Tiny in SM135. Epochs swing too much to pick one, so the last is used.
3. The long cooldown (two epochs, 32,768-review stretches, Muon, rate to 0), with 20% weight on the choice between Hard, Good and Easy
   (`instant_recall_kappa` 0.2). That is where SM242 and SM243 tested it; the constant epochs keep full weight.

**Code.** Constant epochs: `wt/sm174-run` at `cea0f931`, as SM247. Cooldown: `wt/sm226-run` at `5bacb654`, the same model code plus the
grade weight; its session inputs stay off.

**GPU order.** MIT Small's constant epochs end first, nothing is interrupted. Then MIT Tiny RWKV-Instant (about 11 h), MIT Small's long
cooldown (about 15 h), MIT Small RWKV-Instant (about 23 h).
MIT Small's cooldown starts from its last epoch (D-1227-02), unless its best epoch on the stopping donors is better with the whole 95%
interval of the curve and instant mean below 0.

**Read-out,** pooled LogLoss, paired bootstrap over users, 700 test donors and 678 public users:
1. MIT RWKV-Instant alone against today's Anki one of that size (`sm243io`, `sm242io`).
2. Tiny as the app uses it: 0.74 RWKV-Instant model and 0.26 two-head model on the logit, MIT pair against Anki pair (`sm243io`, `sm130th`).
3. Against the MIT two-head model's own instant prediction, to see what the separate model brings.
4. Four-grade loss is not measured here. It must be checked before any export, as for SM243.

No pass or fail bar. Answer-time prediction, export and due-count checks follow. No release, upload or change in Anki without Jonathan.
Every epoch's model and stopping-donor loss is kept in `mit-history/20261226` with the tag `mit-<size>-io-<epoch>`.
