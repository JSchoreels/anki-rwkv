# Wider card and note adapters (SM202, Logic's r16cn): design

Written Sat 2026-12-05 about 04:30, before any GPU ticket and before any score of an arm (only the CPU proofs ran). Branch `sm202` (from `origin/main` `fc6c70fa`), worktree `C:/Users/jonat/workspace/wt/sm202`. Run tree `C:/Users/jonat/workspace/wt/sm202-run`, branch `sm202-run` = the grade-order run tree (SM201, `a5d12524`, the newest tree with session inputs; its trainer `sm189_train.py` is unchanged since SM189) + one SM202 commit (`b538cad0`). Track: small model.

**Credit.** The change was suggested by Logic (Anki RWKV Discord) as the separable part "r16cn" of his EXP-020 (`Logiquo/anki-rwkv`, branch `exp/tiny-io-writeback`, `docs/CROSS_CARD_WRITEBACK_LOG.md`, EXP-017 to EXP-020). His function-preserving warm start (`scripts/exp018_ep16_warm_lab.py`, `_load_r16cnu_function_preserving`) was read as a reference for the init; none of his scripts were run.

## The question

Does widening the low-rank adapters of the a / d / g gates ("a/d/g LoRA") of the card:0 and note:0 time mixers from rank 4 to rank 16 lower the instant LogLoss of six-layer Tiny Instant-Only with session inputs + one extra pass (SM183, SM189), the Tiny Instant-Only model of the next-family release candidate (fork key `sm189tio`), by at least the costed bar, at the reference format and at Tiny's shipped format?

The Instant-Only model is used because the two-head models may still change after the grade-order screen (SM201, read out now).

## What Logic reports, and why it is only a hint

- EXP-017 (from scratch, 2,500 users x 2 epochs, his five-layer Tiny with the shared write-back writer): r16cn -0.084% [-0.128, -0.045] vs the same model at rank 4. EXP-019: extending rank 16 to user:0 was worse.
- EXP-020 (from scratch, 8,000 users x 10 epochs): -0.054% (BF16) and -0.061% [-0.078, -0.043] (int8 weights, int8 rows) vs the matched 10-epoch model at rank 4, measured with his own whole-history evaluator at a REF-like format, on top of the shared writer (now rejected on speed, D-1205-01). No T24 number, no session inputs.
- **EXP-018 (warm start, the case closest to this test):** rank 4 -> 16 added function-preservingly to a converged model and trained 2,500 users: -0.0017% (CI about +-0.001%), about 50 times smaller than the from-scratch gain; the new ranks grew to only 3.7-7.2% of the old ranks' norm. A continued-training pass like ours is a warm start, so the most likely outcome here is an effect far below the 0.05% bar (see Risks).

## The change

The six layer steps of six-layer Tiny are card:0, deck:0, note:0, preset:0, user:0, deck:1 (width 64). In each time mixer (`expertium/model/rwkv_model.py` `RWKV7TimeMixer`):

- a (in-context learning rate): `sigmoid(B (A x) + bias)`, `LoraSimple`, A [r, 64] starts at zero in a fresh model;
- d (decay): `B tanh(A x) + bias`, `LoraMLP`;
- g (output gate): `B sigmoid(A x)`, `lora_A_g`, `lora_B_g` (no bias).

r = 4 today for all three in every layer. SM202 sets r = 16 in card:0 and note:0 only (user:0, deck and preset unchanged, as Logic's r16cn). Added per adapter: A 12 x 64 + B 64 x 12 = 1,536; x 3 adapters x 2 layers = **+9,216 parameters** (185,825 -> 195,041, +4.96%). The state per card and per note is unchanged (+0 B).

**Two layouts, one function** (`expertium/model/sm202_lora.py`):

- **merged** (what would ship, what the scorer reads): standard modules and keys at rank 16, selected by the new preset suffix `-r16cn` (`expertium/variants.py`, e.g. `w64-c1-d2p1u1-r16cn`). A stock rank-4 model refuses such a checkpoint with a shape error, never a silent rank-4 read. The fork already runs rank-16 adapters for Big (`MAX_LORA_RANK = 16`), but picks the rank per model size (`if SMALL_MODEL { 4 } else { 16 }`, `rslib/src/rwkv/engine.rs` lines 7303-7324 on `next-family`), so shipping needs the rank read from the weight shape per layer (a small fork change, not part of this test).
- **split** (training only, opt-in `sm189_train.py --lora-rank 16`): the stock rank-4 modules are kept as they are and the 12 new ranks are separate parameters under new keys (`A_x.weight`, `B_x.weight`, `weight_x`), added as a second term (`a = sigmoid(B4 A4 x + bias + Bx Ax x)`, `d = B4 tanh(A4 x) + bias + Bx tanh(Ax x)`, `g = B4 sigmoid(A4 x) + Bx sigmoid(Ax x)`). The rank-4 term runs exactly the stock calls on exactly the stock tensors (for g the stock sigmoid runs on the stock 4-wide tensor), so with Bx = 0 the extra term is an exact zero: step 0 is the base model bit for bit, gradients of every stock parameter included. The trainer saves `master.pth` in the merged layout.
- **Init of the new ranks** (Logic's): input side (Ax for a, d and g) N(0, 0.01^2) from `torch.Generator(seed + 4242)`, output side (Bx) exactly 0. The CPU random state after the model build is restored to the stock path's, so dropout masks and every later draw are the control's.

## Arms (pre-registered)

Both arms run SM189's extra-pass recipe from the same base, the recipe that made the candidate (`sm189-b-ctl`): `scripts/sm189_train.py --arm ctl`, base `sm183-io-ses-p2` (`wt/sm179-run/artifacts/small-model/sm183-io-ses-p2/expertium/E89-F65e-F77a/master.pth`, sha256 `8756f467...`), session inputs (`SM179_INPUTS=session`), the 5,000 gate training users of `tiers.json` in `random.Random(seed)` order, phase A the first 500 users with the trunk frozen (instant head lr 2.5e-4, 10% warm-up, half-cosine), phase B the 5,000 users reshuffled (trunk lr 1.4e-4 with a min(50, 8%)-step warm-up, head 0.75 x, cosine to 0), one AdamW step (0.9 / 0.99, eps 1e-8, weight decay 1e-4, clip 1.0) per 2 users, 2,750 steps, each user's first 81,920 reviews (SM189's `gpu/max-reviews`), BF16 compute copy of an FP32 master, loss = the instant head's cross-entropy on query rows. SM189's control took 44.5 GPU minutes (83,407 reviews/s, 222.5M reviews, peak 7,715 MiB).

| arm | model | difference |
|---|---|---|
| **control** `sm202-ctl` | stock rank 4 | none: the recipe of `sm189-b-ctl`, retrained (see below) |
| **rank 16** `sm202-r16` | card:0 / note:0 a/d/g rank 16 | `--lora-rank 16 --lora-lr-group new` |

- **The new ranks' learning rate.** The recipe has a group for parameters the base does not have ("new": lr 1.5e-3, trained in phase A, 0.5 x in phase B; SM189's writers). The 9,216 new parameters go there; the stock rank-4 slices keep the control's treatment (frozen in phase A, trunk lr in phase B). Reason: at the trunk's rate the new ranks would barely move from zero in 2,750 steps (EXP-018: 3.7-7.2% of the old ranks' norm even with a raised rate), so the arm could not show what the capacity is worth. This is the one difference besides the shape: the arm adds trainable parameters in phase A (where only the head trains in the control) and they enter the gradient-clip norm.
- **Control retrained, not reused.** Reusing SM189's committed rows would need SM189's GPU training to be bit-reproducible, which a GPU smoke cannot show without the full 45-minute retraining; the retraining is about as cheap, so the control is retrained with the same command (the CPU proof K1a shows the run tree's trainer gives SM189's tree's output bit for bit). Report only: the retrained control's master sha256 vs `sm189-b-ctl`'s (`e0816e5a...`), and its rows vs SM189's committed `b-ctl` rows (a free estimate of run-to-run GPU noise of this recipe).
- **Second seed.** Seed 2025 for both arms. A second seed (2026: other user order, other batch seeds) of both arms is queued automatically, only if on any of the three rule sets the first-seed effect lies within 0.03% of the bar, i.e. in [-0.08%, -0.02%] (`sm202_report.py near`). With two seeds, every user's LogLoss x reviews is averaged over the two seeds of each arm (the seed-mean model) and the same bootstrap decides.

## Evaluation

The run tree's scorer (`scripts/small_model_heldout.py`), one model per ticket, `--inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets 0,1,3,5,9,16,32,128,300,1000`, session inputs, GPU cap 0.8 then retry passes at 0.92 for memory only; the control as `expertium:w64-c1-d2p1u1`, the rank-16 arm as `expertium:w64-c1-d2p1u1-r16cn` (merged layout; the w8 weights are quantized per output row of the merged matrices, as a shipped file would be).

- **Sets.** The 732 set (`wt/sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json`, 723 users scored before) and the 765 decisive users (`users-decisive.json`, SM201's copy, sha256 `3edad607...`, 761 scored before). Checked in the CPU proofs (K6) against `artifacts/accuracy/tiers.json`: no overlap with the 5,000 gate training users, and no sealed final-test user in any list (training, evaluation or smoke).
- **Formats.** REF `w8+s8hx8` (int8 weights, int8 state rows with float16 scales, int8 shift vectors) on both sets; T24 `w8+lr2.16.4q8x8` (Tiny's shipped card / note state format: rank 2 below 16 answers, rank 4 after, int8 factors) on the 732 set.

## Rule (pre-registered; `sm202_report.py`)

Instant head. % = 100 x (sum over users of LogLoss x reviews of the rank-16 arm / the same of the control - 1), paired user bootstrap, 2,000 draws, numpy `default_rng(0)`, 95% percentile CI, on the rule users (a finite row for both arms, equal benchmark sizes). Selftest: SM189's committed rows give -0.090% [-0.103, -0.080] for its write-back arm on the 732 set at REF, as SM189 reported.

- **Passes on a set / format:** change <= **-0.05%** (the costed bar: +5% Tiny parameters) and CI upper bound < 0.
- **GO:** passes on all three: the 732 set at REF, the 732 set at T24, the decisive users at REF. **NO GO** otherwise. **PENDING** (exit 2): fewer than 720 rule users on the 732 set or 743 on the decisive users, a non-finite row, or a missing scoring.
- **Report only:** the cards with 128+ earlier answers (prior buckets), the format cost (T24 vs REF) of each arm, users better / worse, the new ranks' norms vs the old ranks', the control vs SM189's `b-ctl`, each seed alone (if two).

## Costs (always reported)

- Parameters +9,216 (+4.96%); int8 model file +9,504 B (226,959 -> 236,463 B by the scorer's `weight_bytes`: int8 codes + float32 per-row scales + float32 other tensors); **+0 B per card and per note**.
- Arithmetic per row (input encoder, six layer steps, instant head): +9,216 weight multiply-adds of 164,880 (+5.6%), plus 24 tanh and 24 sigmoid per row (12 each in card:0 and note:0); no new kernel, no new dependency between reviews. Both rows of a review (show-time query and answer update) run card:0 and note:0, so about +18,400 multiply-adds per review. If replay were bound by weight arithmetic only, that is at most about 5% slower (>= 0.94x); the matrix-vector work is a minority of the fork's per-review time (state codecs, gathers), so the replay budget (>= 0.9x, D-1205-01) should hold easily. A fork timing follows only after a GO.
- Training speed: reviews/s of the rank-16 arm vs the control (budget >= 0.8x, D-1205-01), from the two trainings' `result.json`, plus the smoke's single-user ratio.

## Proofs (CPU, `sm202_check.py cpu` -> `check-cpu-sm202.json`; all PASS before launch)

- **K0** run tree identity: the only changes vs `a5d12524` are `expertium/variants.py`, `expertium/model/sm202_lora.py`, `scripts/sm189_train.py`.
- **K1 default path bit for bit.** (a) The trainer without `--lora-rank`, SM189's tree (`37b5561b`, which trained `sm189-b-ctl`) vs `sm202-run`, 2 users x 600 reviews, both phases: every saved tensor and every logged loss equal; (b) the scorer, `sm201-run` vs `sm202-run`, stock arch, REF + T24, 2 users: rows equal (0.0); (c) the stock preset builds the same seeded tensors in both trees.
- **K2 step 0 = base, bit for bit.** The trainer's rank-16 build vs its stock build on a 1,200-review batch: FP32 logits, BF16 compute-copy logits, train-mode logits with the same seed (dropout masks), the gradients of all 162 stock parameters, and the CPU random state after the build are equal; the new output-side gradients are non-zero (the new ranks can learn). The merged layout at step 0 is within float rounding (max logit difference about 3e-6).
- **K3** rank 16 trains (2 users, both phases): finite losses, the output side of all six new adapters moved off zero, the merged checkpoint loads strictly as `-r16cn` and is refused by the stock arch.
- **K4** layouts: merged(split(m)) == m and split(merged(s)) == s bit for bit.
- **K5** scorer (CPU path): the step-0 merged checkpoint within 2e-6 of the base rows at REF and 2e-5 at T24 (one tenth of the GPU smoke tolerances; measured 0.0 and 3e-6: the T24 codec turns rounding differences into code flips), and the trained rank-16 checkpoint scores with finite rows at REF and T24.
- **K6** user lists vs `tiers.json` (above).

## GPU smoke (first ticket, `sm202_gpu_check.py` -> `gpu/check-gpu-sm202.json`)

- **S1** training memory and speed at the recipe's cap: the longest gate user (6810) at 81,920 reviews, phase A + B, cap 0.8, for the control and the rank-16 arm: exit 0, finite losses, peak <= 10,400 MiB. No fallback cap.
- **S2** the scorer reproduces SM189's committed `b-ctl` rows (branch `sm189`, `gpu/sm189-rows-732.jsonl`) from `sm189-b-ctl/master.pth` on 3 users of the 732 set (2388, 4676, 1712), both heads, within **2e-5 at REF and 2e-4 at T24**.
- **S3** the GPU scorer reads the rank-16 layout: the step-0 merged checkpoint within the same tolerances of the SM183 base's rows on the same users, and S1's rank-16 checkpoint scores with finite rows.
- **Tolerances set from the start, per state format.** GPU rounding noise from changed kernel shapes is about 5e-6 at REF and 3e-5 at T24 / F6 (SM201 design.md "Smoke tolerance amended 12-04", `gpu/s3-floor.json`): the state codecs amplify float differences of a few 1e-7 into code flips, more at the low-rank formats. The tolerances are about 4-6x that floor.

## Queue, budget, ETA

`launch-sm202-gpu.sh`, detached (WMI hidden). One queue ticket per step (owner `sm202`, cap 0.8, scorer retry passes at 0.92 for memory only). Before every ticket: the STOP file `gpu/STOP`, the quiet windows (`sm135_block.py`), and the budget (used + expected <= `BUDGET_TOTAL` = **600 GPU minutes, the hard cap**). Log lines `SM202 DONE` / `SM202 STOP`.

| step | expected (min) |
|---|---|
| GPU smoke | 15-25 |
| train control, train rank 16 (seed 2025) | 2 x 45-55 |
| score each: 732 REF + T24 (about 24), decisive REF (about 17) | 2 x 40 |
| near-bar check, read-out (CPU) | - |
| **seed 2025 total** | **about 200 (190-215)** |
| second seed, only near the bar: the same four tickets | + about 180 |

GPU free since SM201 ended at 03:40. Launch about 04:40 Sat 12-05: `SM202 DONE` about 08:00-08:30 without a second seed, about 11:30-12:00 with one.

## Risks

- **Warm start (main risk).** EXP-018 shrank the from-scratch gain about 50 times when the ranks were added to a converged model; the SM183 base is not converged in its session inputs (the extra pass gave -0.15%), but its card and note adapters had a full training. A NO GO here therefore says "not worth it as a continued pass", not "useless from scratch": the from-scratch question would need the rank in a full cool-down from the recovery epoch (SM183's route, several GPU hours), a separate design.
- **The new ranks' learning rate** is a choice (the recipe's "new" group); it could under- or over-train them. Their norms are logged and reported.
- **Seed noise.** One seed unless near the bar; the retrained control vs SM189's `b-ctl` shows how large run-to-run noise is for this recipe.
- **T24.** The wider adapters change the card and note states' dynamics, which T24 stores at rank 2 / 4; a gain at REF may shrink at T24 (as the write-back's did, SM199).
- **Logic's numbers** come from a different model (five layers, shared writer, no session inputs), a different evaluator and a from-scratch run; they are a hint only.
