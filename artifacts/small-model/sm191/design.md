# Seed-noise check for the free-change bar (SM191): design

Written Wed 2026-12-02 about 08:20, before any GPU ticket and before any score of the new models (only the CPU proofs ran first). Branch `sm191` (from `origin/sm190`, `adde9651`), worktree `C:/Users/jonat/workspace/wt/sm191`. Run tree: the top-down write-back screen's run tree (SM189) `C:/Users/jonat/workspace/wt/sm189-run` at `37b5561b`, reused unchanged (no new commit, no source edit). Track: small model, method check (no model is shipped from it).

## Question

Decision D-1202-01 (`docs/decisions/DECISIONS-full.md`, user 12-02) lowers the go bar from 0.05% to 0.02% instant LogLoss for **free** changes (0 extra bytes per card, negligible compute in the Rust runtime), on one condition: a one-off check must first show that training-seed noise is well below 0.02%. The paired user bootstrap that gives our confidence intervals (about +-0.01% on Tiny in SM189) resamples users with the models held fixed; it does not see how much a model moves when it is retrained with another seed. A free change that "wins" 0.02% could be nothing but a lucky seed. Question: **if the SM189 control is retrained with the same recipe and only another seed, how far apart are the instant LogLosses?**

## What the trainer's seed controls (recorded; CPU proofs C1-C4)

The trainer `scripts/sm189_train.py` (SM189's port of Logic's EXP-010 recipe) has a single seed argument, `--seed` (default 2025, which SM189's control used). It drives every random choice of the recipe; there is no other seed:

1. **User selection and order** (`random.Random(seed)`): the gate training pool (exactly 5,000 users) is shuffled; phase A (trunk frozen, 500 users) takes the first 500, so **another seed trains phase A on other users**; phase B is the same 5,000 users reshuffled, so **another seed gives phase B in another order**.
2. **Input randomness** (`prepare(seed = seed + user, + 10,000 in phase B)` in the loader workers, `torch.manual_seed`): the random ID encodings of card, note, deck and preset (random codes per ID) and the random day-offset baselines of the input features. Everything else in a batch (raw features, labels, review indices, gathers, time-shift and skip selects) does not depend on the seed (proof C2).
3. **Dropout** (`torch.manual_seed(seed)` in the trainer process, CPU and CUDA generators): 17 dropout modules (p 0.005 to 0.1) are active in training.
4. **No new parameters**: the control arm has no writers; the trunk and the head are loaded from the base checkpoint, so the seed does not touch any initial weight (proof C3).

Not controlled by any seed: possible GPU non-determinism (atomic adds in backward kernels). The GPU smoke (G2) trains two short users twice with seed 2025 and reports whether the result is bitwise repeatable. Since the original model is not retrained, any such non-determinism is part of the noise measured here, which is what we want (a future arm and its control are two GPU trainings too).

The new seeds are **100000 (s1)** and **200000 (s2)**: their per-user batch seeds (100,001-120,000 and 200,001-220,000) do not overlap the original's (2,026-22,025) or each other's, so no user gets the encodings another run gave to another user.

## Models

| tag | model | seed | trained | rows |
|---|---|---|---|---|
| `b-ctl` | six-layer Tiny Instant-Only with session inputs (SM183), retrained by the top-down write-back screen's recipe without writers (SM189 control) | 2025 | SM189 (12-01), reused read-only | SM189's `gpu/sm189-rows-{732,decisive}.jsonl` |
| `b-ctl-s1` | the same recipe, seed changed (SM191) | 100000 | here | `gpu/sm191-rows-{732,decisive}.jsonl` |
| `b-ctl-s2` | the same recipe, seed changed (SM191) | 200000 | here | same |

Everything but `--seed` is SM189's b-ctl command: base `sm183-io-ses-p2` (sha256 8756f467...), `SM179_INPUTS=session`, 5,000 gate users, phase A 500 users, max 81,920 reviews per user, `--workers 6 --memory-fraction 0.8 --log-every 100`, run tree `37b5561b`. The report checks each new training's `result.json` (recipe arguments, commit, clean tree, base, inputs) and that its reviews and users equal the CPU proof's prediction for its seed (C1).

## Evaluation (as SM189 scored b-ctl)

Each new model: the 732 set at REF (`w8+s8hx8`, with `--dump-scope all` dumps), the decisive users (`users-decisive.json`, SM189's copy, sha256 3edad607...) at REF (dumps), the 732 set at T24 (`w8+lr2.16.4q8x8`). Scorer flags, users, pools and memory cap are SM189's (`sm191_report.py verify` checks the launchers' strings). b-ctl is not rescored: the GPU smoke (G3) rescores it on 3 users and must reproduce SM189's rows within 1.5e-6.

## Rule (pre-registered; `sm191_report.py`)

Three pairwise comparisons: original vs s1, original vs s2, s1 vs s2. Each on three read-outs: the 732 set at REF, the decisive users at REF, the 732 set at T24. Statistic: instant LogLoss change in % = 100 x (sum of arm log-losses / sum of control log-losses - 1) over the users both models scored with finite rows and the same number of answers (SM189's statistic), with a paired user bootstrap 95% CI (2,000 draws, `numpy.random.default_rng(0)`). Minimum users as in SM189: 720 on the 732 set, 743 decisive; fewer users or non-finite rows make the read-out pending.

**Seed noise N = the largest absolute instant-LogLoss difference (point value) over the 9 comparisons.**

- **If N <= 0.010%: the 0.02% free-change bar stands.**
- **Otherwise: the free-change bar becomes the smallest multiple of 0.01% at or above 2 x N, capped at 0.05%** (so N = 0.013% gives 0.03%; N >= 0.020% gives at most 0.05%, the existing bar for costed changes).

Also reported (do not change the rule): the largest absolute CI bound over the 9 comparisons; the mean absolute difference; per-gap-bin differences and within-user AUC (REF read-outs, from the dumps); the change on answers of cards with 128+ prior answers; each model's T24-vs-REF format cost on the 732 set; training reviews/s, minutes, peak memory; GPU minutes.

Read plainly: two retrainings that differ only by chance should differ by much less than the effect we want to accept. Taking the largest of 9 differences (not the average) is deliberately strict; doubling it leaves a margin so that a free change passing the bar beats the worst seed-to-seed swing we saw by a factor of two.

## Proofs

CPU (`sm191_check.py cpu` -> `check-cpu-sm191.json`, before any GPU ticket; the launcher refuses to start unless ALL OK):

- C0: run tree at `37b5561b` without source edits; SM189's b-ctl training complete at that commit, clean, SM189's recipe with seed 2025, session base, checkpoint sha256 as recorded.
- C1: the trainer's own `main()` (loader and pool stubbed) gives the phase lists for seeds 2025 / 100000 / 200000. With 2025 the predicted reviews (sum of each user's loader rows capped at 81,920, over phase A + phase B) and users equal b-ctl's recorded 222,527,100 reviews and 5,500 users. The new seeds: other phase A users, the same phase B set in another order, per-user batch seeds as stated.
- C2: loader batches (2 users, 3,000 rows): seed 2025 twice is bitwise identical; a new seed changes only the random encoding columns of the inputs; labels, review indices, gathers, selects and every raw feature column identical.
- C3: the control arm's weights after `build` are identical under two seeds; a train-mode forward is identical for one seed and differs for another (dropout); the eval-mode forward is identical across seeds.
- C4: trainer smoke on CPU (1 user, 600 rows, both phases) with seeds 2025 and 100000: both finish, the masters differ.

GPU smoke (`sm191_gpu_check.py`, one ticket, -> `gpu/check-gpu-sm191.json`): G1 seed-100000 control training on the longest gate user (6810) at 81,920 reviews within the 0.8 memory cap; G2 seed on the GPU (seed 2025 twice, seed 100000 once, 2 short users: the new seed must change the master; same-seed repeatability is reported); G3 b-ctl rescored on 3 users of the 732 set at REF equals SM189's rows within 1.5e-6.

## Budget and ETA

SM189's b-ctl: training 44.5 GPU minutes, scoring 732 REF 10.5, decisive REF 17.5, 732 T24 12.8 minutes. Two models: about 2 x 86 = 172 minutes plus the smoke (about 10) = **about 3.0 GPU hours** (brief: about 3.5). Hard stop 5 hours (`BUDGET_TOTAL` 300: no ticket starts if the minutes used plus its expected minutes exceed it). The GPU was free at 08:11 (SM190 DONE 08:07). Launch about 08:45; **`SM191 DONE` expected about 12:00 Wed 12-02 (11:30-13:30)**.

## Doubts

- Two new seeds give three pairs, not independent: N is the largest of 9 correlated differences. It is a rough upper scale of seed noise, not a variance estimate; that is why the rule doubles it.
- The noise is measured on one model (six-layer Tiny with session inputs) and one recipe (SM189's short continued training from a trained base). A from-scratch training would likely vary more; the bar is meant for screens of this kind (continued training of a shipped base against a matched control).
- The CI of a single comparison already contains the user sampling noise; the seed noise is on top of it. A free change judged at 0.02% still needs its CI below 0 on the 732 set and the decisive users and to hold at T24 (D-1202-01).
