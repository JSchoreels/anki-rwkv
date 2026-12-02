# Top-down write-back on Small (SM195): design

Written Wed 2026-12-02 evening, before any score (only the CPU proofs and two short GPU probes of training memory and speed ran first; no model was scored). Branch `sm195` (from `origin/main`), worktree `C:/Users/jonat/workspace/wt/sm195`. Run tree: `C:/Users/jonat/workspace/wt/sm195-run`, branch `sm195-run` = `7b7a86c7`, one commit on top of SM189's run tree `37b5561b` (which is not touched): it adds `scripts/sm195_train.py` only. Track: small model.

**Credit.** The top-down write-back was suggested by Logic (Anki RWKV Discord), who also published the code; SM189 ported it into our code by hand (`expertium/model/sm189_writeback.py`, from `Logiquo/anki-rwkv@e3ea08ff`). SM195 reuses that port unchanged.

## Question

The write-back worked on Tiny: on the six-layer Tiny Instant-Only with session inputs (SM183) it gave -0.090% instant LogLoss [-0.103, -0.080] on the 732 set, -0.079% on the decisive users and -0.058% at the shipped Tiny format T24; on the release six-layer Tiny Instant-Only (SM130) -0.100% (SM189). The five-layer Tiny with write-back (SM190) was a no go. Two questions are open:

1. Does the write-back help Small, the 13-layer-step model?
2. Does it help the **curve** head of a two-head model? SM189 tested Instant-Only models only. The smaller two-head models lose on the curve head against the original big model: Small two-head with session inputs (SM185) is at +0.13% curve (and -0.76% instant), Tiny two-head with session inputs (SM183) at +0.61% curve. The writers write the upper layers' context back into the card and note states, and the curve head reads the same states, so it may gain too.

## Arms

| arm | base (start of the continued training) | its two models |
|---|---|---|
| **th (decides)** | Small two-head with session inputs (SM185), `sm185-th-ses-p2` (sha256 `9504350c...`) | `sm195-th-ctl` (recipe, no writers) vs `sm195-th-wb` (recipe + writers) |
| io (only if the budget allows) | Small Instant-Only with session inputs (SM185), `sm185-io-ses-p2` (sha256 `aa6e61ce...`) | `sm195-io-ctl` vs `sm195-io-wb` |

Both arms do not fit in one night (budget below: the two-head arm alone needs about 7.5-9 GPU hours of the 10-hour hard stop). The two-head arm goes first because it answers both open questions at once (Small, and the curve head); the Instant-Only arm repeats SM189's arm B on Small and adds less. The launcher starts the Instant-Only arm only if the GPU minutes used so far plus its estimate (420) fit in the 600-minute budget, which in practice means it is a follow-up (`ARMS=io`, HANDOFF.md).

## Recipe and control

**Why not SM185's cool-down.** SM185's two-head model came from two passes of the release cool-down (8,000 users, teacher targets of the show-time big model (SM91s2), 337 minutes per pass for one model). With writers a pass takes about 2.2 times as long (probe below), so a matched pair would need about 3 x 337 x 2 = 33 GPU hours. That does not fit a night, so SM195 uses SM189's matched continued training, which is the recipe under which the write-back went GO on Tiny.

**Recipe** (`scripts/sm195_train.py` = `scripts/sm189_train.py` with three generalisations, proof K1a): start from the SM185 checkpoint; users = the 5,000 gate training users of `tiers.json`, `random.Random(2025)` order; phase A = the first 500 users with the trunk frozen (writers lr 1.5e-3, head lr 2.5e-4, 10% warm-up, half-cosine to 50%); phase B = the 5,000 users reshuffled (trunk lr 1.4e-4 with a min(50, 8%)-step warm-up, writers 0.5 x 1.5e-3, head 0.75 x 2.5e-4, cosine to 0); one AdamW step per 2 users (2,750 steps; betas 0.9 / 0.99, eps 1e-8, weight decay 1e-4, clip 1.0); each user's first `max-reviews` reviews from a zero state as one batch, show-time `e2s-query` inputs, deleted cards "neighbour", session inputs on (`SM179_INPUTS=session`); BF16 compute copy of an FP32 master (writers FP32); Picard K = 3, unrolled gradient over passes 2-3 in phase B; seed 2025 (batch seed 2025 + user, + 10,000 in phase B).

The three generalisations:

- `--arch w64` (Small: 13 layer steps card:0, deck:0, note:0, preset:0, user:0, card:1, deck:1, preset:1, user:1, deck:2, preset:2, user:2, deck:3; width 64, 4 heads of 16, the same as Tiny's, so SM189's writers fit as they are).
- `--loss both` for the two-head arm: the stock two-head training loss `VariantSrsRWKV.get_loss` (curve + raw curve + instant + the curve head's three regularisers, curve and instant weights 1.0, hard labels, no teacher), with the Picard write-back routed through the model's `_interleaved_streams` (the same route as the scorer hook). The "head" group of phase A is then every parameter outside the streams and the input encoder (both heads). The Instant-Only arm keeps SM189's objective (`--loss instant`: the instant head's 4-class cross-entropy on query rows; the curve head is not trained, as in its cool-down with curve weight 0).
- `--source user_id:2`: the writers read `h_sup` after user:2, the layer step before the last (deck:3). This is Logic's rule ("n_steps - 2"), which on six-layer Tiny was user:0; on Small it is the top user layer. `h_card0` is the residual stream after card:0 as before.

**Writers on Small.** Small has two card layers (card:0, card:1) and one note layer (note:0). As in SM189, the card writer writes into the card:0 WKV state and the note writer into the note:0 state, once per answer (update) row, after the whole stack; card:1 reads card:0's output and is not written. The stored size per card and note is unchanged (+0 B). +85,136 parameters (Small with session inputs has 332,279: +25.6%, about +85 KB at int8), +83,968 multiply-adds per update row.

**Control.** `sm195-th-ctl` runs the same script with the same base, users, order, seeds, phases, learning rates and review cap, without writers; the only difference between the two models is the writers. The control path is the stock model and loss bit for bit (K1b), and the run tree's scorer reproduces SM185's committed rows of the base model (G4).

**Review cap (memory).** Design probe on the GPU (queue tickets 002054 and 002055, 2026-12-02 20:3x, the longest gate user 6810, two-head loss): the write-back model at 81,920 reviews ran out of memory at the 0.8 cap (12.72 GiB allowed), and even the control at 81,920 peaked at 12,232 MiB; at 40,960 the write-back model peaked at 6,813 MiB (control 5,894). Over 20 + 20 gate users at 40,960: control 36,300 reviews/s, write-back 16,379 reviews/s (2.2 times slower), peaks 6,713 / 7,626 MiB. So every SM195 model trains on at most **40,960 reviews per user** (150.5 M reviews over the 5,500 user passes, against 222.5 M at SM189's 81,920; 2,110 of the 5,000 users are longer). The GPU smoke re-measures it (G2: pass if the write-back peak is at most 10,400 MiB, else 20,480) and writes `gpu/max-reviews`.

## Evaluation

Our scorer (`scripts/small_model_heldout.py` of the run tree, one ticket per model and set), show-time inputs `--inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets 0,1,3,5,9,16,32,128,300,1000`, session inputs on, writers through `SM189_WRITERS` with `SM189_SOURCE=user_id:2`, K = 3, writer weights int8 per output row (w8, as the trunk); GPU cap 0.8, retry passes at 0.92 for memory only.

- **Sets.** The 732 set (`eval-users-732-fit.json`, 723 users) and the 765 decisive users (`users-decisive.json`, ids >= 5000 of the 1,500 pool; SM185's and SM189's copy). Neither shares a user with the gate tier (SM189's check) nor with the 8,000 cool-down users of Small (SM185 scored on both).
- **Formats.** REF (`w8+s8hx8`) on both sets, and Small's shipped card-state format **F6** (`w8+lr2.16.4q6x8`: T24 with int6 factors, the format of the 2026-11-28 family release for Big and Small) on the 732 set. The write-aware F6 loop stores the state after the answer and the write, with the write's `v` in the low-rank basis (SM189's T24 code, int6 factors).
- **Report only** (from the `--dump-scope all` dumps of the REF scorings): both heads by Logic's gap bins (answers of the user since the card's previous answer: 1-15, 16-63, 64-511, 512-4095, 4096+), cards with 128+ earlier answers, within-user AUC; the format cost (F6 vs REF) of both models; training reviews/s, minutes, peak memory; GPU minutes.

## Rules (pre-registered; `sm195_report.py`)

Statistic as SM183 / SM189, per head: % = 100 x (sum over users of LogLoss x reviews of the write-back model / the same of its matched control - 1), benchmark rows, paired user bootstrap with 2,000 draws (`default_rng(0)`), 95% CI, on the rule users (a finite row for both models on both heads, equal benchmark sizes). Selftest: SM185's two-head rows relabelled give SM185's -0.549% [-0.650, -0.453] instant and -0.034% [-0.060, -0.014] curve (done, OK).

The write-back is a **costed** change (more parameters and more compute per review in the fork, 0 B per card), so the bar is 0.05%.

- **Instant passes on a set (REF):** change at most -0.05% with the CI upper bound below 0.
- **Kept at the shipped format:** the same on the 732 set at F6.
- **Curve (two-head arm), per set:** "curve helps" if the change is at most -0.05% with the CI upper bound below 0; "curve not worse" if the CI upper bound is at most +0.05%; "curve worse" otherwise. The arm's curve label is "curve helps" if both REF sets say so, "curve not worse" if both REF sets are at least "not worse", else "curve worse". F6 is reported too.
- **Verdict, two-head arm:** GO if the instant change passes on both REF sets, is kept at F6, and the curve label is not "curve worse"; PARTIAL if the instant change passes on one REF set, or on both but is not kept at F6 ("PARTIAL (not kept at F6)"), or passes everything but the curve is worse ("PARTIAL (curve worse)"); NO GO otherwise. The curve label is reported with the verdict in every case, so "the write-back helps the curve head" is answered on its own.
- **Verdict, Instant-Only arm (if run):** as SM189's arm B: GO if it passes on both REF sets and is kept at F6; PARTIAL / NO GO as above.
- **Pending** (exit 2): fewer than 720 rule users on the 732 set or 743 on the decisive users, a non-finite row, or a missing scoring.
- **Cost, always stated:** +85,136 parameters (+25.6% of Small with session inputs), +0 B per card and per note, +83,968 multiply-adds per update row; training reviews/s and minutes against the control; scoring minutes against the control.

## Proofs

CPU (`sm195_check.py cpu` -> `check-cpu-sm195.json`):

- **K1a trainer = SM189's.** `sm195_train.py --arch w64-c1-d2p1u1 --loss instant --source user_id:0` and `sm189_train.py` give the same saved tensors bit for bit (control and write-back, 2 users, both phases, CPU).
- **K1b control = stock.** The two-head control path leaves the model's `_interleaved_streams` untouched and its outputs equal the stock forward bit for bit (both bases).
- **K1c only the trainer is new.** The run tree differs from SM189's `37b5561b` in `scripts/sm195_train.py` only (scorer, model and writer code unchanged).
- **K2 writers on, step 0 = base, bitwise.** With the writers' gate forced to 0, the routed Picard forward (K = 3) equals the stock forward bit for bit on all six head outputs (curve weights, scales, decays, instant logits), and the stock loss too; K = 1 as well. Both Small bases.
- **K3 the writes act.** With Logic's init the instant logits and the curve head's outputs change; SM189's instant path and the routed path agree exactly.
- **K4 causality.** Writes fire exactly on the answer rows; perturbing every row after the middle leaves every earlier output unchanged (0.0); perturbing an answer row leaves its own query and everything before unchanged (0.0, five probes); both heads.
- **K5 codecs.** The write-aware loop with no-op writes equals the scorer's stock codecs bit for bit on Small's card:0 (REF, T24, F6).
- **K6 scorer hook on Small.** On 2 users (REF, the GPU scoring path on the CPU), the zero-gate writers give the stock rows on both heads, and the init writers change them.

GPU smoke (`sm195_gpu_check.py`, first ticket, `gpu/check-gpu-sm195.json`): **G1** the NVRTC WKV beyond 4,096 steps with w = 1 virtual steps; **G2** training memory at 40,960 reviews (else 20,480) on the longest gate user, plus the control and the Instant-Only write-back model at the chosen cap; **G2b** reviews/s over 20 + 20 gate users, control and write-back; **G3** the scorer on the GPU path, 3 users, both heads: REF zero gate within 3e-6 per user and 1.5e-6 on the mean (see the note below), F6 within the discrete-codec rule (3e-4 per user, mean 1e-4), the init writers change the rows; **G4** the stock REF rows of the base equal SM185's committed rows within 1.5e-6 (the control reproduces). Any failure stops the launcher before training.

*Note, 12-02 20:40 (after the first smoke, before any training or model score):* the first smoke failed G3 REF only on the curve head of one user, whose zero-gate row differed from the stock row by 2e-6 (rows are rounded to 6 decimals; instant at most 1e-6; the CPU proof K6 of the same code gives exactly 0.0; F6 and G4 passed, G4 exactly). The write-aware loop runs card:0 and note:0 through a float single step plus the int8 row quantiser on the GPU, the stock path through the int kernel, and the curve head amplifies a sub-rounding state difference. As SM189 did for the same cause (1e-6 to 1.5e-6), the REF tolerance became 3e-6 per user and 1.5e-6 on the mean; that is about 1/50 of the 0.05% bar on a 0.3 LogLoss (1.5e-4). Smoke figures in `gpu/check-gpu-sm195.json` are those of the rerun.

## Budget and ETA

| step | GPU (estimate) |
|---|---|
| GPU smoke | 10-15 min |
| two-head control training (150.5 M reviews at about 35k reviews/s) | 70-85 min |
| two-head write-back training (at about 16k reviews/s) | 155-175 min |
| scoring: control 732 REF / decisive REF / 732 F6 (about 15 / 17 / 20 min); write-back with K = 3 (about 30 / 35 / 75 min, from SM189's Tiny ratios) | 3.0-3.5 h |
| **two-head arm total** | **about 7.5-9 h** (hard stop 10 h: `BUDGET_TOTAL` 600 minutes; no ticket starts if its expected minutes would cross it) |
| Instant-Only arm (follow-up) | about 6.5-7 h |

Launch about 21:30-22:00 Wed 12-02; `SM195 DONE` about 05:00-07:00 Thu 12-03. Trainings have no snapshots: a stop or failure restarts that training from scratch.

## Doubts

- **Recipe.** Not the release cool-down: no teacher, AdamW, 5,000 users, 40,960 reviews per user. A GO says the writers help Small under a matched continued training; folding them into the next family's cool-down is a separate step. Without the teacher, both models may drift from the SM185 checkpoint (the curve head especially); the matched control removes that from the comparison, but the absolute curve numbers are not those of the release recipe.
- **Review cap.** 40,960 instead of SM189's 81,920 (memory). The Tiny gain grew with the gap; long histories are cut earlier here, which may shrink the effect a little.
- **Source layer.** user:2 follows Logic's "step before the last" rule; Small's other choices (the last step deck:3, or user:0 as on Tiny) are not screened.
- **Picard depth.** K = 3 in training and scoring; on the CPU proof user the K = 3 vs K = 4 difference of the instant logits is 1.3e-3 (two-head) and 4.9e-4 (Instant-Only), larger than on Tiny. No K = 4 scoring run fits the budget; if the result is a GO, a K = 4 check on 60 users is the first follow-up.
- **F6.** Each review now adds two rank-1 terms; the shipped rank rule may drop part of the write (SM189: T24 ate about a quarter of the Tiny gain).
