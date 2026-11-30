# Top-down write-back to card and note states (SM189): design

Written Mon 2026-11-30, before any GPU ticket (only the CPU proofs ran first). Branch `sm189` (from `origin/main`, `d777926a`), worktree `C:/Users/jonat/workspace/wt/sm189`. Run tree (training code, scorer and writer code): `C:/Users/jonat/workspace/wt/sm189-run`, branch `sm189-run` = `43ed0f07`, one commit on top of the combined scorer tree of the Big session-input run (`05c20ad5`, which contains the session-input feature code `cd220759` and the low-rank codec of the shipped formats `2bf73744`). The trees that SM188 trains and scores from (`wt/sm179-run`, `wt/sm187-run`) are not touched. Track: small model.

**Credit.** The idea was suggested by Logic (Anki RWKV Discord), who also published code and an experiment log: `Logiquo/anki-rwkv`, branch `exp/tiny-io-writeback`, log `docs/CROSS_CARD_WRITEBACK_LOG.md` (EXP-008 onwards). The writer code here is ported from commit `e3ea08ff7afd0cabafe8e0a4bd0d563a9b31e9a0` of that branch (the writer and training code in that tree last changed in `c592af47`), after review, and none of their scripts were run.

## Question

Logic reports that a "top-down write-back" lowers the instant LogLoss of our released six-layer Tiny Instant-Only model (SM130) by 0.106% to 0.113% against a matched continued-training control on the 732 set (0.280564 to 0.280246 at int8 weights and int8 states, about 0.19% for cards whose previous answer lies 4,096 or more answers back), with no extra state per card or note. This is much smaller than the gain of the session inputs (0.5% to 0.6%, SM183, SM185, SM187). Three questions:

1. Does the gain reproduce in our pipeline against a matched control (arm A, the release)?
2. Does it add on top of the session inputs (arm B, the six-layer Tiny Instant-Only with session inputs (SM183)), which is the base of the next family?
3. Does it survive the shipped Tiny card-state format T24 (rank 2 below 16 answers, rank 4 after, int8 factors)?

## The write-back, mapped onto our state

The six layer steps of six-layer Tiny (SM130) are card:0, deck:0, note:0, preset:0, user:0, deck:1 (width 64, four heads of 16). Each card has one card:0 state (a 4 x 16 x 16 WKV matrix plus two 64-float token-shift vectors) and each note one note:0 state of the same shape.

- **Which pass.** Only the update (answer) pass, i.e. the rows with skip 0 in the card and note streams. Query (prediction) rows never write. After the whole stack has processed the answer row of review t, the two writers write once into that card's card:0 state and that note's note:0 state; the write is visible from the entity's next row on.
- **Inputs.** `h_card0` = the residual stream after card:0 at that row; `h_sup` = the residual stream after **user:0** (layer step 5 of 6). This follows Logic's code (`forward_arm_logits`: `step_idx == n_steps - 2`), not "the L5 (deck:1) output" of the first description: deck:1 is not needed to write and is skipped in the passes that only compute the writes. The source is configurable (`SM189_SOURCE` / `parse_source`: `user_id:0` by default, `top` = the last layer step), so a five-layer Tiny without deck:1 reuses the code unchanged (its last step is user:0). `u = [LN(h_sup), LN(h_sup - h_card0)]`.
- **Writers** (`SelfReplaceWriterV2`, one for the card, one for the note, verbatim shapes): two LayerNorms (64), `fc1` 128 -> 128 with SiLU, then per head: `k_hat = normalize(W_k h)` (16 per head), `v = sigmoid(W_v_scale h) * normalize(W_v h)`, `a_raw = sigmoid(W_a h)` (16 per head), gate `g = sigmoid(W_g h)` (one per head), `a = g * a_raw`. 42,568 parameters each, 85,136 together: 185,057 -> 270,193 parameters for the release (+46.0%; 185,825 -> 270,961 for the session model). The writers' Linear weights are stored and scored as int8 per output row like the trunk's (w8).
- **Write = one extra RWKV-7 step** in the entity's own WKV state with `w = 1`, `kd = k_hat`, `k = k_hat * a`, `r = 0`: per head `S <- S - S k_hat (a * k_hat)^T + v (a * k_hat)^T = S + (v - S k_hat)(a * k_hat)^T`, a generalised delta rule (per-channel rate `a`; `a = beta * 1` would be the plain `S + beta (v - S k) k^T`). Only the WKV matrix changes; token-shift vectors and the stored size are unchanged (+0 B per card and per note).
- **Init** (Logic's, kept): writer gates `sigmoid(-2.5)` for the card writer and `sigmoid(-3.0)` for the note writer, `a_raw = 0.5`, `v_scale = sigmoid(-1)`: the writes start small but not zero (mean `a` about 0.038 card / 0.024 note in our CPU run, Logic: 0.038). So step 0 is not the base model; step-0 equality is proven with the gate forced to zero (below). A zero-initialised gate was not chosen: Logic found that a starved start learned less (their V1 vs V2), and the matched control removes any step-0 offset from the comparison.
- **Whole-history computation.** Training and scoring see a user's history at once, so the writes (which depend on the top of the stack and change card:0 / note:0 at later rows) are solved by Picard passes: pass 1 without writes; each later pass writes from the previous pass's `h_sup` / `h_card0`. K = 3 passes (Logic's trained depth; their audit: K = 3 equals K = 4 to six decimals and a true one-row-at-a-time run within 7.5e-7). In training, pass 1 runs without gradient, passes 2 and 3 with it (Logic's "unrolled" gradient; pass 2 checkpointed). In the model the write is laid out as a virtual row right after each answer row of the entity (training: the stock NVRTC kernel on `[B, 2T]` rows; scoring: the scorer's own state codecs, below).
- **Scoring with stored-state formats** (`coded_wkv`). The phone stores a card's state once per review, after the answer step and the write. So the write-aware scorer loop runs the stock answer step (whose output uses the float update, as stock), then the write step on that float state, then stores the codec's reconstruction of the state after both: REF = int8 rows with float16 scales (`int_row_quant`, the int kernel's rounding); T24 = the low-rank codec's `encode` with the write's `v` added to the basis (`span(previous factors, v_answer, v_write)`), the shipped tier rule `rank = min(answers, 2 or 4)` and int8 factors. With every write a no-op this loop equals the stock scorer's codecs bit for bit on real tensors (proof K5, with the stock basis).

## Review of Logic's implementation (port source `e3ea08ff`)

- **Correctness.** The writer, the virtual step (`run_interleaved_wkv_buckets`: per entity sorted by time key, real rows `2t`, writes `2t + 1`) and the Picard driver are consistent with the description above; I found no math error. Their pre/post-WKV split re-implements the layer-0 time mixer for real rows only (token shift over real rows, the stock `RWKV7_WKV` on the interleaved rows), which is what the port does too.
- **Leaks.** None found. A write at review t uses `h_sup` of the answer row t (which has seen the rating of review t, as the stock state update does) and lands strictly after that row, so it reaches only later rows of the same card or note: the query of review t never sees it. Their audit perturbs future rows (prefix unchanged, 0.0) and the answer row right after a query (that query unchanged, 0.0); our proof K4 repeats both on our code with exact zeros.
- **Control.** Matched: `arm0_ctl` runs the same script, users, seeds, phases and learning rates without writers (the control gains 0.025% over the frozen release by itself). Seeds 2025 / 2026 of the control differed by only 0.002%.
- **Caveats.** Their scores come from their own whole-history evaluator, not our scorer (no `--split-existing`, deleted cards kept, BF16 compute for most results; their final "exact shipped" numbers are FP32 with int8 rows). They trained without the replay teacher and with AdamW, unlike our cool-downs (fine for a matched comparison, but the arms are not our release recipe). Their per-tensor int8 audit showed the gain does not survive a coarse per-tensor state rounding (per-row int8, as shipped, keeps it). T24 was never tested.

Their EXP-008+ results as they report them (instant binary LogLoss change, 95% CI; "eval_464" = 464 users of the 732 set; all vs a matched control unless noted):

| run | users / recipe | result |
|---|---|---|
| EXP-008 card writer only (V1, +0 B) | 2,000 gate users | -0.049% [-0.061, -0.038] (gap >= 4096: -0.079%) |
| EXP-008 16-byte snapshot / native second card layer | 2,000 | -0.0075% / -0.0043% |
| EXP-009 ablation: writer reads only h_card0 | 2,000 | +0.0003% (no effect: the gain comes from the upper layers) |
| EXP-009 writer reads h after note:0 | 2,000 | -0.029% |
| EXP-009 V2 card writer | 2,000 | -0.053% [-0.065, -0.041] |
| EXP-009 V2 card + note writers | 2,000, seeds 2025 / 2026 | -0.055% / -0.054% |
| EXP-009c + sparse cross-card push | 2,000 | no further gain (closed) |
| EXP-010 V2 card + note writers | 5,000 gate users, 732 set | -0.107% [-0.125, -0.092]; 268 fresh users -0.107%; gap >= 4096: -0.185% |
| EXP-010 at int8 weights + int8 rows (FP32) | 5,000, 732 set | 0.280564 -> 0.280246, -0.113% [-0.131, -0.098] |

Their log has no L5-removal (deck:1) experiment yet; it is mentioned on Discord only (follow-up below).

## Arms

| arm | base | what differs between its two models |
|---|---|---|
| **B (decides)** | six-layer Tiny Instant-Only with session inputs (SM183), `sm183-io-ses-p2` (sha256 8756f467...) | `sm189-b-ctl` (recipe, no writers) vs `sm189-b-wb` (recipe + writers) |
| A (reproduction) | six-layer Tiny Instant-Only (SM130), release `sm130-io-dec2ep32k-p2` (sha256 23f03728...) | `sm189-a-ctl` vs `sm189-a-wb` |

B runs first because it answers the question that matters for the next family; A runs only if B (with the smoke) used at most 420 GPU minutes, which keeps the total near the 12-hour target. If A is skipped, a NO GO on B cannot tell "does not reproduce" from "redundant with the session inputs"; A is then the follow-up.

## Recipe (Logic's EXP-010, `scripts/sm189_train.py`)

Ported as it is: users = the 5,000 gate training users of `tiers.json` (a subset of the 8,000 users every Tiny model trained on), `random.Random(2025)` shuffle; phase A = the first 500 users with the trunk frozen (writers lr 1.5e-3, instant head lr 2.5e-4, 10% warm-up, half-cosine to 50%); phase B = the first 5,000 reshuffled (trunk lr 1.4e-4 with a min(50, 8%)-step warm-up, writers 0.5 x 1.5e-3, head 0.75 x 2.5e-4, cosine to 0); one AdamW step (betas 0.9 / 0.99, eps 1e-8, weight decay 1e-4, clip 1.0) per 2 users (2,750 steps); each user's first 163,840 reviews from a zero state as one batch; BF16 compute copy of an FP32 master (writers FP32); loss = the instant head's 4-class cross-entropy on query rows; batch seed 2025 + user (+10,000 in phase B); Picard K = 3, unrolled gradient over passes 2-3 in phase B. Training size: 271,351,222 reviews in phase B (users capped at 163,840; 570 users are longer), about 27M more in phase A. Logic's "5k continued training" is this recipe (5,000 users), so it is used for both arms of both bases, identical except the flag.

Differences from Logic's run, and why: (1) the training batches are built exactly as our scorer builds them (`scripts/sm31_inputs` show-time `e2s-query` inputs, deleted cards "neighbour", the 8k run's dataset), so that training and scoring see the same inputs our released models were trained and scored on (Logic: the show-time export with `EXPERTIUM_END_TO_START=1`, deleted cards kept); (2) our NVRTC WKV kernel instead of their ROCm Triton kernel, with its timestep limit raised (checked beyond 4,096 steps on the GPU smoke, G1); (3) GPU memory capped at 0.8 of 16.3 GB; Logic measured up to 17.7 GB at 163,840 reviews on a 24 GB card, so the smoke (G2) trains the write-back arm on the longest gate user at 163,840 reviews, and if that fails every arm uses 81,920 (pre-registered, written to `gpu/max-reviews`); (4) arm B adds the session inputs (`SM179_INPUTS=session`) to both of its models. Not ported: their evaluator, Triton kernels, cross-card arms, hooks and launchers.

## Evaluation

Our scorer (`scripts/small_model_heldout.py` of the run tree, one ticket per model; writers through `SM189_WRITERS`, K = 3), show-time inputs `--inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets 0,1,3,5,9,16,32,128,300,1000`, GPU cap 0.8 then retry passes at 0.92 for memory only.

- **Sets.** The 732 set (`eval-users-732-fit.json`, 723 users) and the 765 decisive users (`users-decisive.json`, ids >= 5000 of the 1,500 pool, as SM181 / SM183). Checked 11-30: neither set shares a user with the screen (2,000), gate (5,000) or final (8,000) training tiers, nor with any Tiny cool-down protocol (8,000 users), so no Tiny model and no SM189 arm trained on them (the decisive set's problem in SM187 concerned Big only).
- **Formats.** REF (`w8+s8hx8`: int8 weights, int8 rows with float16 scales, int8 shift vectors) on both sets for arm B and on the 732 set for arm A; T24 (`w8+lr2.16.4q8x8`, the shipped Tiny format) on the 732 set for both arms (as SM186). T24 on the decisive users only as a follow-up.
- **Report only** (from `--dump-scope all` dumps of the REF scorings and the revlog card order): instant LogLoss for cards with 128+ earlier answers, by Logic's gap bins (answers of the user since the card's previous answer: 1-15, 16-63, 64-511, 512-4095, 4096+), within-user AUC; the Picard depth check (arm B at K = 4 on 60 users of the 732 set vs K = 3); training reviews/s, minutes, peak memory; GPU minutes.

## Rules (pre-registered; `sm189_report.py`)

Statistic as SM183: % = 100 x (sum over users of LogLoss x reviews of the arm / the same of its control - 1), instant head, paired user bootstrap, 2,000 draws, numpy `default_rng(0)`, 95% CI, on the rule users (a finite row for both, equal benchmark sizes). Selftest: SM183's 732-set rows relabelled give -0.589% [-0.699, -0.484] as SM183 reported.

- **Passes on a set (REF):** instant change <= -0.05% with the CI upper bound below 0.
- **Kept at T24:** the same on the 732 set at T24.
- **Verdict (arm B):** GO if it passes on both sets and is kept at T24; PARTIAL if it passes on one set (or on both but is not kept at T24; the main session decides); NO GO otherwise. **Pending** (exit 2): fewer than 720 rule users on the 732 set or 743 on the decisive users, a non-finite row, or a missing scoring.
- **Arm A:** "reproduced" if it passes on the 732 set at REF (compared with Logic's -0.106% / -0.113%, noting their different evaluator).
- **Cost, always stated:** +85,136 parameters (+46.0% of Tiny's weights, about +85 KB at int8; small next to card states, but stated), +0 B per card and per note; update-row compute +83,968 multiply-adds for the writers (Logic: +51% of the trunk's update-row multiply-adds; their single-thread CPU measurement +19.5% per update pass, +0.7% per query, +10.5% per query + update pair; not re-measured here, a fork timing follows only after a GO); training time vs control.

## Proofs

CPU (`sm189_check.py cpu` -> `check-cpu-sm189.json`, ALL OK, 70 s):

- **K1 flag off = today, bitwise.** The trainer's control path gives the stock `forward_batch_variant` instant logits bit for bit (both bases); the run tree's scorer with `SM189_WRITERS` unset gives the same rows as the reference scorer tree `05c20ad5` (2 users, REF, the GPU scoring path on the CPU): difference 0.0.
- **K2 flag on, step 0 = base, bitwise.** With the writers' gate forced to 0, the Picard forward (K = 3, every virtual row executed) equals the stock forward bit for bit, and K = 1 (no writes) too; in the scorer the forced-zero gate gives rows identical to the stock scorer (0.0).
- **K3 the writes act.** With Logic's init the logits change (max |d logit| 0.82 / 0.96) and the scorer's rows change (2.9e-4 in LogLoss): the hook is live.
- **K4 update passes only, causality.** Writes fire exactly on the answer rows (1,200 of 1,830 rows); perturbing every row after the middle leaves every earlier logit unchanged (0.0); perturbing an answer row leaves its own query and everything before unchanged (0.0, five probes); so query rows are unchanged until a later review.
- **K5 codecs.** The write-aware loop with no-op writes equals the scorer's stock codecs bit for bit (REF int8 rows; T24 with the stock basis). With the write's `v` in the T24 basis (always on in scoring) the WKV output moves by up to 2.2e-4 on this user (float32 eigen-basis rounding amplified by int8 factor code flips, the discrete-codec case); this is judged on the GPU (G3) by the discrete-codec rule.
- Trainer smoke on the CPU (2 users, both phases, unrolled gradient): runs, mean `a` 0.038 card / 0.024 note at init.

GPU smoke (`sm189_gpu_check.py`, first ticket, `gpu/check-gpu-sm189.json`): **G1** the NVRTC WKV at T = 20,000 (forward) and T = 600 (gradients) vs the CPU reference, with w = 1 virtual steps, within 1e-3; **G2** training memory at 163,840 reviews (else 81,920) on the longest gate user, and its reviews/s; **G3** the scorer on the GPU path, 3 users: REF with no-op writes equal to the stock scorer within 1e-6 per user, T24 within the discrete-codec rule (per user 3e-4, mean 1e-4), and the init writers change the rows. Any failure stops the launcher before training.

## Budget and ETA

| step | GPU (estimate) |
|---|---|
| GPU smoke | 0.3-0.6 h |
| arm B: control + write-back training (Logic: 31 / 61 min on their GPU; ours unmeasured, 1-2x) | 1.5-3.8 h |
| arm B scoring: control 3 x ~20 min, write-back 3 x ~45-75 min (three Picard passes and a torch step loop) | 2.8-4.7 h |
| arm A (only if arm B used <= 420 min): training + 732-set scoring | 3.5-5.3 h |
| Picard K = 4 check, read-out | 0.3 h |
| **total** | **about 11 h (8.5-14.5); hard stop at 20 h (`BUDGET_TOTAL` 1200 minutes)** |

Queue: the GPU runs SM188 until about 13:30-16:00 Tue 12-01. SM188's launcher writes no end marker, so SM189's launcher waits for the line `SM188 DONE` in SM188's log (or `gpu/GO`, the main session's override after an SM188 STOP). Arm B read-out about 23:00 Tue 12-01; `SM189 DONE` about 04:00 Wed 12-02 with arm A (21:00 Tue-10:00 Wed). Trainings have no snapshots (1-2 h each): a stop or failure restarts that training from scratch. Memory: GPU cap 0.8; CPU workers six spawn processes reading one user each (well under 6 GB each).

## Doubts

- **T24.** T24 keeps rank 2 below 16 answers and rank 4 after. Each review now adds two rank-1 terms (the answer and the write), so a young card's state can reach rank 2 after one answer, while the shipped rule stores `min(answers, tier)` components: after the first answer only one of the two is kept, and older states lose more of each review than without writes. The write direction is kept in the basis (else the write would be dropped outright). If the gain shrinks at T24, the first follow-up is the rank rule `min(2 x answers, tier)` (more bytes for cards with one answer) or a writer trained through the T24 codec.
- **Picard depth.** Training and scoring use K = 3; the fork would run the exact online rule. Logic measured K = 3 = K = 4 = online within 1e-6; our K = 4 check on 60 users reports the residual.
- **Recipe.** Neither arm is our release recipe (no replay teacher, AdamW, 5,000 users). A GO says the writers help under a matched continued training; folding them into the next family's cool-down is a separate step.

## Follow-up (SM190 candidate): a five-layer Tiny without deck:1, with write-back

Logic is testing whether the write-back allows dropping the last layer step (deck:1) at equal LogLoss. Run only if SM189 is a GO or Logic reports it works. What removing deck:1 saves on six-layer Tiny (SM130): 19,725 parameters (10.7% of 185,057; about 7% of 270,193 with writers), about 18,700 of the 177,555 weight multiply-adds per row (10.5%) on **every** pass (query and update), and one deck state per deck (a 4 x 16 x 16 WKV matrix plus shift vectors). Deck states are per deck, not per card, so the per-card (and per-note) state saving is zero: the gain is compute and weights, not storage. The writers already read after user:0, which becomes the top layer, so the code is reused as it is (`SM189_SOURCE` default). Test: the five-layer Tiny (`w64-c1-d1p1u1`, deck:1 dropped from the trained six-layer weights) with write-back, trained with this recipe, against the six-layer release (and its matched control) on the same sets and formats (REF on both sets, T24 on the 732 set), rule: not worse than the six-layer control by more than the Tiny budget at the CI upper bound.
