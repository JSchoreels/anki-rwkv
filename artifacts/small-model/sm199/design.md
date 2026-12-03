# Five-layer Tiny with a shared-bottleneck write-back (SM199): design

Written Thu 2026-12-03 about 10:45, before any implementation or GPU ticket. Branch `sm199` (from `origin/main`, `da6e89b7`), worktree `C:/Users/jonat/workspace/wt/sm199`. Track: small model (the user's standing request of 11-27: explore features that improve LogLoss or shrink the models). **Status: not launched.** The faithful reproduction needs about 69-87 GPU hours for its two arms, far over the 14-hour limit of the brief, so this file gives two options with their costs (section 6) for the user to choose; nothing is queued.

**Credit.** The idea and the code it is ported from were suggested by Logic (Anki RWKV Discord). Source read as data only (nothing run, imported or copied as code): `Logiquo/anki-rwkv`, branch `exp/tiny-io-writeback`, files read at `08fc4c59` ("docs: log EXP-016 5L SM99 full-convergence victory ...") plus `5bfa2b74` (the five-layer quantized evaluator's writer key). Files read: `docs/CROSS_CARD_WRITEBACK_LOG.md` and `docs/GPU_OPTIMIZATIONS.md` (the commit's diff), `scripts/exp011_five_layer_lab.py` (writer, arms, 5k scratch recipe), `scripts/exp014_full_convergence_lab.py` (full-convergence trainer and evaluator), `rwkv/model/state_carry_chunks.py`, `scripts/exp009_self_replace_lab.py` (pools, bootstrap). Logic's experiment names (EXP-0xx, WB0x) are kept as they appear in that log.

## 1. What Logic's code does

### The architecture

- **Trunk.** The five-layer Tiny `w64-c1-d1p1u1`: layer steps card:0, deck:0, note:0, preset:0, user:0. It is the release six-layer Tiny Instant-Only (SM130) without its last step deck:1 (19,725 parameters). Release base: 165,332 trunk parameters.
- **Writer** (`SharedBottleneckMultiStreamWriter`, `exp011_five_layer_lab.py` lines 110-200, B = 24, streams card, deck, note). It writes into the layer-0 state of the card, deck and note streams after every answer (update) row. For a stream s, at answer row t:
  - inputs: `h_sup` = the residual stream after user:0 (the last layer step; `h_sup_step = 4`) at row t, and `h_s` = the residual stream right after stream s's layer-0 step at row t;
  - shared part: `z = SiLU(fc_sup(LN_sup(h_sup)) + fc_delta(LN_delta(h_sup - h_s)) + bias_s)`, a 24-wide vector (`fc_sup` 64->24 with bias and `fc_delta` 64->24 without bias are shared by the three streams; `bias_s` is per stream);
  - per-stream heads (24 -> 64 or 24 -> 4 heads): `k = L2-normalise per head(W_k z)`, `v = sigmoid(W_vscale z) (per head) x L2-normalise per head(W_v z)`, `a = sigmoid(W_g z) (per head gate) x sigmoid(W_a z) (per channel)`;
  - the write is one RWKV-7 step with decay w = 1, receptance r = 0, removal key kd = k, key k x a and in-context rate a. In effect `S <- S + (v - S k)(a * k)^T` on each 16 x 16 head: a rank-1 delta-rule move of the state towards v along k, no decay, no output at the write itself. It is placed right after row t's own update (time key 2t + 1), so the next row of the same card / deck / note reads it.
  - +0 bytes of state per card, note or deck (it writes into existing matrices). Removing deck:1 saves one deck state layer per deck.
- **Parameters.** Shared part 3,352 (two LayerNorms 2 x 128, `fc_sup` 1,560, `fc_delta` 1,536); per stream 5,024 (`bias_s` 24, `W_k` 1,600, `W_v` 1,600, `W_a` 1,600, `W_vscale` 100, `W_g` 100); three streams: 18,424. Total 165,332 + 18,424 = **183,756**, 1,301 fewer than the six-layer release (185,057). (Checked by hand from the module definition.)
- **Init.** `W_v` normal std 0.08, bias 0; `W_vscale` weight 0, bias -1; `W_a` weight 0, bias 0; `W_g` weight 0, bias -2.5 for card and -3.0 for deck and note; `W_k`, `fc_sup`, `fc_delta` PyTorch defaults; `bias_s` 0.
- **Batch forward.** Because the write at row t needs `h_sup` at row t, which depends on earlier writes, a whole sequence is computed by fixed-point (Picard) passes: K passes, each pass using the previous pass's `h_sup` / `h_s` at the answer rows; the first pass has no writes. Training: K = 3, gradient through the last pass in the constant-LR epochs (`--ws-unroll 1`) and the last two in the cool-down (`--cd-unroll 2`), with "answer-only non-final passes" (Logic's WB08: passes before the last compute only the answer rows, exact in evaluation). Evaluation: K = 6 (BF16 headline), K = 10 for the exact FP32 and int8 runs.

Our port of the same delta-rule write (top-down write-back (SM189), `wt/sm195-run/expertium/model/sm189_writeback.py`) has the same write step, the same time key and the same Picard scheme, but a different writer: one full `SelfReplaceWriterV2` per stream (hidden 128, 42,568 parameters each), two streams (card:0, note:0), K = 3 with the gradient through the last two passes, no answer-only passes.

### The training recipe of the headline run (EXP-016)

From the log entry and `exp014_full_convergence_lab.py` (training commit `29d65c2f`, dirty from unrelated files per Logic):

- **From scratch**, seed 2025, Instant-Only (`curve_loss_weight = 0`), BF16 compute copy of an FP32 master.
- **Data:** the 8,000 final-tier training users (`tiers.json`, the same users as our cool-downs), whole histories, about 581.9 M reviews per epoch (the size of our cool-down passes); 10 epochs = 5,819,427,254 reviews, 209,218 updates (one update per chunk of about 32,768 reviews: short users packed together, long users cut into carried-state chunks with the state detached between chunks). User order reshuffled per epoch (`seed + epoch x 10007`).
- **Schedule:** 8 constant-LR epochs (20-update linear warm-up, then the peak) and 2 cool-down epochs with `one_minus_sin` from the peak to 0 over the cool-down's reviews.
- **Optimizer:** our release optimizer family (`expertium-iter53`): Muon (momentum 0.95, lr 2.5e-3, i.e. `lr_scale` 2.5e-3 / 7e-4, weight decay 0.01 / `lr_scale`) for the 2-D weights including the writer's, AdamW (lr 7e-4, betas 0.9 / 0.999, eps 1e-18, no weight decay) for the rest; gradient clip 0.5.
- **Distillation:** an offline cache of the Big Instant-Only teacher (SM99) predictions for the 8,000 users (`sm99-final8k-e2s`); loss = cross-entropy of the four rating logits against `alpha x teacher + (1 - alpha) x one-hot`, alpha 0.9 in the constant-LR epochs and 0.5 in the cool-down.
- **Inputs:** end-to-start intervals on every row (query and update rows) and the raw missing-id flags, i.e. NOT our release convention (show-time intervals on query rows only, deleted cards "neighbour"). Logic discloses this and shows the gain on users with no deleted card at all (37 users, -0.263%) and with under 1% deleted (182 users, -0.214%). No session inputs.
- **Cost on his GPU** (Radeon RX 7900 XTX): 14.31 h; 119.9k reviews/s in the constant-LR epochs, 91.6k in the cool-down; his six-layer control without writers ran at 149.7k reviews/s with the same recipe.

### His evaluation protocol (eval_732)

- **Users:** the 732 gate-tier evaluation users with id < 5000 (`tiers.json`). Our 732 set is the same pool minus the 9 "never fit" users (650, 4501, 1601, 1534, 70, 4922, 4379, 1479, 4625): 723 users. Those 9 are the longest histories; they include his largest user (4625, 919,958 reviews) and four of the five full histories of his parity audit (4501, 4922, 4625, 1601), and his gain grows with history length (gap bin 4096+: -0.27% to -0.31%), so dropping them can only shrink the effect a little.
- **Labels:** every query row of the whole history ("unbroken"; 42,731,403 instant labels), carried state in 65,536-review chunks. Instant probability = 1 - P(Again); metric = binary cross-entropy averaged over all labels (`rw_BCE`), also the user average (`ua_BCE`), 4-class cross-entropy and AUC; paired user bootstrap for the CI. We score the benchmark test reviews of each history instead (FSRS-6 benchmark rows, one whole-history sequence, LogLoss weighted by benchmark size), so absolute numbers differ (his release Tiny 0.280566; ours on the 732 set about 0.2753).
- **Precision:** the headline is BF16 at K = 6; the exact run (`5bfa2b74`) is pure FP32 and "w8-pc + s8 + fp16 shifts" at K = 10, the equivalent of our REF format (`w8+s8hx8`). There is no equivalent of our shipped Tiny format T24 (low-rank card / note state) and no equivalent of our 765 decisive users (ids >= 5000).
- **Baseline:** the FROZEN release six-layer Tiny Instant-Only (SM130), 43 epochs in our chain (it inherits the earlier twelve-layer chain, then 3 recovery epochs and a 2-pass cool-down), scored in his harness (0.280566; 0.280561 in the matched harness). Not a control trained the same way.

### His headline numbers and his own matched evidence

- EXP-016 vs the frozen release: **-0.2152% [-0.2437, -0.1866]** (BF16, K = 6, 561 of 732 users better); -0.2264% [-0.2551, -0.1984] in w8 + s8 (K = 10); on the 268 users outside his tuning pool -0.2249%.
- **Matched, from scratch, short (EXP-013, 5,000 gate users, one pass, first 163,840 reviews per user, hard labels, Muon + AdamW, warm-up 20 updates, constant to 70% then `one_minus_sin` to 0):** five-layer + writer vs six-layer control **-0.239% (seed 2025), -0.154% (seed 2026)**, both CIs below 0; five-layer control vs six-layer control +0.072%; six-layer + the same writer vs six-layer control -0.283%; six-layer + writer vs five-layer + writer -0.044% [-0.119, +0.042] (deck:1 adds nothing once the writer is in). Models at about 0.2866, far from converged.
- **Recipe check (EXP-014):** a six-layer control trained from scratch with his long recipe (8 epochs, 6 + 2, another teacher `sm72e25`) ended at 0.280974, **+0.145% vs the frozen release**. So his recipe does not by itself beat the release; it suggests a matched ten-epoch control would sit near or above the release, and the -0.215% is not obviously "the training". It is still not a matched control (8 vs 10 epochs, other teacher).
- **Warm start fails for him too (EXP-013B):** fading deck:1 out of the trained release over 5,000 users gave -0.121% vs a matched five-layer warm control but +0.178% vs the release, consistent with our five-layer cut with write-back (SM190): +0.24% vs the six-layer control, NO GO.

## 2. Main protocol differences (his vs ours)

| item | Logic (EXP-016) | ours (SM199 as designed) |
|---|---|---|
| comparison | frozen release, different training | matched control, identical recipe |
| start | from scratch | from scratch (both options) |
| inputs | end-to-start on every row, raw missing-id flags, no session inputs | show-time intervals on query rows (`e2s-query`), deleted cards `neighbour`, session inputs (SM179 code) |
| teacher | Big Instant-Only (SM99), his own cache (`sm99-final8k-e2s`) | Option A: Big Instant-Only (SM99), our replay cache `artifacts/cache/kd-replay/sm99-big-inst-final8k-neighbour-e2s` (the cool-down's, show-time, neighbour); Option B: hard labels as his EXP-013 screen |
| users / labels | 732 users, every query row | 723 users of the same pool (9 longest never fit) + 765 decisive users; FSRS-6 benchmark rows |
| formats | BF16 K = 6; FP32 and w8 + s8 K = 10 | REF `w8+s8hx8` and T24 `w8+lr2.16.4q8x8` (shipped Tiny), K = 3 as in our write-back scorer |
| batch / state carry | one update per ~32k-review chunk, carried state per user | Option A: our release trainer (2,048 x 16 lanes, 32,768-review windows, strided state carry); Option B: whole users up to 81,920 reviews (SM189 trainer) |
| writer gradient | K = 3, unroll 1 (constant LR) / 2 (cool-down), answer-only non-final passes | K = 3, unroll 2 (our port); answer-only passes only if ported (Option A) |

## 3. SM199 arms (both options)

All arms trained identically (same users, order, schedule, inputs, seed, writer recipe), on the session-input base. Session inputs are feasible from scratch: they are six extra input columns (`SM179_INPUTS=session`, code in `wt/sm179-run` and in the write-back run trees), and they belong to the next family, so the result transfers to what we would ship. Logic's base (no session inputs) is not needed: his own stratified check shows the gain is not tied to the input convention, and the comparison here is internal (arm vs matched control).

| arm | architecture | writer | parameters (session inputs) | role |
|---|---|---|---|---|
| **a** | five-layer `w64-c1-d1p1u1` | shared bottleneck B = 24, card:0 + deck:0 + note:0, reading after user:0 | 166,100 + 18,424 = **184,524** | decides |
| **b** | six-layer `w64-c1-d2p1u1` | none | **185,825** | matched control |
| c (if affordable) | six-layer | the same writer, reading after user:0 (step 5 of 6, before deck:1, as Logic's `d2_cdn_shared24`) | 185,825 + 18,424 = 204,249 | report only: writer on six layers, and the price of removing deck:1 with the writer in |

**Size and compute of arm a vs today's six-layer Tiny:** 1,301 fewer parameters (-0.7%); +0 bytes per card and note; one deck state layer fewer per deck; per query + update pair about 345k multiply-adds vs 355k (deck:1's ~18.7k on every row removed; the writer adds about 20.5k on update rows only: `fc_sup` once, then per stream `fc_delta`, `W_k`, `W_v`, `W_a`, two 4-wide heads, plus three rank-1 state updates). So arm a qualifies as a free-or-better size change and gets the free-change bar. The runtime still needs the write step in the fork (Logic's WB09: a dedicated w = 1, r = 0 rank-1 update); it is not counted here.

## 4. Rule (pre-registered; applies to whichever option runs)

Statistic as the write-back screen (SM189) and the five-layer write-back test (SM190): % = 100 x (sum over users of instant LogLoss x benchmark reviews of the arm / the same of the control - 1), paired user bootstrap with 2,000 draws (`numpy.random.default_rng(0)`), 95% CI, on the rule users (a finite row for both and equal benchmark sizes).

- **Primary:** arm a vs arm b (same option, same seed), instant head.
- **GO** (Option A, the shipping decision): change at most **-0.05%** with the CI upper bound **below 0** on the 732 set at REF (723 users) AND on the 765 decisive users at REF, AND the same holds at T24 on the 732 set.
- **SCREEN PASS** (Option B, not a shipping decision): seed 2025 meets the GO condition on all three read-outs, and seed 2026 meets it on both REF read-outs. A screen pass makes Option A worth asking for; a screen fail closes the idea in our pipeline unless the user wants the long run anyway.
- **PARTIAL:** both REF read-outs pass but T24 does not (the main session decides). **NO GO** otherwise. **PENDING** (exit 2): fewer than 720 rule users on the 732 set or 743 on the decisive users, a non-finite row, or a missing scoring.
- **Report only:** c vs b and a vs c (732 REF and T24); cards with 128+ earlier answers; gap bins 1-15 / 16-63 / 64-511 / 512-4095 / 4096+ (as Logic's); within-user AUC; the writer gates' mean per stream; training reviews/s, minutes, peak memory; GPU minutes per ticket.
- Relation to the user's budgets: this bar is the free-change bar (min effect 0.05% with CI below 0); the Tiny budget (+1% vs Small, 11-18) and the compression budget (Tiny at most +1% vs Big at int8, 11-23) are far looser and are not used.

## 5. GPU-hour estimate (from our measured speeds)

Measured on this machine (16.3 GB GPU):

- release trainer, six-layer Tiny Instant-Only with session inputs: 64,833 / 64,853 reviews/s, 149.6 min per pass of 581.9 M reviews (cool-down of the Tiny with session inputs (SM183));
- write-back trainer (SM189 recipe), 222.5 M reviews: six-layer control 83,407 reviews/s (44.5 min), five-layer control 88,399 (42.0 min), five-layer + two full writers 41,042 (90.4 min, 2.15 x the five-layer control), six-layer + two full writers 40,697 (91.1 min); peak 8.8-10.0 GB with writers at 81,920 reviews per user (163,840 ran out of memory);
- scoring (SM190): writer model 21 + 26 + 52 = 99 min (732 REF, decisive REF, 732 T24), control 11 + 18 + 13 = 42 min.

**The shared-bottleneck writer is not cheaper to train than our full writers.** Its own layers are tiny, but the cost of the write-back is the Picard passes and the interleaved write rows, and it writes three streams instead of two. Logic's own numbers without answer-only passes: three-stream bottleneck 2.27 x its control, two-stream full writers 1.95 x. Estimate for arm a: about **2.4-2.5 x the five-layer control** without answer-only passes (about 1.6-1.8 x if Logic's answer-only non-final passes and unroll 1 are ported and half of his gain transfers). Arm c: about 5% slower than arm a.

### Option A: the faithful reproduction (10 epochs from scratch, SM99 teacher, 8,000 users)

| step | GPU hours |
|---|---|
| arm b: 10 x 581.9 M reviews in the release trainer at ~65k reviews/s | 25 |
| arm a: the release trainer with the writer ported, five-layer control ~69k reviews/s / 2.4-2.5 = ~28k (or ~40k with answer-only passes) | 40-58 |
| smoke (bitwise proofs on GPU, memory probe of the longest window) | 1 |
| scoring a + b (732 REF, decisive REF, 732 T24) | 2.5 |
| **total a + b** | **about 69-87 GPU hours (3 to 3.6 days of the GPU)** |
| arm c (optional) | +44-63 |

Engineering before any ticket: port the writer, the deck:0 write and the Picard passes into the release trainer (lanes, strided state carry, replay distillation, Muon), with bitwise proofs (zero gate = stock forward; carried write state across windows = one long sequence) and the scorer's three-stream path including deck:0 at T24: about one to two days of agent work. The write-back trainer (SM189 / SM195) cannot run Option A as is: it caps each user at 81,920 reviews (no state carry) and has no distillation.

### Option B: a matched from-scratch screen (Logic's EXP-013 in our pipeline), about 13 GPU hours

Run tree `wt/sm199-run` from the write-back run tree of Small (SM195), `7b7a86c7` (`scripts/sm195_train.py` already takes `--arch` and `--loss`). Changes: `--init scratch` (random init with seed, no base checkpoint), Logic's 5k scratch optimizer (Muon 2.5e-3 for 2-D weights, AdamW 7e-4 for the rest, warm-up 20 updates, constant to 70% then `one_minus_sin` to 0, clip as the trainer), one user per update, the shared-bottleneck writer with the deck:0 stream (and the scorer's three-stream path, deck:0 included at T24). Data: the 5,000 gate users, one pass, each user's first 81,920 reviews (222.5 M reviews; SM189's memory cap; the smoke may need 40,960 for the three-stream writer), hard labels, session inputs, `e2s-query`, deleted cards `neighbour`.

| step | GPU minutes |
|---|---|
| smoke (trainer on the longest gate user 6810 at the cap, both writer arms; scorer zero-gate = stock rows; writes change rows) | 25 |
| seed 2025: train b / a / c (45 / ~105 / ~110) | 260 |
| seed 2025: score b / a / c (732 REF, decisive REF, 732 T24: 42 / ~105 / ~105) | 252 |
| seed 2026: train b and a | 150 |
| seed 2026: score b and a (732 REF and decisive REF only: 29 / ~50) | 80 |
| read-out (CPU) | 10 |
| **total** | **about 13 GPU hours (777 min; hard stop 840)** |

What Option B settles: whether the five-layer + shared writer beats a matched six-layer control trained from scratch in OUR pipeline (our inputs, session inputs, our scorer, both evaluation sets, T24), with two seeds, as Logic found in his (-0.24% / -0.15%). What it cannot settle: whether the gain survives full convergence with the teacher (the shipping question), which only Option A answers. Engineering: about half a day of agent work (CPU proofs as SM190's C1-C5 plus: our writer equals Logic's formulas on random inputs, written from the formulas in section 1; one-row-at-a-time online writes equal Picard K = 8 within float tolerance on two users).

### Alternatives considered and not proposed

- **Warm start of both arms from one checkpoint** (cut deck:1 from the six-layer recovery epoch 41 and run the release 2-pass cool-down with the writer; control = the existing cool-down of the Tiny with session inputs (SM183)): about 10-13 GPU hours, but it needs Option A's trainer port anyway, and both our five-layer cut (SM190, +0.24%) and Logic's fade-out (+0.18% vs the release) say a warm-started five-layer model pays a co-adaptation price that a from-scratch model does not.
- **Fewer epochs of Option A** (2 epochs, 1 constant + 1 cool-down, teacher, 8,000 users): about 9-12 h for arm a + 5 h for arm b + scoring, so 17-20 GPU hours plus the full port; it is still not converged, so it costs most of Option A's engineering for a screen-level answer. Option B gives that answer cheaper.

## 6. Options for the user

1. **Option A, faithful reproduction:** arms a and b, 10 epochs from scratch with the Big Instant-Only teacher (SM99) on the 8,000 users, our inputs: **about 69-87 GPU hours** (+44-63 for arm c), plus one to two days of porting. Decides shipping.
2. **Option B, matched screen:** arms a, b, c from scratch on the 5,000 gate users, one pass, seeds 2025 (a, b, c) and 2026 (a, b): **about 13 GPU hours**, plus about half a day of implementation. Decides whether Option A is worth it.

Recommendation: Option B first, chained after the extra pass on Big (SM198) ends; Option A only after a screen pass and the user's go.

## 7. Doubts

- **Unconverged screen.** Option B models end near 0.287 on Logic's scale; the writer may help more (or less) at convergence. Logic's numbers (matched 5k -0.15% to -0.24%, converged vs release -0.215%) suggest the effect is similar in size.
- **Hard labels in Option B.** Logic's 5k factorial used hard labels too; the teacher enters only in Option A.
- **Memory at 81,920.** The deck:0 write lengthens the deck scans; a cap of 40,960 for all arms (keeping them matched) is the fallback, decided by the smoke.
- **T24 with a deck:0 write.** The shipped Tiny state format codes card and note rows; the deck state's format at T24 must be checked in the scorer before the first ticket (if the deck state is float there, the write needs no codec change).
- **Seeds.** Logic's two seeds differ by 0.085%, which is why Option B uses two seeds for the decisive pair.
