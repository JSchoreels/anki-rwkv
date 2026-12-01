# Five-layer Tiny with write-back (SM190): design

Written Tue 2026-12-01 about 23:40, before any GPU ticket (only the CPU proofs ran first). Branch `sm190` (from `origin/main`, `02ae4458`), worktree `C:/Users/jonat/workspace/wt/sm190`. Run tree `C:/Users/jonat/workspace/wt/sm190-run`, branch `sm190-run` = `9ed021a8`: the run tree of the top-down write-back screen (SM189, `37b5561b`) plus one commit that gives the trainer `--arch` and `--drop` (a layer cut from a six-layer checkpoint; the defaults are SM189's path, proven unchanged). The scorer, the writer code and the kernels are SM189's byte for byte (`git diff 37b5561b 9ed021a8` = `scripts/sm189_train.py` only). Track: small model. The user's standing request (11-27) is to keep exploring features that improve LogLoss or shrink the models; this one shrinks Tiny.

**Credit.** The top-down write-back was suggested by Logic (Anki RWKV Discord), who also proposed dropping the last layer step once the writers are in (Discord; not in their published log). The writer code is SM189's port of `Logiquo/anki-rwkv@e3ea08ff`.

## Question

The top-down write-back screen (SM189) was a GO: on the six-layer Tiny Instant-Only with session inputs (SM183), two small writers that write the upper layers' context back into the card:0 and note:0 states after each answer lowered the instant LogLoss by 0.090% [-0.103, -0.080] on the 732 set (REF format), by 0.079% on the 757 decisive users and by 0.058% at the shipped Tiny state format T24, against a matched control trained with the same recipe. The writers read the residual stream after user:0, which is the fifth of six layer steps, so the sixth step (deck:1) does not feed them. Question: **with the writers in, can the six-layer Tiny drop its last layer step (deck:1) and still be at least as accurate as today's six-layer Tiny?**

The five-layer Tiny is `w64-c1-d1p1u1`: layer steps card:0, deck:0, note:0, preset:0, user:0. deck:1 is the six-layer model's last step; its channel mixer is already stripped, so it is one time-mixer residual branch, and removing it is "drop a whole residual branch" (proof C2). The writers already read after user:0, which becomes the top layer, so the write-back code is used as it is (`SM189_SOURCE` default `user_id:0`; proof C3).

## Cost (what changes)

| model | trunk parameters | writer parameters | total | weight multiply-adds per query + update pair (about) |
|---|---|---|---|---|
| six-layer, no writers (today's Tiny, session base (SM183)) | 185,825 | 0 | 185,825 | 355,100 |
| six-layer + writers (SM189) | 185,825 | 85,136 | 270,961 | 439,100 |
| **five-layer + writers (SM190)** | **166,100** | 85,136 | **251,236** | **401,700** |
| five-layer, no writers (SM190 second model) | 166,100 | 0 | 166,100 | 317,700 |

(Release base (SM130): 185,057 / 165,332 trunk parameters. Multiply-adds from SM189's design: 177,555 per trunk row, deck:1 about 18,700 of them on every pass, writers +83,968 on the update row only.) Removing deck:1 saves 19,725 parameters (10.7% of the trunk), about 10.5% of the trunk's multiply-adds on every pass and one deck:1 state per deck (a 4 x 16 x 16 WKV matrix plus shift vectors); the per-card and per-note state is unchanged (+0 B). Read plainly: **the five-layer model with writers is 7.3% smaller and about 8.5% cheaper per review than SM189's six-layer package with writers, but still 35% larger and about 13% more compute per review than today's six-layer Tiny without writers.** So it only makes sense as the way to ship the write-back; the second model (five-layer without writers) answers whether the cut alone is free, which would be the cheapest Tiny of all.

## Arms

| arm | base (cut to five layers) | models trained here | compared with (reused, SM189) |
|---|---|---|---|
| **B (decides)** | six-layer Tiny Instant-Only with session inputs (SM183) `sm183-io-ses-p2` (sha256 8756f467...), deck:1 dropped | `sm190-b5-wb` (writers), then `sm190-b5-ctl` (no writers) | `b-ctl` six-layer control, `b-wb` six-layer + writers |
| A (release, budget permitting) | six-layer Tiny Instant-Only (SM130) `sm130-io-dec2ep32k-p2` (sha256 23f03728...), deck:1 dropped | `sm190-a5-wb`, then `sm190-a5-ctl` | `a-ctl`, `a-wb` |

Arm B is the primary arm because session inputs are in the next family's recipe. The five-layer model with writers runs first; the five-layer model without writers second (it costs about 1.5 GPU hours and tells whether the writers are what makes the cut affordable). Arm A starts only if arm B used at most 330 GPU minutes (a5-ctl only if at most 480), so the total stays near 8.5 hours.

**Start point.** The five-layer model is the trained six-layer checkpoint with the 30 tensors of `rwkv_modules.1.blocks.1.*` (19,725 values) left out and every other tensor copied bit for bit; the writers start from Logic's init (fresh), exactly as in SM189. The cut is not free at step 0 (largest instant-logit change on a 1,200-review user: 2.15 on the session base, 1.73 on the release), so the recipe's continued training (phase B trains the trunk on 5,000 users) must recover what deck:1 did. This is the same situation as SM189's write-back arm, whose writers also start from a non-zero init.

## Recipe

SM189's recipe unchanged (Logic's EXP-010 recipe, `scripts/sm189_train.py`): the 5,000 gate training users, phase A (500 users, trunk frozen: writers 1.5e-3, head 2.5e-4) and phase B (5,000 users: trunk 1.4e-4, writers 0.75e-3, head 1.875e-4, cosine to 0), AdamW, one step per 2 users, BF16 compute copy of an FP32 master, Picard K = 3 with the unrolled gradient over the last two passes, each user's first **81,920** reviews (SM189's cap after 163,840 ran out of memory), 6 loader workers, GPU cap 0.8, seed 2025. The only new arguments are `--arch w64-c1-d1p1u1 --drop rwkv_modules.1.blocks.1.`. Recipe hash (all recipe arguments, `sm190_report.py`): `7d4de840d380ce7e`, the same for SM189's four trainings and required for SM190's.

## Reuse of SM189's rows (no retraining of the six-layer models)

SM189's six-layer control and write-back models (both bases) were trained with this recipe on these users and scored with this scorer on these sets and formats, so their rows are reused read-only from `wt/sm189/artifacts/small-model/sm189/gpu/sm189-rows-{732,decisive}.jsonl` (dumps from `wt/sm189/work/sm189-dump/`). `sm190_report.py verify` (run by the launcher before any ticket, and again in the read-out) checks, and it passed on 12-01 23:35:

- **Scorer code:** the run tree differs from SM189's `37b5561b` only in `scripts/sm189_train.py`; every reused row carries `provenance_commit` `37b5561b...` and `provenance_dirty` false; every SM190 row must carry the SM190 run-tree commit.
- **Users:** the same 732-set file (`wt/sm72s/.../eval-users-732-fit.json`, same path in both launchers) and the decisive users file with the same sha256 (`3edad607...`, copied from SM189). Reused rows: 723 / 720 users on the 732 set (control / writers), 761 / 757 on the decisive users.
- **Scorer settings:** identical flag strings in both launchers (`--inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets 0,1,3,5,9,16,32,128,300,1000`, formats `w8+s8hx8` and `w8+lr2.16.4q8x8`, Picard K = 3 for writers, GPU cap 0.8 then 0.92 retries); per row the arch, inputs, deleted-card mode and checkpoint path are checked; the comparison only counts a user when both rows have the same benchmark size.
- **Recipe and checkpoints:** each SM189 training's `result.json` is status complete at commit `37b5561b`, not dirty, with the recipe hash above, the expected base sha256 and inputs, and its `master.pth` sha256 equals the recorded one (writers file present for the writer arms).
- **Selftest:** the report's statistic on SM189's own rows gives b-wb vs b-ctl = -0.090% [-0.103, -0.080] (732 REF), -0.079% [-0.090, -0.069] (decisive), -0.058% [-0.066, -0.052] (T24), as SM189 reported.

## Evaluation

Our scorer (`scripts/small_model_heldout.py` of the run tree, one ticket per model and set; writers through `SM189_WRITERS`, K = 3), show-time inputs as above, `--time-limit 9000`, retry passes for memory only.

- **Sets:** the 732 set (723 users) and the 765 decisive users (as SM189; neither shares a user with any Tiny training tier).
- **Formats:** REF (`w8+s8hx8`, int8 weights, int8 state rows with float16 scales) on both sets; T24 (`w8+lr2.16.4q8x8`, the shipped Tiny state format) on the 732 set. REF scorings dump every prediction (`--dump-scope all`) for the report-only bins.
- **Report only:** instant LogLoss for cards with 128+ earlier answers; by gap bins (answers of the user since the card's previous answer: 1-15, 16-63, 64-511, 512-4095, 4096+) and within-user AUC for five-layer + writers vs the six-layer control (both sets) and vs six-layer + writers (732 set); training reviews/s, minutes and peak memory; GPU minutes.

## Rules (pre-registered; `sm190_report.py`)

Statistic as SM189 and SM183: % = 100 x (sum over users of LogLoss x reviews of the arm / the same of the comparison model - 1), instant head, paired user bootstrap, 2,000 draws, numpy `default_rng(0)`, 95% CI, on the rule users (a finite row for both and equal benchmark sizes).

**Primary comparison:** five-layer + writers (b5-wb) vs the six-layer control without writers (b-ctl, SM189), on three read-outs: 732 set REF, decisive users REF, 732 set T24.

- **GO** if the CI upper bound of the instant change is **at most +0.05%** on all three read-outs: the five-layer model with writers is at least as accurate as today's six-layer Tiny (within the minimum effect size of 0.05%), so the write-back can ship on the five-layer model, 7.3% smaller and about 8.5% cheaper per review than SM189's six-layer package. Written **GO (gain kept)** if, in addition, all three pass SM189's own improvement rule (change at most -0.05% with the CI upper bound below 0), i.e. the five-layer model with writers still beats today's six-layer.
- **PARTIAL (not kept at T24):** the bound holds on both REF read-outs but not at T24 (the main session decides).
- **NO GO** otherwise.
- **PENDING** (exit 2): fewer than 720 rule users on the 732 set or 743 on the decisive users, a non-finite row, a missing scoring, or a failed reuse check.

**Also reported (same statistic, not part of the verdict):**

- five-layer + writers vs six-layer + writers (b5-wb vs b-wb): the accuracy price of the cut when the writers are in (what the main session weighs against the 7.3% / 8.5% saving when choosing between the two write-back packages);
- five-layer without writers vs the six-layer control (b5-ctl vs b-ctl): flagged **"five-layer without writers enough"** if it passes the same GO bound on all three read-outs; then the cheapest choice is the five-layer Tiny without writers (10.7% fewer parameters than today, no writers at all), and the writers would be judged separately on top of it;
- five-layer + writers vs five-layer without writers (b5-wb vs b5-ctl): the writers' gain on the five-layer model (compare with SM189's -0.090% on six layers);
- arm A on the 732 set (REF and T24): a5-wb vs a-ctl ("non-inferior" by the GO bound or "worse"), a5-wb vs a-wb, a5-ctl vs a-ctl.

**How this rule relates to the user's budgets.**

- *Tiny budget (user, 11-18):* Tiny may cost up to +1% LogLoss vs the matching Small model (CI upper bound, each head). The six-layer Tiny Instant-Only (SM130) at int8 was +0.564% (upper +0.607%) vs the Small Instant-Only, so about 0.4% of room was left; the session inputs and now the write-back moved Tiny closer to Small, not further.
- *Compression budget vs Big (user, 11-23):* for Small and Tiny state formats the total loss vs the matching Big model at int8 counts: Tiny at most +1% (CI upper). At 11-23 the Tiny two-head was about +0.8% vs Big, so about 0.2% of room under that reading.
- *Pruning bar (10-29):* +0.5% curve / +0.4% instant vs Big, for the old smaller-model track; for Tiny it was replaced by the +1% vs Small budget (11-18), so it does not apply here.
- *This rule is much stricter than either budget:* it lets the cut cost at most 0.05% (CI upper) relative to today's six-layer Tiny, instead of spending the 0.2% to 0.4% of remaining room. Reason: the saving is modest (19,725 parameters, about 10% of the trunk's compute) and the remaining room is better kept for the state formats (T24 already costs about 0.09% to 0.12% on Tiny in SM189's rows; int4 tiers would cost more). A NO GO by this rule therefore does not mean the five-layer model is outside the user's Tiny budget; the report states the CI upper bound so the main session can still judge it against the budget if the user wants a smaller Tiny at a known price.

## Proofs

CPU (`sm190_check.py cpu` -> `check-cpu-sm190.json`, run on the run tree `9ed021a8`; see that file for the numbers):

- **C0 run tree:** the only file changed since SM189's `37b5561b` is `scripts/sm189_train.py`; the tree is clean.
- **C1 cut, both bases:** the removed tensors are exactly the 30 tensors of `rwkv_modules.1.blocks.1.*` (19,725 values), every kept tensor is bitwise the base's, the five-layer model loads strictly (166,100 / 165,332 parameters); layer steps = the six-layer's minus deck:1, same order (deck:1 is the last step); deck:1's channel mixer is stripped and its output projection has no bias; with the default arguments the trainer's loader returns the base unchanged (SM189's path).
- **C2 five layers = six layers with deck:1 zeroed, bitwise:** with deck:1's time-mixer output projection set to zero, the six-layer model's stock forward, the trainer's control path and the write-back path (K = 3, the same writers) give instant logits bitwise equal to the five-layer model's; every kept parameter's gradient of the instant loss is equal too (control and write-back paths, max difference 0.0). Both bases.
- **C3 writers on five layers:** the writers' source (user:0) is the five-layer model's last step; with the gate forced to zero the write-back path equals the stock forward bitwise; with Logic's init the writes change the logits (max 0.83 / 0.87); causality: perturbing every row after the middle leaves earlier logits unchanged (0.0), perturbing an answer row leaves its own query and everything before unchanged (0.0, five probes).
- **C4 scorer:** the run tree's scorer (CPU, GPU scoring path emulated, session inputs, 2 users of the 732 set): the five-layer cut gives the same rows as the six-layer model with deck:1 zeroed at REF without writers and at REF with writers (difference 0.0), and the writers change the rows (4.0e-4 in LogLoss). T24 cannot run on the CPU (the low-rank labels refuse `--emulate-gpu-path`), so T24 is checked on the GPU (G3); the card:0 and note:0 codec code is SM189's, unchanged, and those layers are identical in both models (C2).
- **C5 trainer smoke:** the trainer cuts the session base to five layers and trains the write-back arm on one user (1,200 reviews, both phases) on the CPU: 166,100 trunk + 85,136 writer parameters, 30 tensors dropped.

GPU smoke (`sm190_gpu_check.py`, first ticket, `gpu/check-gpu-sm190.json`): **G2** five-layer write-back training on the longest gate user (6810) at 81,920 reviews, both phases, cap 0.8, peak memory and reviews/s (a failure stops the launcher: no other cap, so the arms stay matched to SM189); **G3** the scorer on the GPU path, 3 users, session inputs: five-layer cut = six-layer with deck:1 zeroed at REF without and with writers (within 1.5e-6 per user, one rounding unit of the rows) and at T24 with writers (discrete-codec rule: per user 3e-4, mean 1e-4), and the writers change the rows. SM189's long-T kernel check (G1) is not repeated: the kernel code is unchanged and passed on this GPU on 12-01.

## Budget and ETA

| step | GPU (estimate, from SM189's measured minutes) |
|---|---|
| GPU smoke | 10-20 min |
| b5-wb: training (SM189's six-layer writer arm: 91 min) | 80-90 min |
| b5-wb: scoring 732 REF / decisive REF / 732 T24 (SM189: 21 / 26 / 52 min) | 90-100 min |
| b5-ctl: training (SM189 control: 45 min) + scoring (SM189: 11 / 18 / 13 min) | 80-90 min |
| arm A (if arm B used <= 330 min): a5-wb training + 732 REF / T24, then a5-ctl (if <= 480 min) | 160-230 min |
| read-out (CPU, dumps) | 10-15 min |
| **total** | **about 8.5 h (7-10 h); hard stop at 11 h (`BUDGET_TOTAL` 660 minutes)** |

Launch about 23:50 Tue 12-01; arm B read-out (`arm B read-out` log line, no dumps) about 04:30 Wed 12-02; **`SM190 DONE` about 08:30 Wed 12-02 (07:00-10:00)**. Trainings have no snapshots (45-90 min each): a stop or failure restarts that training from scratch; finished trainings and scored users are kept on resume. Memory: GPU cap 0.8 (SM189's writer trainings peaked at 9.98 GB of 16.3 GB); CPU loader workers are six spawn processes reading one user each (well under 6 GB each).

## Doubts

- **Recovery from the cut.** Phase A freezes the trunk for 500 users, so only phase B (5,000 users, trunk lr 1.4e-4) can adapt the trunk to the missing deck:1. If the five-layer models are clearly worse, a longer or warmer trunk schedule is the first follow-up, not a verdict on the architecture.
- **Matched by recipe, not by step count from the same start.** The five-layer and six-layer models start from the same trained checkpoint and run the same recipe; the five-layer models simply begin further from their optimum. That is the honest comparison for "can we ship five layers", and it is what Logic's suggestion asks.
- **T24.** As in SM189, the write's direction is added to the low-rank basis and the shipped rank rule `min(answers, tier)` is kept.
- **Not the release recipe.** Like SM189, these are continued trainings with AdamW and no replay teacher; folding the cut and the writers into the next family's cool-down is a separate step.
