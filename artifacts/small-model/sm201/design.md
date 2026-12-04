# Grade order in training for the next-family two-head models (SM201): design

Written Fri 2026-12-04 about 09:20, before any GPU ticket and before any score of an arm (only CPU proofs and measurements of the current candidates on 3 short users ran). Branch `sm201` (from `origin/main` `12967d09`), worktree `C:/Users/jonat/workspace/wt/sm201`. Run tree `C:/Users/jonat/workspace/wt/sm201-run`, branch `sm201-run` = the write-back test's run tree (SM195, `7b7a86c7`) + the SM201 edits (`a5d12524`). Track: small model.

## The question

The user (12-04 ~09:00): "+0.14% and +0.03% malus is fine IMO. But Ideally I'd like a 0% broken order". The grade-order sanity test (SM33) cut the broken button order from 19.1% to 0.9% of reviews with a training hinge, at +0.14% curve LogLoss (then over the +0.03% bar, so not adopted). The user now accepts about that curve cost. This test asks: can the next-family two-head models (Small and six-layer Tiny now, Big later) be trained so that the four buttons' intervals are ordered (Again <= Hard <= Good <= Easy) on (nearly) every review, within that budget?

## Background, verified

- **Monotone in time.** The curve head of the Small and Tiny models is a positive mixture of power curves, R(t) = sum_i w_i (1 + t / S_i)^(-d_i) with softmax w (`expertium/model/variant_model.py` `gru_forgetting_curve`, line 321 in `wt/sm189-run`), so it decreases in t by construction. These models have no "ahead" residual (`no_ahead_residual` is forced by the GRU head). Big (fork architecture) uses the 64-point basis mixture (`srs_model.forgetting_curve`, also positive weights, also decreasing) plus an "ahead" residual that is not monotone; the fork ignores it (`rslib/src/rwkv/engine.rs` test `predict_curve_ignores_ahead_logits_and_is_monotonic`, line 12381; `predict_curve` line 6542 adds only a constant 1e-5 to the logit).
- **Grade order in the app.** The fork computes each button from its own what-if row (`answer_heads`, `simulated_answer_input`: the review input with the ease replaced, `is_query = false`, nothing committed) and, when `rwkv_review_enforce_grade_order` is on (default `true`, `rslib/src/deckconfig/mod.rs` line 52), pools the four margins R_g(t) - target with PAVA at every point of its interval search grid (`unrounded_intervals_for_answer_curves`, `crossings_on_grid`, `pava_non_decreasing`, lines 6344-6508). So the shown buttons are always ordered; the cost of a broken model is that a pooled button shows a blend of two grades' curves, not its own.
- **Grade-order sanity (SM33)**, branch `sm33`, worktree `wt/sm33`, write-up `artifacts/small-model/sm33/README.md`, decision `sm33-decision.md`, handoff `HANDOFF.md`, penalty code commit `e7d483c2` (branch `sm33p`), measurement `scripts/sm33_grade_order.py`. Hinge `"grade_order": {"weight": 0.1, "density": 0.04, "horizons_days": [1, 3, 7, 15, 30, 60, 120, 240, 480, 960, 1920, 3650]}`: four probe rows (rating 1..4, skip, no label, `label_elapsed_days = -g`) before 4% of the reviews; `grade_order_penalty` = weight x mean relu(logit R_g(t) - logit R_{g+1}(t)). Trained as a quarter-epoch cool-down of the leak-free small model (SM72s) against the same cool-down without it. Result on 722 users: displayed order broken before pooling 19.08% -> 0.94%; pooling changes Good 10.52% -> 0.29%; raw (unrounded) broken 27.50% -> 6.27%; instant +0.00%; curve +0.14% [+0.10, +0.19]. Recomputed here from SM33's per-user files: the share where pooling changes ANY button's displayed days is 19.08% -> 0.94% (equal to the displayed-broken share).
- The hinge code is already in every run tree (`grade_order_penalty`, `gpu_r01_samples.add_grade_probes` / `fix_leading_shift`), but only on the R01 columnar trainer path. The next-family pass (the extra-pass screen (SM197)) runs `scripts/sm195_train.py`, which builds samples on the pandas `create_sample` path with the show-time (e2s-query) inputs, so the probe rows had to be ported (below).
- **Current candidates (references).** Small two-head with session inputs + one extra pass (SM185, SM195 `th-ctl`, `wt/sm195/work/sm195-train/sm195-th-ctl/master.pth`, sha `73eebab2`); six-layer Tiny two-head with session inputs + one extra pass (SM183, SM197 `tth-ctl`, `wt/sm197/work/sm197-train/sm197-tth-ctl/master.pth`, sha `aac37db7`); Big two-head with session inputs (SM187), no extra pass (the Big extra pass (SM198) was NO GO: curve +0.07%).
- **How broken are they?** Measured here on the CPU (3 short users of the 732 set, 400 probes each, Small two-head + pass (SM195 th-ctl)): the displayed order without pooling is broken on 73%, 62% and 37% of the probed reviews; SM33's files give 69%, 59% and 34% for the released Small on the same users, so the next-family models are about as broken as the model SM33 started from (these short users are far above the 19% review-weighted average).
- **Instant-Only models** have no curve head that the fork uses for intervals; they are not concerned.

## Target and the arm choice

Exactly 0% shown-broken is only guaranteed by construction, and the app already has that construction: the pooling is on by default, so the SHOWN order is ordered on 100% of reviews today. What the user can still see is the distortion: a pooled button shows a blend instead of its own curve. So the target is "the pooling changes nothing", i.e. the share of reviews where the pooling changes any displayed interval goes to (nearly) 0 while the shown order stays 0% broken by construction.

- **(a) Hinge, strong.** Pushes the raw model toward order; the app's pooling stays as the guarantee. SM33 showed the mechanism works (19% -> 0.9%) for +0.14% curve. To go further: more horizons (SM33 had none below 1 day although the median Again interval is 0.011 days and Good is below 1 day on 30% of reviews, and none above 3,650 days although the maximum is 36,500), a stronger weight, a small logit margin (with no margin the optimum sits on the boundary and held-out reviews fall just across it), and twice the probe density. Cost: the extra pass itself plus about 20% (probe rows): Tiny about 55 min, Small about 80 min of training per arm.
- **(b) Structural (the pooling inside training).** The loss would see the pooled curves the app shows. Raw output + pooling is ordered by construction, but that is already true of the app today; (b) alone gives the model no reason to stop breaking order (inside a pooled block every member gets the same gradient, so a break costs nothing), so it does not reduce the distortion, the quantity that is not yet 0. To train under the projection on every labelled review, every review needs its four probe rows: about 5x the rows of the pass (Tiny about 4 h, Small about 6 h, Big about 15 h per pass). On a sampled share (the hinge's density) it changes the loss of a few percent of reviews only.
- **(c) Both.** With the hinge on, the pooling inside training differs from the raw curve only on the residual breaks (about 1% at SM33's strength, less here), so it changes the loss on well under 0.1% of the reviews for the same 5x cost, or for nothing at the hinge's density.

**Choice: (a), with the app's pooling (already the default) as the by-construction guarantee.** It is the only arm that reduces the distortion (the pooling change), it costs about 1.2x one extra pass, and it leaves the fork unchanged. (b) and (c) are not run: (b) does not address the distortion, and (c) costs 5x for a change on a negligible share of the loss. If (a) at its strongest setting leaves a residual above the near-zero bar, the next step would be a structural change of the head itself (one shared trunk row with four ordered grade outputs, e.g. Easy = Good + softplus), which is a new architecture and a fork change, not this test.

## Arms

Both arms are the extra-pass recipe of the current candidates, unchanged (the write-back test's trainer `sm195_train.py --arm ctl --loss both`, the extra-pass screen's settings: 5,000 gate users in `random.Random(2025)` order, phase A 500 users with the trunk frozen, phase B 5,000 users, AdamW, BF16 compute copy, seed 2025, show-time + neighbour + session inputs, Tiny at most 81,920 reviews per user, Small at most 40,960), from the same starting checkpoints as the references (Tiny: SM183 `sm183-th-ses-p2`, sha `39e59bb3`; Small: SM185 `sm185-th-ses-p2`, sha `9504350c`), plus `--grade-order` (`arms.json`):

| arm | weight | logit margin | probe density | horizons |
|---|---|---|---|---|
| g1 | 0.3 | 0 | 8% of committed rows | 20: 5 min, 10 min, 1 h, 4 h, 12 h, 1, 2, 4, 7, 15, 30, 60, 120, 240, 480, 960, 1,920, 3,650, 7,300, 36,500 days |
| g2 | 1.0 | 0.02 | 8% | the same 20 |

So each arm replaces the current extra-pass checkpoint: the same pass, with the hinge. The comparison arm vs reference isolates the hinge (same start, recipe, users, seed; the probe rows also shift the dropout masks and the per-user batch shapes, so the arm at weight 0 would not be bitwise the reference: disclosed, as SM33).

**Order of work and the tuning.** Tiny runs both arms (cheap: about 55 min each). On the 732 set at REF the selection rule picks one arm for Small (`sm201_report.py select`, pre-registered): an arm is *eligible* when its costs are within budget (below); if both are eligible, the one with the lower pooling-change share, unless the two differ by less than 0.05% (absolute), then the one with the lower curve change; if one is eligible, that one; if none, the one with the lower curve change (Small is still run so its cost is known; the verdicts will say NO GO (cost)). The selected Tiny arm is then scored and measured on the other sets; Small runs the selected arm only.

## Metrics (pre-registered)

**Break rate** (`scripts/sm201_measure.py`, computed as the fork does). Per held-out user, 2,000 committed reviews drawn with `numpy.random.default_rng(33_000 + user)` (SM33's draw; all reviews of shorter users) get four what-if probe rows (`scripts/sm201_probes.py`: the review row with the rating replaced, skip, no label) in the scorer's full-history pass (`small_model_heldout.py` with `SM201_GRADE_PROBES=2000`, show-time + neighbour + session inputs, the same weights and state format as the scored rows). For each probed review the four grade curves give the fork's intervals at **desired retention 0.90 and max interval 36,500 days** (the app's defaults), on the fork's search grid (15 sub-day points, days 1-30, 45 x 1.5^k, max), with the crossing refined in the bracket, then ceil + clamp to 1..36,500 days, both WITHOUT the pooling (each grade its own crossing, `enforce_grade_order = false`) and WITH it (the default). Shares, review-weighted over users (weight = the user's review count):

- **primary: "pooling changes a button"** = the share of reviews where any of the four displayed intervals differs with and without the pooling (the distortion the user sees);
- **shown broken** = displayed intervals WITH the pooling not ordered: must be exactly 0 (sanity of the construction);
- report: displayed order broken without pooling (SM33's "any pair" measure), Good changed by the pooling (SM33's), raw (unrounded) broken, the same at 0.80 and 0.95, and the curve order at every one of the 61 grid times from 1 s to 36,500 days (the share of reviews with R_g(t) > R_{g+1}(t) for some adjacent pair at some grid time, and the worst grid time): most of those times are not training horizons.

**Costs.** Curve and instant LogLoss of the arm against the current candidate (reference), per head: % = 100 x (sum over users of LogLoss x reviews of the arm / the same of the reference - 1), benchmark rows of the scorer (`--inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets ...`, `SM179_INPUTS=session`), paired user bootstrap 2,000 draws (`default_rng(0)`), 95% CI; rule users = a finite row for both models on both heads and equal benchmark sizes. Reference rows are the committed rows of the write-back test (SM195, `th-ctl`) and the extra-pass screen (SM197, `tth-ctl`).

**Sets and formats.** The 732 set (`eval-users-732-fit.json`, 723 users) at REF `w8+s8hx8` and at the shipped format (Small F6 `w8+lr2.16.4q6x8`, Tiny T24 `w8+lr2.16.4q8x8`); the 765 decisive users (`users-decisive.json`, sha `3edad607`, 761 scored before) at REF. Break rates are measured on the same three set/format pairs, for the arm and for the reference.

## Rule (pre-registered; `sm201_report.py`)

- **Cost within budget** on a set/format: curve change <= **+0.15%** with CI upper bound <= +0.25% (the user accepts about +0.14%; SM33's accepted result was +0.14% [+0.10, +0.19]), and instant CI upper bound <= **+0.05%**.
- **Verdict per model** (Tiny = the selected Tiny arm; Small = its arm), over the three set/format pairs:
  - **GO (near zero)**: costs within budget everywhere, and the pooling changes a button on **<= 0.10%** of reviews everywhere;
  - **GO (SM33 level)**: costs within budget, pooling change <= 1.0% everywhere (at least SM33's 0.94%, which the user accepted at +0.14%);
  - **NO GO (cost)**: a cost over budget anywhere; **NO GO (order)**: costs fine, pooling change above 1.0% somewhere;
  - **BUG**: the shown order (with the pooling) is broken on any review;
  - **PENDING** (exit 2): fewer than 720 rule users or measured users on the 732 set, 743 on the decisive users, or a non-finite row.
- The non-selected Tiny arm is reported as a tuning arm (732 set at REF only).
- Report only: the arm-minus-reference change of the pooling-change share with a paired user bootstrap CI and users better / worse; training reviews/s, minutes, peak memory, the logged penalty; GPU minutes per ticket.

## Machinery

Run tree `wt/sm201-run` (new; the trees used by running jobs are not touched): SM195's run tree `7b7a86c7` + all opt-in edits (absent = the code before, bit for bit):

- `scripts/sm195_train.py --grade-order JSON` (`--loss both --arm ctl` only): the worker adds the probe rows inside the show-time query patch and applies `fix_leading_shift`; the compute copy's loss gets SM33's hinge (`grade_order_weight`, `grade_order_horizons`, `grade_order_margin`); the log lines carry the mean penalty.
- `scripts/sm201_probes.py`: the probe rows on the pandas path, inserted AFTER the show-time rewrite of the query rows (that rewrite indexes update rows by review_th and must not see the copies); probe-row layout check.
- `expertium/model/variant_model.py`: optional logit margin in `grade_order_penalty` (0.0 = SM33's formula).
- `scripts/small_model_heldout.py`: measure mode `SM201_GRADE_PROBES` / `SM201_GRADE_OUT` (probe rows per user, head outputs captured on expertium GRU-head models, curve parameters saved per user; one lane, e2s-query only).
- `scripts/sm201_measure.py`: the fork's interval logic (vectorised port of SM33's code, extended to the unpooled path), rates; `compute` runs the interval math on the CPU beside later GPU tickets.

## Proofs (CPU, `sm201_check.py` -> `check-cpu-sm201.json`; all PASS before launch)

- **K0** run-tree identity: the only changes vs `7b7a86c7` are the five SM201 files.
- **K1** hinge off = the stock recipe bit for bit: `sm195_train.py` of `wt/sm195-run` vs `wt/sm201-run` without `--grade-order`, Small and Tiny two-head bases, `--loss both`, 2 users x 600 reviews, both phases: every saved tensor equal (K1a); with weight 0 and density 0 the same (K1b); with arm g2 on: runs, losses and penalties finite, penalty > 0, the master changes (K1c).
- **K2** probe rows, leak-free (eval, scorer path, user 2388, 400 probes, both references): every non-probe row's outputs equal the plain batch's (max 6.2e-6), so nothing flows from a probe into another row; probe rows have has_label 0 (never in a loss or metric); their inputs equal the real row's except the four rating one-hot columns; non-probe labels and inputs equal; the probe with the real rating = the real row (max 2.6e-6: the probes are the fork's what-if rows); `fix_leading_shift` is a no-op on the plain batch; the eval loss with probes = without (relative 1.1e-7).
- **K3** the penalty = a float64 NumPy recompute (relative 2.8e-6) at margins 0 and 0.02; margin 0 is SM33's formula; tied curves give exactly 0 with zero gradient.
- **K4** scorer: unset = the stock scorer bit for bit (2 users, REF, CPU); measure mode on: rows within 3.3e-7 of the plain rows, an npz per user, the shown order never broken.
- **K5** interval math vs a scalar float32 port of the Rust code (600 probed reviews, pooled and unpooled): unrounded within max(2 s, 2e-5 relative) on 99.9% of buttons; displayed days equal on 99.875% (unpooled: 3 of 2,400 buttons) and 100% (pooled); the only displayed mismatches are roots within 3e-6 (relative) of a whole day, inside the fork's own search tolerance (max(1 s, 1e-6 relative), returned at the upper end); broken and pooling-changed flags equal on 100%. The fork's constant +1e-5 logit shift in `predict_curve` is left out (about 1e-6 in R).

## GPU smoke (first ticket, `sm201_gpu_check.py` -> `gpu/check-gpu-sm201.json`)

- **S1** training with arm g2's hinge on the longest gate user (6810), phase A + B, cap 0.8: Tiny at 81,920 reviews, Small at 40,960 (the references' caps; no fallback); exit 0, finite losses and penalties, peak <= 10,400 MiB.
- **S2** the run tree's scorer (measure mode off) reproduces the references' committed rows on 3 users of the 732 set within 1.5e-6: Small th-ctl at REF and F6, Tiny tth-ctl at REF and T24.
- **S3** measure mode on the same users (Small th-ctl, REF + F6, 2,000 probes): rows within 2e-6 of S2's (amended 12-04: 2e-5 at REF, 2e-4 at F6, see below), an npz per user and label, the shown order never broken.

**Smoke tolerance amended 12-04.** The first smoke (12-04 19:43) stopped on S3 only: measure mode's rows were 4.0e-6 (REF) and 4.3e-5 (F6) from the plain rows, over the 2e-6 tolerance. Diagnosis (`sm201_s3_floor.py` -> `gpu/s3-floor.json`, one 37 s GPU ticket, Small th-ctl, the same 3 users, labels w8 / REF / F6): this is GPU numeric noise from changed kernel shapes, not a leak. (1) The plain scorer with only prepare's padding factor changed (0.3 and 3.0: the same rows grouped into other kernel shapes, nothing inserted) moves the rows by up to 5e-6 at REF and 3.1e-5 at F6, the same size as measure mode. (2) With float states (w8, no state code) measure mode changes the rows by exactly 0.0 and every labelled prediction by at most 4.2e-7, equal to the shape-change floor (4.2e-7): no probe row writes a state or feeds another row. (3) At REF and F6 the moved predictions are spread evenly: the share moved by more than 1e-6 or 1e-4 is the same on the probed reviews as on the others, and the same as under the padding change (F6, the heaviest user 1712: 40-46% of predictions moved by more than 1e-4 under either change). The state codes amplify float differences of a few 1e-7 into code flips, more at the coarser format (int6 low-rank F6 more than int8 REF). The code agrees: the scoring WKV (`state_vq.score_wkv`, `state_lowrank.lowrank_loop`) writes and counts states only on non-skipped rows, and probe rows are skipped. The tolerance is now about 4-6x the measured floor per format: **2e-5 at REF, 2e-4 at F6**. A second smoke bug was fixed at the same time: S3 compared the sorted user list with the unsorted `USERS` ([2388, 4676, 1712]), so it could never pass; it now compares sorted to sorted. Measure mode's rows are not used in the read-out: costs (LogLoss) come from plain scoring (`gpu/sm201-rows-*.jsonl`) and the committed reference rows; measure mode only gives the order rates (npz files).

## Queue, budget, ETA

`launch-sm201-gpu.sh`, detached (WMI hidden). It waits for `SM200 DONE` / `SM200 STOP` (new lines of `wt/sm200/artifacts/small-model/sm200/gpu/launch-sm200-gpu.log`, polling every 5 min), then runs one queue ticket per step (owner `sm201`, cap 0.8, scorer retry passes at 0.92 for memory only). Before every ticket: the STOP file `gpu/STOP`, the quiet windows (`sm135_block.py`), and the budget (used + expected <= 840 GPU minutes, the 14 h hard stop). Log lines `SM201 DONE` / `SM201 STOP`.

| step | expected (min) |
|---|---|
| GPU smoke | 25 |
| Tiny reference order: 732 REF + T24, decisive REF | 60 |
| Tiny arm g1: train (45 min x 1.2 for the probe rows), 732 REF score, 732 REF order | 100 |
| Tiny arm g2: the same | 100 |
| selection (CPU) | - |
| Tiny selected arm: decisive REF score, 732 T24 score, 732 T24 order, decisive order | 87 |
| Small reference order: 732 REF + F6, decisive REF | 65 |
| Small selected arm: train (68 min x 1.2), 732 REF + F6 score, decisive score, 732 REF + F6 order, decisive order | 215 |
| **total** | **about 650 min expected (upper), about 9-10 h likely** |

SM200 is expected to end about 19:00-21:00 Fri 12-04, so `SM201 DONE` about 05:00-08:00 Sat 12-05.

**Big is not queued.** Big two-head (SM187) needs (1) a port of the penalty to the fork architecture's 64-point basis curve (`grade_order_penalty` raises "grade_order needs the GRU curve head"; the basis curve is `forgetting_curve(w, t)`, without the ahead residual, as the fork) and of the measure capture to the `fork::` scorer path; (2) a hinge pass through Big's own pipeline (`sm72_big_epoch.py` -> `gpu_r01_training.run_case`, the state-carry sample path where the probes already exist): about 3.2 h of training (the Big extra pass (SM198) took about 2.8 h, + 15% rows) + about 1.6 h of scoring + about 2 h of order measures = **about 7 GPU hours**, so 16-17 h with Small and Tiny, over the 14 h budget. A plain extra pass on Big already costs +0.07% curve (SM198), so a Big hinge pass is likely over the +0.15% budget unless it is shorter or at a lower learning rate; it should be designed after Small and Tiny show the hinge's cost on the next-family recipe.

## Release implication

If a model passes, its two-head next-family checkpoint changes (the hinge-pass master replaces the extra-pass master). The answer-time heads (SM200) are trained on a frozen trunk and checked bitwise against it, so the heads of the changed two-head models must be retrained: SM200's measured tickets for six-layer Tiny two-head were 78 GPU min (smoke 1, head training 38, grade check 1, time scoring 13, SM120 scoring 14, dump 12); Small two-head is about 1.3-1.5x, about 110 min; **about 3.2 GPU hours for both**, plus their recalibration (CPU) and the fork packaging (time-head files, parity fixtures) and the RC's two-head packages (int8 cards, Small F6 / Tiny T24 state formats, parity vectors) for those two models. The Instant-Only heads and models are unaffected (their trunks do not change); Big two-head is unaffected until a Big arm is run.

## Report only: grade order of the instant head

Not cheap, not measured. The instant head predicts at query rows (the moment the card is shown, before any answer); its output on a probe row (an answer row) is untrained. Its "recall after answering g" would need, per grade, the probe committed and a later query row at the card's next review time: four extra full-history passes per user with one review's answer changed, i.e. a separate replay per probed review. A cheaper proxy is not meaningful.

## Doubts

- Two hinge strengths on Tiny only; Small inherits the selection. A Tiny/Small difference in cost is possible.
- The margin (g2) can force strictly separated curves where two grades are truly equivalent (Hard vs Good for some users); the curve cost decides.
- Probe rows copy the real row's answer duration; the fork's what-if uses the input it has at show time. SM33 made the same choice; the leak-free proof (K2) shows no information flows from a probe into any other row, and the probes are never in a loss or a metric.
- One seed per arm.
