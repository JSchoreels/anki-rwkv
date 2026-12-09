# Review of GitHub issue #5 ("Non-increasing learned forgetting curves for the 2.76M model", outside contributor)

Date: 2026-12-09. Read-only review: no repo edits, no commits, no GitHub posts, no contributor code run (none attached),
GPU not used. All scripts and outputs are in this folder.

## Bottom line

- **The issue's core observation is correct, and it matters more than the issue says.** For the Big size only, the
  curve we score and publish is not the curve the app uses. The scorer reports the curve with the learned "ahead"
  residual; the fork's `predict_curve` drops that residual. Since the 12-04 measurement on the fork side this is a
  known, open user decision (fork `HANDOFF-next-family.md` open question 4), but it is not in our decision log and our
  published Big curve numbers still score the residual curve.
- **The gap:** the app's Big curve is about +0.24% worse than published on the 732 set and +0.15% on the 765 held-out
  users (both Big two-head models: the shipped show-time big model (SM91s2) and the next-family Big with session
  inputs (SM187)). Small and Tiny have no residual, so for them the scored curve is the shipped curve.
- **The issue's remedy is not the best way to get it back.** By its own numbers, the constrained retrain recovers 56% to
  61% of the gap, so its curve is still worse than our current residual curve. A runtime-only fix (use the residual
  that the fork already computes and caches, schedule on the first crossing, optionally a running minimum from 1 day)
  recovers about all of the gap with no retraining and no GPU time. On a 30-user CPU check, the running minimum from
  1 day keeps the whole gain (-0.111% vs -0.113% for the raw residual curve against the base-only curve).
- **The float32 kink claim did not reproduce** on our model (0 upward kinks in 220,486 real curves) and does not apply
  to the fork's Big runtime, which never takes the logit.
- **Recommendation:** no GPU screen of the issue's recipe now. Instead ask the user for the pending runtime decision
  (apply the residual in the fork, Big only, with a monotone rule) and, either way, publish Big's app-curve LogLoss next
  to the scored one. A constrained head is worth a design look only if a January MIT Big model is planned.

## 1. Which curve is trained, scored and shipped, for each size

What I checked:

- Training code `rwkv/model/srs_model.py` (Big): `ahead_linear` is a real `Linear(512 -> 128)` (lines 146-148,
  zero-initialised at construction, then trained), applied in `head_and_out` (line 168). The base curve
  `forgetting_curve` (174-183) is the 128-curve exponential mixture; `interp` (185-203) interpolates the 128 ahead logits
  **linearly in t** (not ln t) between knots `0.5 + (e^x - 1) e^2.5`. The scored curve is
  `sigmoid(logit(base) + residual)` (296-302).
- Loss split (Big): `AHEAD_SCALE = 0.5` on the residual curve and `AHEAD_RAW_SCALE = 0.5` on the base-only curve
  (srs_model.py 337-340, 358-365). The issue's "50/50 split" is correct.
- Scorer: `p_curve = curve_probs` (srs_model.py 384), i.e. the residual curve. The factory scorer
  (`scripts/small_model_heldout.py` at 3709e917, the tree of the SM187 screen and of the best-rescore table) computes the
  benchmark metrics from `stats.p_curve` (`scripts/heldout_fast_metrics.py` at 3709e917, lines 58 and 66). So every
  published Big "curve LogLoss" (factory rows, best-rescore table, INTEGRATION.md accuracy) scores the residual curve.
  The rows also carry `curve_raw_log_loss` (base-only, over all curve labels), which is how the gap is measured below.
- Fork runtime (`anki` origin/main 4a7997c87, `rslib/src/rwkv/engine.rs`): `curve_head` (about line 4634) computes the
  128 ahead logits and `ReviewCurve` caches them, but `predict_curve` (about line 6957) returns, for the softmax
  mixture, `1e-5 + (1 - 2e-5) * sum w 0.9^(t/s)` in float32 and ignores them; a unit test asserts this
  (`predict_curve_ignores_ahead_logits_and_is_monotonic`, about line 12861). `interval_for_curve` (about 6717) and the
  four-answer intervals call `predict_curve` and take the first crossing on a day grid (`crossings_on_grid`), with PAVA
  for grade order. The Big package's `INTEGRATION.md` section 5 says the same ("The Anki fork schedules with the raw
  forgetting curve `raw` and ignores the ahead residual"), while its test vectors hold the residual curve.
- Small and Tiny two-head (`artifacts/hf-family/repo-new/rwkv-{small,tiny}-two-head/architecture.json` lines 9-12):
  `curve_head: power_mixture`, 3 curves, `ahead_residual: false`; `head_ahead_logits.0`, `ahead_linear`, `w_linear` are
  1x1 dummies (`INTEGRATION.md` line 193: "Unused dummies"); the residual logit is the constant 1e-5. The fork's power
  path returns `sigmoid(logit(raw) + 1e-5)`, the scored formula. The 50/50 loss split exists there too
  (`expertium/model/variant_model.py` 461-493) but both halves are the same curve up to 1e-5, so in effect 100% of
  the curve loss is on the shipped curve. Check: Small Instant-Only (SM113) rows, base-only vs scored +0.000%.

What is true and what is not in the issue: the description of the Big runtime is correct. "Drops `ahead_linear`" is
loose wording: the fork loads and computes it, it just does not use it. The issue does not say that our published
numbers include the residual; they do, and that is the most important point.

**Gap between what we score and what the app uses (Big only)**, from the committed scorer rows (REF w8+s8hx8,
show-time inputs, leak-free, all curve labels; paired user bootstrap 2,000 draws), script `gap.py`, output `gap.json`:

| Model | Set | Users | Scored (with residual) | App (base only) | App vs scored [95% CI] | Users worse in the app |
|---|---|---:|---:|---:|---|---:|
| Shipped show-time big model (SM91s2) | 732 set | 716 | 0.297451 | 0.298169 | +0.241% [+0.159, +0.350] | 507 |
| Big with session inputs (SM187) | 732 set | 716 | 0.297386 | 0.298113 | +0.245% [+0.161, +0.355] | 516 |
| Shipped show-time big model (SM91s2) | 765 held-out | 765 | 0.309249 | 0.309705 | +0.147% [+0.089, +0.207] | 546 |
| Big with session inputs (SM187) | 765 held-out | 765 | 0.309153 | 0.309621 | +0.151% [+0.091, +0.214] | 540 |
| Shipped big model (fork RWKV, pre-show-time) | 732 set | 718 | 0.300076 | 0.300490 | +0.138% [+0.052, +0.252] | 376 |
| Big model (1 leak-free epoch) (SM72) | 732 set | 718 | 0.299375 | 0.299779 | +0.135% [+0.038, +0.267] | 369 |

Benchmark rows (the reviews behind the published numbers), CPU, the 3709e917 scorer unedited except the residual set
to 0 at runtime (`run_curve.py`), shipped show-time big model (SM91s2), 157 of the 732-set users (the stratified
first users, most with at most 40,000 reviews, the largest 92,427; 2,061,365 benchmark reviews; about 1.1 CPU h):
scored 0.317637, app 0.318283, **app vs scored +0.203% [+0.115, +0.313]**; the same users over all curve labels
+0.226% [+0.132, +0.337], so the all-label table stands for the published benchmark metric too (`bench_gap.out`).
Checks: the CPU base-only all-label curve equals the GPU rows' `curve_raw_log_loss` within 7.5e-5, instant
LogLoss unchanged within 1.2e-5. This agrees with the fork agent's 12-04 check (50 users: +0.218% [+0.067, +0.397]).

Consequence: the published Big curve numbers overstate the app by about 0.24% (732 set). Example: the best-rescore
card has the show-time big model (SM91s2) at 0.297709 curve and Small two-head (SM118) at 0.298353, a 0.22% Big lead;
in the app that lead is about gone (fork doc `docs/rwkv-next-family-2026-12-03.MD`: Small vs Big app curve +0.057%
[-0.093, +0.199] for the new models at F6). Big's curve advantage over Small in published tables is mostly the
residual the app does not use.

## 2. Float32 kinks in the base logit

What I checked: 220,486 real curve-head outputs (mixture weights and ahead logits) of the shipped show-time big model
(SM91s2) on the labelled update rows of 30 random 732-set users with at most 15,000 reviews (CPU, fp32 weights, float
state, show-time leak-free inputs; `dump_curves.py`). Formulas evaluated exactly as the training code writes them
(torch float32 `1e-5 + (1 - 2e-5) * torch.sum(w * 0.9 ** (t / s), -1)`, then `log(m / (1 - m))`), the issue's expm1
form, and float64 (`kinks_dense.py`, `kinks.py`, `onem.py`).

- Upward kinks with the current formula: **0** on the 128 knots over all 220,486 rows; 0 on a 2,000-point grid from
  1 s to 1 day and 0 on a 4,000-point grid from 1 s to 100 years (20,000 rows each). At the issue's rate (15,000 in
  30.48M rows, 4.9e-4 per row) about 108 were expected on the knots. Not reproduced.
- The cancellation is real but shows up as plateaus, not rises: base recall does get close to 1 (at 1 s, 1% of rows
  have 1 - m below 1.5e-5), and in a synthetic stress test (all weight on long-scale curves) the current form gives
  1.44M flat steps against 118k with expm1, and 0 rises with either. A fixed-order float32 sum of non-increasing terms
  stays non-increasing, so rises need a reduction order that changes with t (for example some GPU kernels), which I
  could not test (GPU busy). The expm1 form is a sound improvement for an exact projection like the issue's, nothing
  more.
- Fork runtime: the Big path never forms the logit (it returns m in float32), so the cancellation is not in the app.
  Small and Tiny form `ln(raw / (1 - raw))` then apply sigmoid; that round trip is harmless. On the fork's search grid
  (15 sub-day points + every day to 100 years, 3,000 rows) the float32 curve has 0 upward steps; the 90% interval
  differs from float64 for 1 card in 3,000 (a day-boundary rounding of one day, not a kink). No kink changes a
  scheduled interval in practice.

## 3. How big the gain could be for us

- Only Big can gain; Small and Tiny have nothing to recover.
- The ceiling is the gap above: about -0.24% curve LogLoss on the 732 set and -0.15% on the 765 held-out users
  (app vs app), for both the shipped big model (SM91s2) and the next-family Big (SM187). That is 3x to 5x our 0.05%
  bar.
- The residual curve really is non-monotone: on a dense grid (1 s to 100 years, 3,000 rows) 53% of rows rise somewhere
  (largest 0.11 logits) and 1.1% cross 90% more than once (1.3% at 80%). With the residual, the 90% interval changes by
  about -21% / +16% for the 10% tails (median ratio 1.00), so it is a real scheduling change.
- Free runtime options measured on CPU on the 30-user dump (all curve labels, 220,486 rows; `ll.py`), relative to the
  app's base-only curve: residual curve as scored -0.113% [-0.227, -0.009]; **running minimum from 1 day** (monotone
  from 1 day on; close to what the fork's first-crossing search schedules on, since it only adds sub-day points when the
  curve is already below target at 1 day) -0.111% [-0.211, -0.013]; running minimum from 1 s +0.393% (the residual dips
  at very short times, so do not do this); the issue's knot transform applied to our unconstrained model without
  retraining +1.92% (it needs its own training). These 30 users are small ones (at most 15,000 reviews); the
  pool-wide gap is the table in section 1.
- The issue's own numbers imply its retrain is worse than simply using our residual: it recovers 56%-61% of the gap.
  Using our gaps, its candidate would sit about +0.08% (732 set) and +0.05% (765 users) above SM187's residual curve.
  A runtime fix gets about 100% for no GPU time.
- Things in the issue I could not verify or that differ from us: their "matched control" started with `ahead_linear`
  set to zero, whereas the Big with session inputs (SM187) kept the leak-free big model (SM72)'s trained residual
  (`wt/sm187/artifacts/small-model/sm187/design.md` line 25), so their control is not our recipe; one seed; their
  label database differs from ours (they say 30.48M rows on 723 users; our REF benchmark rows are 28.05M on 716 users,
  33.72M curve labels); their claim of "0 violations" is by construction.

## 4. Replication screen design (not launched)

Only Big is concerned. If the user still wants the retrain tested after the runtime decision:

- Arm: the Big with session inputs (SM187) recipe (one labels-only epoch from the widened leak-free big model (SM72),
  users 5000-10000, show-time, `RWKV_DELETED_CARDS=neighbour`, `SM179_INPUTS=session`), with only the curve head
  changed under a flag: expm1 base logit, knot transform `z - cumsum(relu(diff z))` + cummin, ln(t) interpolation,
  `1e-3 * mean(relu(diff z)^2)`, 100% curve loss on the constrained curve. Keep SM72's trained `ahead_linear` (unlike
  the issue) so the arm differs from SM187 by the head only.
- Control: SM187 itself (its recipe was reproduced bit for bit, G0 PASS), scored rows already exist. The comparison that
  decides is the arm's constrained curve against the control's best free app curve (residual curve with the 1-day
  running minimum), not against the base-only curve; a second readout against base-only for information.
- Cost: training about 7 GPU h (SM187's arm took 415.7 GPU min plus an 8-minute recipe check), smoke and CPU checks
  about 0.3 GPU h, scoring the arm on the 732 set and the 765 held-out users about 0.5 GPU h (SM187: 13-16 min per
  set plus retry passes). Total about 8 GPU h. Code: about a day (training flag, scorer rescoring the constrained
  curve, the control's running-minimum curve on CPU from the dumps or a short GPU rescore).
- Go rule: curve CI upper below 0 and at least 0.05% better (a training-recipe change with extra per-answer arithmetic counts
  as costed) against the control's free app curve, on the 732 set and confirmed on the 765 held-out users; instant no
  worse than +0.02% with CI upper at most +0.05%. Expected outcome from the issue's own numbers: no go (about +0.05%
  to +0.08% against the free runtime fix).
- Fork work, for either path: (a) runtime fix only: in `predict_curve`, for `ahead_residual: true` models, add
  `1e-5 + (1 - 2e-5) * lerp(ahead_logits, t)` (linear in t, the training code's knots) to the logit, plus the
  monotone rule from 1 day (or rely on the first-crossing search for intervals and clamp the displayed retrievability);
  the logits are already computed and cached, no state or cache change; replace the "ignores ahead logits" test and use
  the existing reference vectors (they hold the residual curve) as an exact parity test; about 30 lines plus tests.
  (b) The issue's head: a Rust evaluator of the expm1 logit, knot transform and ln(t) interpolation, new weights and
  test vectors, a parity test against the training code at 1e-5, and a new package.
- Timing: the stopping rule (no new screens after two ISO weeks without a go of at least 0.05%) applies to a new
  screen; the runtime fix is not a screen. January brings fully MIT models trained from scratch on donated data; a
  head change only matters for January if a Big is trained then (Tiny and Small use the power mixture without a
  residual). For a from-scratch Big, choosing a monotone-by-construction curve head (the power mixture, or a constrained
  residual) at design time is cheaper than retrofitting it; that decision can be made then, without this screen.

## Recommendation

1. Not worth a GPU screen now. The cheaper and larger win is the pending runtime decision: apply the Big residual in the
   fork with a monotone rule from 1 day (expected about -0.15% to -0.24% app curve LogLoss for Big, no GPU, about 30
   lines of Rust plus a parity test). It needs the user's OK because it changes the released Big curve.
2. Until then, publish Big's app curve (base-only) next to the scored curve in factory tables and INTEGRATION.md, so
   Big is not compared to Small on a curve the app does not use.
3. Reply to the issue (user's call): thank them, confirm the gap, note that their constrained curve is below the
   unconstrained residual curve by their own numbers, and that the float32 kinks did not reproduce on CPU.

## Files

- `gap.py`, `gap.json`: scored vs base-only from committed rows (sm187-rows-732.jsonl, sm187-rows-decisive.jsonl,
  best-rows-732.jsonl copies).
- `run_curve.py`, `launch_raw.sh`, `raw-rows-a.jsonl`, `raw-rows-b.jsonl`, `bench_gap.py`: benchmark-row base-only check.
- `dump_curves.py`, `curves.npz`, `ll.py` (`ll.out`), `kinks.py` (`kinks.out`), `kinks_dense.py` (`kinks_dense.out`),
  `onem.py` (`onem.out`): float32 and monotone-rule studies.
- `engine_origin.rs`: fork `rslib/src/rwkv/engine.rs` at origin/main 4a7997c87 (read-only copy).
