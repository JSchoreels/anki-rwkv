# Session models at the shipped state formats (SM186): design (pre-registered)

Written 2026-11-29 before any SM186 row existed. GPU scoring only, no training.

## Question

The session-input cool-downs were scored with REF int8 card states (`w8+s8hx8`):
six-layer Tiny two-head with session inputs (SM183, `sm183-th-ses`), six-layer Tiny Instant-Only with session inputs
(SM183, `sm183-io-ses`) and Small two-head with session inputs (SM185, `sm185-th-ses`). The shipped card-state formats are
T24 (`w8+lr2.16.4q8x8`) for the six-layer Tiny and T24 with 6-bit factors (F6, `w8+lr2.16.4q6x8`) for Small. Do the new
models keep their gain over the release models at the shipped format, does their own format cost stay small, and do they
stay inside the size budgets vs Big at int8?

## Models and rows

| new model | release model | shipped format | matching Big model |
|---|---|---|---|
| six-layer Tiny two-head with session inputs (SM183) | six-layer Tiny two-head (SM130) | T24 | Big two-head (SM91s2) |
| six-layer Tiny Instant-Only with session inputs (SM183) | six-layer Tiny Instant-Only (SM130) | T24 | Big Instant-Only (SM99) |
| Small two-head with session inputs (SM185) | Small two-head (SM118) | F6 | Big two-head (SM91s2) |

- New rows (this run): each new model at its shipped format on the 732 set (723 fit users), scored in the run tree
  `wt/sm179-run` (`cd220759`, unedited) with `SM179_INPUTS=session`, SM183 / SM185's scorer flags (`--inputs e2s-query
  --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets 0,1,3,5,9,16,32,128,300,1000`,
  `PYTORCH_JIT=0`, cap 0.8, retries 0.92), no dumps.
- Reused rows: release models at T24 (SM148) and F6 (SM152), Big models at REF (SM148), all from
  `wt/sm164/artifacts/small-model/sm148|sm152/gpu/*-rows-732.jsonl` (sha256 pinned in `sm186_report.py`); new and release
  REF rows from SM183 / SM185. Reuse is valid because SM183 / SM185's release REF rows, scored in the run tree with the
  flag unset, equal SM148's REF rows exactly (723 users x both heads, worst difference 0; checked 11-29 before launch).
- GPU smoke (first ticket, 3 users 2388 / 4676 / 1866): the release models at T24 / F6 in the run tree (flag unset) must
  equal SM148 / SM152's rows, and the new models at REF must equal SM183 / SM185's rows (both heads, |diff| <= 1e-6);
  the new models at their shipped format must give finite rows. If the smoke fails the launcher stops.

## Amendment 07:40 (before any SM186 row passed the smoke)

The first smoke (ticket 001885) stopped on `unknown variant w8+lr2.16.4q6x8`: the run tree `wt/sm179-run` (`cd220759`)
branches from SM148 and has no int6-factor codec (added by SM152, `a2554b1c`). New run tree `wt/sm186-run`, branch
`sm186-run`, commit `2bf73744` = `cd220759` plus the three files `scripts/small_model_heldout.py`,
`scripts/state_lowrank.py`, `scripts/state_lowrank_cuda.py` taken unchanged from `a2554b1c` (the two changes touch
disjoint files). All SM186 scoring (T24 and F6) runs there; checkpoints stay in `wt/sm179-run`. The smoke is unchanged
and is exactly the check this combination needs (release T24 = SM148, release F6 = SM152, new REF = SM183 / SM185 rows).
The first attempt's 3 rows (release Tiny at T24, old tree) are kept as `gpu/smoke-rows-first-attempt.jsonl`, not used.

## Statistic

As SM164 / SM183: % = 100 x (review-weighted LogLoss of the model / that of the reference - 1) per head, paired user
bootstrap 2,000 draws, seed 0, 95% CI (`showtime_report.compare`, sha256 pinned). Users: the 723 fit users with rows on
both sides (Big rows exist for 718). Coverage: at least 715 users per comparison, otherwise pending.

## Rules

1. Budget (decides): the new model at its shipped format vs the matching Big model at int8, per head (both heads for
   two-head, instant for Instant-Only): CI upper bound at most +1.0% for Tiny and +0.5% for Small (as SM164's 732 rule).
2. Own format cost (decides): the new model at its shipped format vs its own REF int8. It counts as small if it is not
   more than 0.05% (the minimum effect) above the release model's own format cost (release at the format vs release at
   REF) on the same users, per head (point estimates).
3. Gain kept (report, and the reason we care): the new model vs the release model, both at the shipped format, per head
   with CI; "kept" if the CI upper bound is below 0 and the point estimate is at most -0.05%.
4. A model FITS if rules 1 and 2 pass on every head. Report-only: the new vs release at REF (reproduces SM183 / SM185) and
   the release at the format vs Big at int8 (reproduces SM164's 732-set cells).

## Expected cost

Smoke about 3 GPU minutes; three 732-set scorings of about 12 to 20 minutes each (REF took 10 to 12; the low-rank codec
path is slower). Under an hour in total.
