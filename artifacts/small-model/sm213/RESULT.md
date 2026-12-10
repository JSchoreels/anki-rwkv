# SM213 RESULT: Big app curve scoring

Finished 06:48 Thu 2026-12-10 (`SM213 DONE`, 61 GPU minutes of the 150 allowed). The full tables are in `sm213-result.md` and `sm213-result.json`; the
three curves are:

- published = the residual curve the scorer reports (what the benchmark tables show),
- app today = the mixture alone, which the Anki fork scheduled on before 2026-12-09,
- app fixed = the residual curve with the monotone rule from 1 day (`release/package/big/reference/app_curve.py`). This is what the fork runtime fix
  (fork main `55b007114`, `predict_curve`) measures.

## Benchmark reviews (the published curve metric), 95% paired bootstrap intervals

| Model | Set | Users | Published | App today | App fixed | App today vs published | App fixed vs published | App fixed vs app today |
|---|---|---:|---:|---:|---:|---|---|---|
| Shipped show-time big model (SM91s2) | 732 set | 716 | 0.297709 | 0.298365 | 0.297740 | +0.220% [+0.149, +0.317] | +0.011% [-0.028, +0.047] | -0.209% [-0.302, -0.138] |
| Big with session inputs (SM187) | 732 set | 716 | 0.297654 | 0.298320 | 0.297689 | +0.224% [+0.150, +0.323] | +0.012% [-0.024, +0.048] | -0.212% [-0.308, -0.139] |
| Shipped show-time big model (SM91s2) | 765 decisive users | 765 | 0.308045 | 0.308528 | 0.308157 | +0.157% [+0.099, +0.217] | +0.037% [-0.009, +0.088] | -0.120% [-0.184, -0.060] |
| Big with session inputs (SM187) | 765 decisive users | 765 | 0.307946 | 0.308445 | 0.308060 | +0.162% [+0.104, +0.225] | +0.037% [-0.009, +0.088] | -0.125% [-0.191, -0.064] |

All curve labels (second table of `sm213-result.md`): app today vs published +0.241% / +0.245% (732 set) and +0.147% / +0.151% (decisive); app fixed vs
published +0.010% / +0.011% (732 set) and +0.022% / +0.020% (decisive); every app-fixed-vs-published interval contains 0.

Reading: before 12-09 the app paid about +0.22% (732 set) and +0.16% (decisive) against the published curve; the fixed app keeps only +0.01% (732 set)
and +0.04% (decisive), both statistically zero, and the fix gains -0.21% (732 set) and -0.12% (decisive) against what the app did before.

## Users: 716 of 723 on the 732 set

The 732 set is scored on 723 users (the 732 pool minus the 9 never-fit users). 716 of those 723 scored: seven users ran out of GPU memory in every
pass (caps 0.8, then 0.92 twice) for both models: user ids **2073, 296, 510, 481, 2267, 4852, 3735**. All three curves (published, app today,
app fixed) are computed from the same scorer pass, so all three use exactly the same 716 users; the comparisons are paired. The decisive set scored
all 765 of 765 users.

## Checks

- Published fields against SM187's rows: bitwise equal (max abs diff 0.00e+00) on 716 / 716 / 765 / 765 users.
- GPU smoke (3 smallest 732-set users) passed before the run.
- Reviews and labels changed by the rule are in `sm213-result.md` (Checks section), e.g. 11.4M of 33.7M curve labels on the 732 set.
- Note: the launcher's report line "0 complete, 2 a model/set without rows" is only its pre-count of the target 723 versus the 716 scored; the tables are complete.
