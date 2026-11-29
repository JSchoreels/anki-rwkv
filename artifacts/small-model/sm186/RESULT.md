# Session models at the shipped state formats (SM186): result

Finished 08:18 Sun 11-29 ("SM186 DONE"). Scoring only, 732 set (723 fit users), tables in `sm186-result.md` / `.json`.
% = change of review-weighted LogLoss, paired user bootstrap, 95% CI. Full tables: `sm186-result.md`.

## Verdict: all three models FIT (rules 1 and 2 pass on every head)

| model | format | head | (a) new vs release at format | (b) own format cost vs own int8 (release's) | budget vs Big int8, CI upper |
|---|---|---|---|---|---|
| six-layer Tiny two-head with session inputs (SM183) | T24 | curve | -0.028% [-0.046, -0.008] | +0.041% (+0.040%) | +0.868% (<= +1.0%) pass |
| six-layer Tiny two-head with session inputs (SM183) | T24 | instant | -0.496% [-0.576, -0.418] | +0.077% (+0.074%) | +0.339% pass |
| six-layer Tiny Instant-Only with session inputs (SM183) | T24 | instant | -0.591% [-0.703, -0.486] | +0.087% (+0.090%) | +0.188% pass |
| Small two-head with session inputs (SM185) | F6 | curve | -0.032% [-0.054, -0.013] | +0.035% (+0.033%) | +0.372% (<= +0.5%) pass |
| Small two-head with session inputs (SM185) | F6 | instant | -0.555% [-0.656, -0.458] | +0.055% (+0.061%) | -0.252% pass |

- Format cost growth vs the release is at most +0.003% (limit 0.05%) on every head.
- Instant gains are kept at the shipped format (CI below 0, at most -0.05%). Curve gains stay significant (CI below 0)
  but are under the 0.05% minimum effect (-0.028%, -0.032%), as they were at int8 (-0.029%, -0.034%): not "kept" by rule 3,
  as before.
- Reproduction: new vs release at int8 and release-vs-Big cells match SM183 / SM185 / SM164.
