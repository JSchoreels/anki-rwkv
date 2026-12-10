# Big (RWKV family): integration notes, curve section

This file holds the notes for the Big two-head models that depend on the files in `reference/`. The full developer manual is the
`INTEGRATION.md` of each Hugging Face model folder.

## Curve used by the app

The Big two-head models output a mixture curve (128 fixed forgetting curves, weights `w_j`) and a trained "ahead residual" (`ahead_linear`)
that the benchmark adds to it. There are three curves, and the app uses the third:

- **Published**: the mixture plus the residual everywhere, `z(t) = L(t) + r(t)` in logits. This is the curve every published Big curve LogLoss measures.
- **App before 2026-12-09**: the mixture alone, `L(t)`. The Anki fork ignored the residual. The gap was reported by mcgrizzz in
  [anki-rwkv issue #5](https://github.com/JSchoreels/anki-rwkv/issues/5); thank you.
- **App since 2026-12-09 (fork main `55b007114`)**: the residual curve up to 1 day, and from 1 day on the residual curve with a monotone
  rule, so the predicted recall never rises with time. The Small and Tiny sizes are unchanged.

The exact rule is `reference/app_curve.py` (the fork's `predict_curve` in `rslib/src/rwkv/engine.rs` implements the same steps and is tested
against vectors made with it). With `t` in seconds (at least 1), `L(t)` the mixture logit, `r(t)` the residual logit (linear in `t`
between the 128 knots `P_k = 0.5 + (exp(18.5 k / 127) - 1) e^2.5`, `t` clamped at the top knot, about 41.8 years):

- up to 1 day (86,400 s): `app(t) = L(t) + r(t)`, unchanged;
- above 1 day: the grid is 1 day followed by the 67 knots above 1 day (68 points, cells `(g_i, g_{i+1}]`, the last cell is everything above the
  top knot). `rl_i` is the residual at the left end of cell `i`. `V_0 = z(1 day)` and
  `V_{i+1} = min(V_i, L(g_{i+1}) + min(rl_i, r(g_{i+1})))`. For `t` in cell `i`:
  `app(t) = min(V_i, L(t) + min(rl_i, r(t)))`.

This is non-increasing from 1 day on, exactly, and continuous at 1 day.

### What it scores (SM213, benchmark reviews, curve LogLoss, show-time inputs, leak-free)

Changes are relative LogLoss changes with 95% paired bootstrap intervals (negative is better). "App before" = the mixture alone, "app now" = the rule
above. The 732 set is 716 of its 723 users (seven ran out of GPU memory in every pass: ids 2073, 296, 510, 481, 2267, 4852, 3735); the three
curves use the same users.

| Model | Set | Users | Published | App before 12-09 | App now | App before vs published | App now vs published | App now vs app before |
|---|---|---:|---:|---:|---:|---|---|---|
| Shipped show-time big model (SM91s2) | 732 set | 716 | 0.297709 | 0.298365 | 0.297740 | +0.220% [+0.149, +0.317] | +0.011% [-0.028, +0.047] | -0.209% [-0.302, -0.138] |
| Big with session inputs (SM187) | 732 set | 716 | 0.297654 | 0.298320 | 0.297689 | +0.224% [+0.150, +0.323] | +0.012% [-0.024, +0.048] | -0.212% [-0.308, -0.139] |
| Shipped show-time big model (SM91s2) | 765 decisive users | 765 | 0.308045 | 0.308528 | 0.308157 | +0.157% [+0.099, +0.217] | +0.037% [-0.009, +0.088] | -0.120% [-0.184, -0.060] |
| Big with session inputs (SM187) | 765 decisive users | 765 | 0.307946 | 0.308445 | 0.308060 | +0.162% [+0.104, +0.225] | +0.037% [-0.009, +0.088] | -0.125% [-0.191, -0.064] |

In words: the app's curve is within +0.04% of the published one (an interval that contains 0), against +0.16% to +0.22% for the mixture alone
that the app used before 12-09. Source: `artifacts/small-model/sm213/RESULT.md` of the anki-rwkv repository.
