# Big app curve scoring (SM213): result

Curve LogLoss of the two Big two-head models, three curves from one scorer pass (REF w8+s8hx8, show-time inputs, leak-free, deleted cards: neighbour): **published** = the residual curve the scorer reports, **app today** = the mixture alone (the Anki fork before 2026-12-09), **app fixed** = the residual curve with the monotone rule from 1 day (fork branch `big-app-curve`). Paired user bootstrap, 2,000 draws, 95% interval.

## Benchmark reviews (the published curve metric)

| Model | Set | Users | Published | App today | App fixed | App today vs published | App fixed vs published | App fixed vs app today | Users better after the fix |
|---|---|---:|---:|---:|---:|---|---|---|---:|
| Shipped show-time big model (SM91s2) | 732 set | 716 | 0.297709 | 0.298365 | 0.297740 | +0.220% [+0.149, +0.317] | +0.011% [-0.028, +0.047] | -0.209% [-0.302, -0.138] | 489 |
| Big with session inputs (SM187) | 732 set | 716 | 0.297654 | 0.298320 | 0.297689 | +0.224% [+0.150, +0.323] | +0.012% [-0.024, +0.048] | -0.212% [-0.308, -0.139] | 492 |
| Shipped show-time big model (SM91s2) | 765 decisive users | 765 | 0.308045 | 0.308528 | 0.308157 | +0.157% [+0.099, +0.217] | +0.037% [-0.009, +0.088] | -0.120% [-0.184, -0.060] | 509 |
| Big with session inputs (SM187) | 765 decisive users | 765 | 0.307946 | 0.308445 | 0.308060 | +0.162% [+0.104, +0.225] | +0.037% [-0.009, +0.088] | -0.125% [-0.191, -0.064] | 509 |

## All curve labels

| Model | Set | Users | Published | App today | App fixed | App today vs published | App fixed vs published | App fixed vs app today | Users better after the fix |
|---|---|---:|---:|---:|---:|---|---|---|---:|
| Shipped show-time big model (SM91s2) | 732 set | 716 | 0.297451 | 0.298169 | 0.297482 | +0.241% [+0.159, +0.349] | +0.010% [-0.021, +0.042] | -0.231% [-0.340, -0.151] | 501 |
| Big with session inputs (SM187) | 732 set | 716 | 0.297386 | 0.298113 | 0.297418 | +0.245% [+0.161, +0.354] | +0.011% [-0.021, +0.042] | -0.233% [-0.346, -0.151] | 505 |
| Shipped show-time big model (SM91s2) | 765 decisive users | 765 | 0.309249 | 0.309705 | 0.309317 | +0.147% [+0.089, +0.207] | +0.022% [-0.030, +0.071] | -0.125% [-0.181, -0.070] | 528 |
| Big with session inputs (SM187) | 765 decisive users | 765 | 0.309153 | 0.309621 | 0.309214 | +0.151% [+0.091, +0.214] | +0.020% [-0.034, +0.068] | -0.131% [-0.188, -0.074] | 523 |

## Checks

- Shipped show-time big model (SM91s2), 732 set: 28,053,335 benchmark reviews, 33,719,958 curve labels, 11,436,415 changed by the rule; published fields vs SM187's rows: bitwise (716 users, max abs diff 0.00e+00)
- Big with session inputs (SM187), 732 set: 28,053,335 benchmark reviews, 33,719,958 curve labels, 11,479,338 changed by the rule; published fields vs SM187's rows: bitwise (716 users, max abs diff 0.00e+00)
- Shipped show-time big model (SM91s2), 765 decisive users: 31,372,005 benchmark reviews, 37,748,496 curve labels, 12,250,283 changed by the rule; published fields vs SM187's rows: bitwise (765 users, max abs diff 0.00e+00)
- Big with session inputs (SM187), 765 decisive users: 31,372,005 benchmark reviews, 37,748,496 curve labels, 12,284,035 changed by the rule; published fields vs SM187's rows: bitwise (765 users, max abs diff 0.00e+00)
