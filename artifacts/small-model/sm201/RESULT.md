# SM201 result: grade order in training

Finished 12-05 03:40 after 450 GPU minutes. The log line "report exit 0 (0 decided, 2 pending)" is fixed text in `launch-sm201-gpu.sh` (line 227), not a result: the report ran with exit 0 (decided) and a rerun gave the same three verdicts. Nothing was pending (723 rule users on the 732 set, 761 on the decisive users).

Pre-registered rule (design.md): cost within budget means curve change <= +0.15% with CI upper bound <= +0.25%, and instant CI upper bound <= +0.05%, on every set and format. GO (near zero) additionally needs the pooling to change a button on <= 0.10% of reviews; GO (SM33 level) needs <= 1.0%. A cost over budget anywhere is NO GO (cost).

## Verdicts

- The six-layer Tiny two-head with session inputs + one extra pass (SM183, SM197), arm g1 (hinge weight 0.3, no margin): NO GO (cost). Curve +0.366% [+0.306, +0.436] at 732 REF, over the +0.15% budget; instant +0.012% [+0.008, +0.017] is within budget.
- The same Tiny model (SM183, SM197), arm g2 (hinge weight 1.0, margin 0.02): tuning arm, 732 REF only. Curve +0.607% [+0.515, +0.713], instant +0.032% [+0.026, +0.038]; far over the curve budget, though the pooling changes a button on only 0.058% of reviews.
- The Small two-head with session inputs + one extra pass (SM185, SM195), arm g1 (selected, since no Tiny arm was within budget and g1 has the lower curve change): NO GO (cost). Curve +0.446% [+0.361, +0.545] at 732 REF.

## Cost (arm vs current candidate, change in LogLoss)

| model, arm | set / format | instant | curve |
|---|---|---|---|
| Tiny (SM183, SM197) g1 | 732 REF | +0.012% [+0.008, +0.017] | +0.366% [+0.306, +0.436] |
| Tiny (SM183, SM197) g1 | 732 T24 | +0.012% [+0.007, +0.016] | +0.366% [+0.307, +0.435] |
| Tiny (SM183, SM197) g1 | decisive REF | +0.011% [+0.007, +0.016] | +0.372% [+0.302, +0.461] |
| Tiny (SM183, SM197) g2 | 732 REF | +0.032% [+0.026, +0.038] | +0.607% [+0.515, +0.713] |
| Small (SM185, SM195) g1 | 732 REF | +0.025% [+0.020, +0.030] | +0.446% [+0.361, +0.545] |
| Small (SM185, SM195) g1 | 732 F6 | +0.029% [+0.024, +0.033] | +0.443% [+0.358, +0.542] |
| Small (SM185, SM195) g1 | decisive REF | +0.021% [+0.018, +0.025] | +0.401% [+0.325, +0.493] |

## Order (share of probed reviews at desired retention 0.90; arm / reference)

| model, arm | set / format | pooling changes a button | Good changed | raw (unrounded) broken | paired change of pooling share |
|---|---|---|---|---|---|
| Tiny g1 | 732 REF | 0.400% / 18.051% | 0.182% / 10.714% | 1.96% / 26.14% | -17.65% [-20.31, -15.04], 685 better, 0 worse |
| Tiny g1 | 732 T24 | 0.385% / 17.846% | 0.178% / 10.609% | 1.94% / 25.77% | -17.46% [-20.10, -14.88] |
| Tiny g1 | decisive REF | 0.541% / 18.656% | 0.260% / 10.391% | 2.20% / 27.58% | -18.11% [-20.96, -15.57] |
| Tiny g2 | 732 REF | 0.058% / 18.051% | 0.027% / 10.714% | 0.60% / 26.14% | -17.99% [-20.67, -15.32] |
| Small g1 | 732 REF | 0.327% / 19.485% | 0.156% / 12.166% | 1.78% | -19.16% [-21.97, -16.57], 686 better, 0 worse |
| Small g1 | 732 F6 | 0.314% / 19.356% | 0.150% / 12.045% | 1.75% | -19.04% [-21.85, -16.44] |
| Small g1 | decisive REF | 0.442% / 20.183% | 0.199% / 12.148% | 2.09% | -19.74% [-22.83, -17.07] |

The displayed order broken without pooling equals the pooling-changes-a-button share in every row. The shown order with the pooling (the app default) was broken on exactly 0% of reviews everywhere (no BUG).

## Many-horizons line (curve inverted at any of the 61 grid times; reference in brackets)

Tiny g1 5.76% (93.98%), worst single grid time 3.72% (90.48%); Tiny g2 1.93%, worst time 1.24%; Small g1 5.86% (95.47%), worst time 3.72%, on the 732 set at REF. The hinge fixes the 20 training horizons but leaves inversions at other grid times on about 6% of reviews.

## Training

| run | reviews/s | training time | peak memory | penalty at end |
|---|---|---|---|---|
| Tiny g1 | 69,743 | 53.2 min | 9,460 MiB | 0.00425 |
| Tiny g2 | 69,941 | 53.0 min | 9,460 MiB | 0.00152 |
| Small g1 | 32,780 | 76.5 min | 9,447 MiB | 0.00437 |

GPU minutes in total: 450 (budget 840).

## Release implication

No model passes, so the current next-family two-head checkpoints stay as they are and the two-head answer-time heads (SM200) for Small and Tiny need no retraining (the 3.2 GPU hour retraining cost does not arise). The Instant-Only models are unaffected. The app's pooling (default on) already guarantees an ordered shown order; the hinge cuts the share of reviews where pooling blends a button from about 18-20% to 0.3-0.5% (0.06% at g2) but costs +0.37% to +0.61% curve, 2.5 to 4 times the +0.15% budget. A Big two-head (SM187) arm was not run (about 7 GPU hours plus a penalty port); with the cost seen on Small and Tiny it is unlikely to fit the budget. Untested ideas: a lower weight (g1 at about 0.1), fewer probe rows, or a shorter or lower learning rate hinge pass, as the curve cost came with a cost-free pooling gain mostly at the first weight steps.
