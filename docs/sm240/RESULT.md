# Tiny lapse memory (SM240)

**None of the three variants qualified for follow-up.** The [frozen pilot](HANDOFF.md) measured Instant recall at question time. The 128 public training histories were held out only from these four fits. Each model saw the same 1,598,066 repeat questions after warm-up, including 1,366,704 recalled answers.

## Results

Lower LogLoss is better. Changes are relative to the pooled baseline. Intervals use 10,000 paired history resamples with seed 2026 and 98.3333% coverage per contrast. Wins count histories with lower loss than baseline.

| Variant | Pooled | Equal history | Change | Interval | Wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline (SM240-A) | 0.2838064 | 0.2793189 | Reference | — | — |
| Card history (SM240-B) | 0.2855713 | 0.2810297 | +0.6219% | +0.3594% to +0.9163% | 39/128 |
| Synthetic leech (SM240-C) | 0.2839913 | 0.2794951 | +0.0652% | +0.0247% to +0.1078% | 52/128 |
| Sibling history (SM240-D) | 0.2839461 | 0.2794385 | +0.0492% | -0.0700% to +0.1656% | 62/128 |

Card history and the synthetic flag increased binary loss and calibration error. Sibling history lowered calibration error, but its loss interval includes both benefit and harm. All three passed both grade cost limits. None delivered the required 0.05% improvement with an upper bound below zero.

| Variant | Bias | Ten-bin calibration error | Four-grade cost | Conditional cost |
| --- | ---: | ---: | ---: | ---: |
| Baseline | -0.0012920 | 0.0070459 | 0.7517951 | 0.5472120 |
| Card history | +0.0079170 | 0.0079170 | 0.7383055 | 0.5293751 |
| Synthetic leech | -0.0015213 | 0.0076430 | 0.7528881 | 0.5482739 |
| Sibling history | +0.0033549 | 0.0062116 | 0.7553881 | 0.5512499 |

Bias is predicted minus observed recall. Conditional costs use recalled answers only. The limits were +0.5% for four-grade cost and +1% for conditional cost.

## Descriptive slices

Pooled binary LogLoss across the same questions in each row. Slices can overlap. The leech flag uses earlier lapse counts and a fixed note mapping. Actual tags, historical note membership and exact show times are unknown.

| Slice | Histories | Questions | Baseline | Card | Flag | Sibling |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Strict clock | 128 | 1,472,399 | 0.2762205 | 0.2777618 | 0.2764582 | 0.2762911 |
| At least three earlier lapses | 110 | 67,280 | 0.4414146 | 0.4458245 | 0.4414389 | 0.4419750 |
| Synthetic leech | 36 | 3,219 | 0.5183576 | 0.5268881 | 0.5162612 | 0.5204508 |
| Sibling evidence | 64 | 139,348 | 0.2517741 | 0.2549744 | 0.2516741 | 0.2523729 |

## Execution and handoff

The four-arm Tiny comparison (003047-sm240) ran on December 22 from 06:28:30 to 06:46:20 Brussels. Each arm used 768 fitting histories, 768 updates, 12,582,912 presentations and 10,170,987 training labels, then 2,097,152 pilot presentations. All seven added columns had training support. The shared work took 490.15 seconds. Peak allocated memory was 3,114,800,128 bytes. Total worker time was 1,068.95 seconds and queue occupancy was 1,070.9 seconds of 7,200 allowed. These rates are descriptive.

| Variant | Training seconds | Reviews/s | Scoring seconds |
| --- | ---: | ---: | ---: |
| Baseline | 141.363 | 89,011 | 5.287 |
| Card history | 139.254 | 90,359 | 5.213 |
| Synthetic leech | 138.592 | 90,791 | 5.075 |
| Sibling history | 138.833 | 90,633 | 5.187 |

Keep all files local under `artifacts/factory-page/codex/`. The paired ticket wrote `approved/SM240-PAIR/queue.log`, `complete.json`, `paired.jsonl` and `arm-A.pth` through `arm-D.pth` in that directory. The [independent readout](RECEIPTS.md) (003049-sm240read) checked all 896 ordered records, recomputed the summary and intervals, authenticated all four files before loading, and verified the assigned projection columns. See `sm240-readout/queue.log` and `sm240-readout/passed.json`. Both tickets exited zero and released their claims. No further scoring, larger model or deployment follows.
