# SM209 read-out (sm209_report.py)

Rule control: next-family Tiny two-head retrained in this run (SM183 + SM197's extra pass, seed 2025; SM209 G1)

**x2: SM207 arm T + SM197's extra pass with curve weight 2 (SM209 arm X2, two seeds) vs next-family Tiny two-head retrained in this run (SM183 + SM197's extra pass, seed 2025; SM209 G1): GO (instant) (counts for the stopping rule: True)**

| set / format | users | seeds | head | control LogLoss | arm LogLoss | change | 95% CI | better / worse | 128+ answers |
|---|---|---|---|---|---|---|---|---|---|
| 732_ref | 723 | 2 | instant | 0.278298 | 0.278049 | -0.0897% | [-0.1222, -0.0620] | 434 / 289 | - |
| 732_ref | 723 | 2 | curve | 0.303273 | 0.303264 | -0.0028% | [-0.0221, +0.0148] | 351 / 371 | - |
| 732_t24 | 723 | 2 | instant | 0.278519 | 0.278272 | -0.0886% | [-0.1208, -0.0610] | 427 / 296 | - |
| 732_t24 | 723 | 2 | curve | 0.303406 | 0.303397 | -0.0030% | [-0.0223, +0.0138] | 350 / 371 | - |
| decisive_ref | 761 | 2 | instant | 0.279481 | 0.279198 | -0.1014% | [-0.1638, -0.0590] | 472 / 289 | - |
| decisive_ref | 761 | 2 | curve | 0.303464 | 0.303479 | +0.0052% | [-0.0067, +0.0192] | 358 / 402 | - |

**Candidate for the next family: SM207 arm T + SM197's extra pass with curve weight 2 (SM209 arm X2, two seeds)**

## Report only

- SM207 arm T + SM197's extra pass (SM209 arm X1, two seeds) vs Tiny two-head cooled down with the session-aware teacher Big with session inputs (SM187) (SM207 arm T, two seeds): 732_ref ; 732_t24 ; decisive_ref 
- SM207 arm T + SM197's extra pass with curve weight 2 (SM209 arm X2, two seeds) vs Tiny two-head cooled down with the session-aware teacher Big with session inputs (SM187) (SM207 arm T, two seeds): 732_ref instant -0.0073% [-0.0140, -0.0010], curve -0.0250% [-0.0533, +0.0050]; 732_t24 instant -0.0033% [-0.0100, +0.0031], curve -0.0220% [-0.0507, +0.0077]; decisive_ref instant -0.0065% [-0.0138, -0.0003], curve -0.0167% [-0.0336, -0.0019]
- SM207 arm T + SM197's extra pass with curve weight 2 (SM209 arm X2, two seeds) vs SM207 arm T + SM197's extra pass (SM209 arm X1, two seeds): 732_ref ; 732_t24 ; decisive_ref 
- SM207 arm T + SM197's extra pass (SM209 arm X1, two seeds) vs six-layer Tiny two-head with session inputs (SM183), teacher the show-time big model (SM91s2): 732_ref ; 732_t24 ; decisive_ref 
- SM207 arm T + SM197's extra pass with curve weight 2 (SM209 arm X2, two seeds) vs six-layer Tiny two-head with session inputs (SM183), teacher the show-time big model (SM91s2): 732_ref instant -0.2244% [-0.2879, -0.1670], curve -0.0126% [-0.0504, +0.0282]; 732_t24 instant -0.2208% [-0.2845, -0.1634], curve -0.0096% [-0.0466, +0.0292]; decisive_ref instant -0.2226% [-0.3237, -0.1509], curve +0.0043% [-0.0138, +0.0217]
- SM183 + SM197's extra pass with curve weight 2 (SM209 arm C2, one seed) vs six-layer Tiny two-head with session inputs (SM183), teacher the show-time big model (SM91s2): 732_ref ; 732_t24 ; decisive_ref 
- next-family Tiny two-head retrained in this run (SM183 + SM197's extra pass, seed 2025; SM209 G1) vs next-family Tiny two-head: SM183 + one extra pass (SM197, sm197tth): 732_ref instant +0.0001% [-0.0005, +0.0006], curve +0.0003% [-0.0005, +0.0012]; 732_t24 instant +0.0002% [-0.0004, +0.0008], curve +0.0000% [-0.0008, +0.0009]; decisive_ref instant -0.0002% [-0.0007, +0.0003], curve +0.0002% [-0.0005, +0.0010]
- SM207 arm T + SM197's extra pass (SM209 arm X1, two seeds) vs next-family Tiny two-head: SM183 + one extra pass (SM197, sm197tth): 732_ref ; 732_t24 ; decisive_ref 
- SM207 arm T + SM197's extra pass with curve weight 2 (SM209 arm X2, two seeds) vs next-family Tiny two-head: SM183 + one extra pass (SM197, sm197tth): 732_ref instant -0.0896% [-0.1222, -0.0622], curve -0.0025% [-0.0219, +0.0155]; 732_t24 instant -0.0884% [-0.1209, -0.0609], curve -0.0030% [-0.0219, +0.0141]; decisive_ref instant -0.1016% [-0.1643, -0.0589], curve +0.0054% [-0.0067, +0.0194]
- SM183 + SM197's extra pass with curve weight 2 (SM209 arm C2, one seed) vs next-family Tiny two-head: SM183 + one extra pass (SM197, sm197tth): 732_ref ; 732_t24 ; decisive_ref 
- format cost T24 vs REF (732 set): x2 instant +0.0805% [+0.0733, +0.0879], curve +0.0437% [+0.0335, +0.0532]; sm197tth instant +0.0792% [+0.0724, +0.0865], curve +0.0442% [+0.0355, +0.0524]

Training: {"c1": {"status": "complete", "users": 5500, "steps": 2750, "reviews": 222527100, "training_seconds": 2721.8, "reviews_per_second": 81758, "peak_allocated_mib": 8066, "master_sha256": "2ec7f479198fa85fac1a33edb6617cd480851aa60df52015da8252559f25b30d", "base_sha256": "39e59bb35ac528187c902b426da6ae7045e7efd8b192bcddb01bd5a1f83f1326", "curve_loss_weight": null, "speed_ratio_vs_sm197tth": 1.0021}, "x2": {"status": "complete", "users": 5500, "steps": 2750, "reviews": 222527100, "training_seconds": 2725.5, "reviews_per_second": 81645, "peak_allocated_mib": 8066, "master_sha256": "ec767ed658ed2a50ea134c85e36481c08291452569309e80e3f2985411f2bc33", "base_sha256": "b3146611b6b7b257d9ebf1018fd933210dbb60f627acf9f5962d9c565b5cc893", "curve_loss_weight": 2.0, "speed_ratio_vs_sm197tth": 1.0007}, "x2-s2": {"status": "complete", "users": 5500, "steps": 2750, "reviews": 222527100, "training_seconds": 2711.5, "reviews_per_second": 82069, "peak_allocated_mib": 8066, "master_sha256": "f30f3dde569faf73a5605a8bbffe006a323e39e2474cebb4b7fbf820be55be5b", "base_sha256": "052c00dca5ab27368fb4517a830d5cb18818a7b2000260660790e418ba30c396", "curve_loss_weight": 2.0, "speed_ratio_vs_sm197tth": 1.0059}, "sm197tth_reference": {"training_seconds": 2727.4, "reviews_per_second": 81589, "peak_allocated_mib": 8066}}

GPU minutes: 250.1
