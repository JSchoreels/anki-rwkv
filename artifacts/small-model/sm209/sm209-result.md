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

**x1: SM207 arm T + SM197's extra pass (SM209 arm X1, two seeds) vs next-family Tiny two-head retrained in this run (SM183 + SM197's extra pass, seed 2025; SM209 G1): GO (instant) (counts for the stopping rule: True)**

| set / format | users | seeds | head | control LogLoss | arm LogLoss | change | 95% CI | better / worse | 128+ answers |
|---|---|---|---|---|---|---|---|---|---|
| 732_ref | 723 | 2 | instant | 0.278298 | 0.278030 | -0.0964% | [-0.1309, -0.0684] | 456 / 267 | - |
| 732_ref | 723 | 2 | curve | 0.303273 | 0.303293 | +0.0065% | [-0.0141, +0.0260] | 341 / 380 | - |
| 732_t24 | 723 | 2 | instant | 0.278519 | 0.278255 | -0.0948% | [-0.1289, -0.0667] | 448 / 275 | - |
| 732_t24 | 723 | 2 | curve | 0.303406 | 0.303426 | +0.0067% | [-0.0141, +0.0254] | 329 / 393 | - |
| decisive_ref | 761 | 2 | instant | 0.279481 | 0.279179 | -0.1080% | [-0.1707, -0.0648] | 490 / 271 | - |
| decisive_ref | 761 | 2 | curve | 0.303464 | 0.303507 | +0.0142% | [+0.0020, +0.0283] | 344 / 417 | - |

**c2: SM183 + SM197's extra pass with curve weight 2 (SM209 arm C2, one seed) vs next-family Tiny two-head retrained in this run (SM183 + SM197's extra pass, seed 2025; SM209 G1): NO GO**

| set / format | users | seeds | head | control LogLoss | arm LogLoss | change | 95% CI | better / worse | 128+ answers |
|---|---|---|---|---|---|---|---|---|---|
| 732_ref | 723 | 1 | instant | 0.278298 | 0.278331 | +0.0117% | [+0.0080, +0.0157] | 213 / 503 | - |
| 732_ref | 723 | 1 | curve | 0.303273 | 0.303235 | -0.0123% | [-0.0164, -0.0087] | 437 / 284 | - |
| 732_t24 | 723 | 1 | instant | 0.278519 | 0.278549 | +0.0108% | [+0.0073, +0.0149] | 226 / 492 | - |
| 732_t24 | 723 | 1 | curve | 0.303406 | 0.303367 | -0.0129% | [-0.0168, -0.0093] | 437 / 281 | - |
| decisive_ref | 761 | 1 | instant | 0.279481 | 0.279518 | +0.0133% | [+0.0093, +0.0189] | 234 / 521 | - |
| decisive_ref | 761 | 1 | curve | 0.303464 | 0.303438 | -0.0086% | [-0.0113, -0.0060] | 480 / 280 | - |

**Candidate for the next family: SM207 arm T + SM197's extra pass with curve weight 2 (SM209 arm X2, two seeds)**

## Report only

- SM207 arm T + SM197's extra pass (SM209 arm X1, two seeds) vs Tiny two-head cooled down with the session-aware teacher Big with session inputs (SM187) (SM207 arm T, two seeds): 732_ref instant -0.0141% [-0.0221, -0.0066], curve -0.0157% [-0.0450, +0.0167]; 732_t24 instant -0.0096% [-0.0177, -0.0021], curve -0.0123% [-0.0419, +0.0196]; decisive_ref instant -0.0131% [-0.0211, -0.0062], curve -0.0077% [-0.0239, +0.0065]
- SM207 arm T + SM197's extra pass with curve weight 2 (SM209 arm X2, two seeds) vs Tiny two-head cooled down with the session-aware teacher Big with session inputs (SM187) (SM207 arm T, two seeds): 732_ref instant -0.0073% [-0.0140, -0.0010], curve -0.0250% [-0.0533, +0.0050]; 732_t24 instant -0.0033% [-0.0100, +0.0031], curve -0.0220% [-0.0507, +0.0077]; decisive_ref instant -0.0065% [-0.0138, -0.0003], curve -0.0167% [-0.0336, -0.0019]
- SM207 arm T + SM197's extra pass with curve weight 2 (SM209 arm X2, two seeds) vs SM207 arm T + SM197's extra pass (SM209 arm X1, two seeds): 732_ref instant +0.0068% [+0.0048, +0.0089], curve -0.0093% [-0.0135, -0.0054]; 732_t24 instant +0.0063% [+0.0043, +0.0084], curve -0.0097% [-0.0140, -0.0058]; decisive_ref instant +0.0066% [+0.0049, +0.0083], curve -0.0090% [-0.0115, -0.0067]
- SM207 arm T + SM197's extra pass (SM209 arm X1, two seeds) vs six-layer Tiny two-head with session inputs (SM183), teacher the show-time big model (SM91s2): 732_ref instant -0.2312% [-0.2964, -0.1728], curve -0.0033% [-0.0411, +0.0395]; 732_t24 instant -0.2271% [-0.2924, -0.1688], curve +0.0002% [-0.0374, +0.0413]; decisive_ref instant -0.2292% [-0.3312, -0.1572], curve +0.0133% [-0.0047, +0.0309]
- SM207 arm T + SM197's extra pass with curve weight 2 (SM209 arm X2, two seeds) vs six-layer Tiny two-head with session inputs (SM183), teacher the show-time big model (SM91s2): 732_ref instant -0.2244% [-0.2879, -0.1670], curve -0.0126% [-0.0504, +0.0282]; 732_t24 instant -0.2208% [-0.2845, -0.1634], curve -0.0096% [-0.0466, +0.0292]; decisive_ref instant -0.2226% [-0.3237, -0.1509], curve +0.0043% [-0.0138, +0.0217]
- SM183 + SM197's extra pass with curve weight 2 (SM209 arm C2, one seed) vs six-layer Tiny two-head with session inputs (SM183), teacher the show-time big model (SM91s2): 732_ref instant -0.1232% [-0.1567, -0.0925], curve -0.0221% [-0.0533, +0.0066]; 732_t24 instant -0.1215% [-0.1549, -0.0913], curve -0.0194% [-0.0501, +0.0086]; decisive_ref instant -0.1080% [-0.1453, -0.0781], curve -0.0094% [-0.0282, +0.0066]
- next-family Tiny two-head retrained in this run (SM183 + SM197's extra pass, seed 2025; SM209 G1) vs next-family Tiny two-head: SM183 + one extra pass (SM197, sm197tth): 732_ref instant +0.0001% [-0.0005, +0.0006], curve +0.0003% [-0.0005, +0.0012]; 732_t24 instant +0.0002% [-0.0004, +0.0008], curve +0.0000% [-0.0008, +0.0009]; decisive_ref instant -0.0002% [-0.0007, +0.0003], curve +0.0002% [-0.0005, +0.0010]
- SM207 arm T + SM197's extra pass (SM209 arm X1, two seeds) vs next-family Tiny two-head: SM183 + one extra pass (SM197, sm197tth): 732_ref instant -0.0964% [-0.1308, -0.0683], curve +0.0068% [-0.0141, +0.0266]; 732_t24 instant -0.0946% [-0.1288, -0.0666], curve +0.0067% [-0.0140, +0.0255]; decisive_ref instant -0.1082% [-0.1712, -0.0648], curve +0.0144% [+0.0021, +0.0287]
- SM207 arm T + SM197's extra pass with curve weight 2 (SM209 arm X2, two seeds) vs next-family Tiny two-head: SM183 + one extra pass (SM197, sm197tth): 732_ref instant -0.0896% [-0.1222, -0.0622], curve -0.0025% [-0.0219, +0.0155]; 732_t24 instant -0.0884% [-0.1209, -0.0609], curve -0.0030% [-0.0219, +0.0141]; decisive_ref instant -0.1016% [-0.1643, -0.0589], curve +0.0054% [-0.0067, +0.0194]
- SM183 + SM197's extra pass with curve weight 2 (SM209 arm C2, one seed) vs next-family Tiny two-head: SM183 + one extra pass (SM197, sm197tth): 732_ref instant +0.0118% [+0.0079, +0.0158], curve -0.0120% [-0.0161, -0.0083]; 732_t24 instant +0.0110% [+0.0073, +0.0150], curve -0.0128% [-0.0170, -0.0090]; decisive_ref instant +0.0131% [+0.0091, +0.0185], curve -0.0083% [-0.0113, -0.0058]
- format cost T24 vs REF (732 set): x1 instant +0.0810% [+0.0739, +0.0884], curve +0.0441% [+0.0339, +0.0536]; x2 instant +0.0805% [+0.0733, +0.0879], curve +0.0437% [+0.0335, +0.0532]; c2 instant +0.0785% [+0.0716, +0.0858], curve +0.0434% [+0.0345, +0.0516]; sm197tth instant +0.0792% [+0.0724, +0.0865], curve +0.0442% [+0.0355, +0.0524]

Training: {"c1": {"status": "complete", "users": 5500, "steps": 2750, "reviews": 222527100, "training_seconds": 2721.8, "reviews_per_second": 81758, "peak_allocated_mib": 8066, "master_sha256": "2ec7f479198fa85fac1a33edb6617cd480851aa60df52015da8252559f25b30d", "base_sha256": "39e59bb35ac528187c902b426da6ae7045e7efd8b192bcddb01bd5a1f83f1326", "curve_loss_weight": null, "speed_ratio_vs_sm197tth": 1.0021}, "x1": {"status": "complete", "users": 5500, "steps": 2750, "reviews": 222527100, "training_seconds": 2742.5, "reviews_per_second": 81141, "peak_allocated_mib": 8066, "master_sha256": "eb2f3992544c48c3deefe84220cd0e16567ba39713d0e29647eb06b53f214905", "base_sha256": "b3146611b6b7b257d9ebf1018fd933210dbb60f627acf9f5962d9c565b5cc893", "curve_loss_weight": 1.0, "speed_ratio_vs_sm197tth": 0.9945}, "x1-s2": {"status": "complete", "users": 5500, "steps": 2750, "reviews": 222527100, "training_seconds": 2730.0, "reviews_per_second": 81513, "peak_allocated_mib": 8066, "master_sha256": "4971018eeeb482fa920bcc3cc56c648bcdaa3ef7785a6eb1c26a849bcb84af22", "base_sha256": "052c00dca5ab27368fb4517a830d5cb18818a7b2000260660790e418ba30c396", "curve_loss_weight": 1.0, "speed_ratio_vs_sm197tth": 0.9991}, "x2": {"status": "complete", "users": 5500, "steps": 2750, "reviews": 222527100, "training_seconds": 2725.5, "reviews_per_second": 81645, "peak_allocated_mib": 8066, "master_sha256": "ec767ed658ed2a50ea134c85e36481c08291452569309e80e3f2985411f2bc33", "base_sha256": "b3146611b6b7b257d9ebf1018fd933210dbb60f627acf9f5962d9c565b5cc893", "curve_loss_weight": 2.0, "speed_ratio_vs_sm197tth": 1.0007}, "x2-s2": {"status": "complete", "users": 5500, "steps": 2750, "reviews": 222527100, "training_seconds": 2711.5, "reviews_per_second": 82069, "peak_allocated_mib": 8066, "master_sha256": "f30f3dde569faf73a5605a8bbffe006a323e39e2474cebb4b7fbf820be55be5b", "base_sha256": "052c00dca5ab27368fb4517a830d5cb18818a7b2000260660790e418ba30c396", "curve_loss_weight": 2.0, "speed_ratio_vs_sm197tth": 1.0059}, "c2": {"status": "complete", "users": 5500, "steps": 2750, "reviews": 222527100, "training_seconds": 2726.9, "reviews_per_second": 81604, "peak_allocated_mib": 8066, "master_sha256": "e7535170f503911f042b54aed98d9f817e15b6da050427200e0fdb3d0f72100b", "base_sha256": "39e59bb35ac528187c902b426da6ae7045e7efd8b192bcddb01bd5a1f83f1326", "curve_loss_weight": 2.0, "speed_ratio_vs_sm197tth": 1.0002}, "sm197tth_reference": {"training_seconds": 2727.4, "reviews_per_second": 81589, "peak_allocated_mib": 8066}}

GPU minutes: 500.9
