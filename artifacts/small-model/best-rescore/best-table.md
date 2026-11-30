# Best models on one LogLoss scale (732-user standard set, newer scorer setup)

One scale: label `<tag>/w8+s8hx8@e2s-query`, pool 732 with `sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json` (723 users = the 732 set minus 9 never-fit), flags `--inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets 0,1,3,5,9,16,32,128,300,1000`. Review-weighted benchmark LogLoss over the 716 users that every scored model has (reviews per head: 28,053,335). Lower is better. Instant-Only models never trained the curve head, so their curve is not shown.

| model | role | curve | instant | users | label | source |
|---|---|---|---|---|---|---|
| the show-time big model (SM91s2) | release | 0.297709 | 0.273709 | 716 | `sm91s2-big-release/w8+s8hx8@e2s-query` | `sm187/artifacts/small-model/sm187/gpu/sm187-rows-732.jsonl` |
| the show-time instant-only big model (SM99) | release | – | 0.273413 | 716 | `sm99-big-inst-e2/w8+s8hx8@e2s-query` | `best-rescore/artifacts/small-model/best-rescore/gpu/best-rows-732.jsonl` |
| Small two-head (SM118) | release | 0.298353 | 0.274132 | 716 | `sm118-th-release/w8+s8hx8@e2s-query` | `sm185/artifacts/small-model/sm185/gpu/sm185-rows-732.jsonl` |
| Small Instant-Only (SM113) | release | – | 0.273461 | 716 | `sm113-io-release/w8+s8hx8@e2s-query` | `best-rescore/artifacts/small-model/best-rescore/gpu/best-rows-732.jsonl` |
| the six-layer Tiny two-head model (SM130) | release | 0.299759 | 0.275580 | 716 | `sm130-th-release/w8+s8hx8@e2s-query` | `sm183/artifacts/small-model/sm183/gpu/sm183-rows-732.jsonl` |
| the six-layer Tiny Instant-Only model (SM130) | release | – | 0.275022 | 716 | `sm130-io-release/w8+s8hx8@e2s-query` | `sm183/artifacts/small-model/sm183/gpu/sm183-rows-732.jsonl` |
| the Big cool-down with session inputs (SM187) | session | 0.297654 | 0.272040 | 716 | `sm187-big-ses/w8+s8hx8@e2s-query` | `sm187/artifacts/small-model/sm187/gpu/sm187-rows-732.jsonl` |
| the Small two-head cool-down with session inputs (SM185) | session | 0.298255 | 0.272617 | 716 | `sm185-th-ses/w8+s8hx8@e2s-query` | `sm185/artifacts/small-model/sm185/gpu/sm185-rows-732.jsonl` |
| the Small Instant-Only cool-down with session inputs (SM185) | session | – | 0.271761 | 716 | `sm185-io-ses/w8+s8hx8@e2s-query` | `sm185/artifacts/small-model/sm185/gpu/sm185-rows-732.jsonl` |
| the Small Instant-Only control retrain of SM185 (SM185 control) | control | – | 0.273461 | 716 | `sm185-io-ctl/w8+s8hx8@e2s-query` | `sm185/artifacts/small-model/sm185/gpu/sm185-rows-732.jsonl` |
| the Tiny two-head cool-down with session inputs (SM183) | session | 0.299677 | 0.274199 | 716 | `sm183-th-ses/w8+s8hx8@e2s-query` | `sm183/artifacts/small-model/sm183/gpu/sm183-rows-732.jsonl` |
| the Tiny Instant-Only cool-down with session inputs (SM183) | session | – | 0.273398 | 716 | `sm183-io-ses/w8+s8hx8@e2s-query` | `sm183/artifacts/small-model/sm183/gpu/sm183-rows-732.jsonl` |
| the shipped big model (fork RWKV) | reference | 0.298548 | 0.275125 | 716 | `fork-shipped-big/w8+s8hx8@e2s-query` | `best-rescore/artifacts/small-model/best-rescore/gpu/best-rows-732.jsonl` |
| the big model (1 leak-free epoch) (SM72) | reference | 0.297868 | 0.274715 | 716 | `big-leakfree-1ep/w8+s8hx8@e2s-query` | `best-rescore/artifacts/small-model/best-rescore/gpu/best-rows-732.jsonl` |

Roles: release = shipped in the RWKV family release of 2026-11-28; session = cool-down with session inputs (candidate); control = matched control retrain; reference = older big models.

## Older card rows on the same users (bridge, w8+s8 rows of the older setup)

These models have no rows in the newer setup. Their older show-time rows (w8+s8 state format, same scorer flags except the state format) recomputed on the same users. The checks below show that the state format moves single users by at most about 1e-4 and the review-weighted LogLoss by at most about 4e-6 (0.001%), so these sit on the same scale.

| model | curve | instant | card value (old 722 users) | label | source |
|---|---|---|---|---|---|
| the show-time retrain of the default small model (SM92) | 0.298692 | 0.274404 | 0.300356 / 0.276876 | `sm92-e26-dec1ep32k/w8+s8@e2s-query` | `sm92/artifacts/small-model/sm92/gpu/sm92-inputs.jsonl` |
| the default small model, 25 epochs (SM63) | 0.298743 | 0.275266 | 0.300414 / 0.277718 | `s-w64kd-final-sc-lanes-leakfree-dec25-1ep32k-muon/w8+s8@e2s-query` | `sm31/artifacts/small-model/sm31/gpu/sm31-inputs.jsonl` |
| the Small Instant-Only model (SM98) | – | 0.273718 | – / 0.276191 | `sm98-inst-e35st-st-dec1ep32k/w8+s8@e2s-query` | `sm98/artifacts/small-model/sm98/gpu/sm98-rows.jsonl` |
| the Tiny Instant-Only model (SM101) | – | 0.274238 | – / 0.276720 | `sm101-c1-e38st-st-dec1ep32k/w8+s8@e2s-query` | `sm101/artifacts/small-model/sm101/gpu/sm101-rows.jsonl` |

## Checks: older setup vs this scale (same model)

Old rows on the old 722 users should reproduce the card; the 723rd user (user 4852) explains the offset; old and new rows of the same model should agree per user.

| model | head | card (old, 722 users) | old rows, 722 users | old rows, 723 users | new rows, 723 users | new rows without the 723rd user | max per-user abs. diff old vs new |
|---|---|---|---|---|---|---|---|
| the show-time big model (SM91s2) | curve | 0.299415 | 0.297707 | 0.297707 | 0.297709 | 0.297709 | 3.19e-04 |
| the show-time big model (SM91s2) | instant | 0.276183 | 0.273709 | 0.273709 | 0.273709 | 0.273709 | 6.30e-05 |
| the show-time instant-only big model (SM99) | instant | 0.275894 | 0.273413 | 0.273413 | 0.273413 | 0.273413 | 5.30e-05 |
| Small two-head (SM118) | curve | – | 0.298353 | 0.298353 | 0.298353 | 0.298353 | 1.26e-04 |
| Small two-head (SM118) | instant | – | 0.274131 | 0.274131 | 0.274132 | 0.274132 | 8.20e-05 |
| Small Instant-Only (SM113) | instant | – | 0.273459 | 0.273459 | 0.273461 | 0.273461 | 1.25e-04 |
| the six-layer Tiny two-head model (SM130) | curve | – | 0.299759 | 0.299759 | 0.299759 | 0.299759 | 9.40e-05 |
| the six-layer Tiny two-head model (SM130) | instant | – | 0.275579 | 0.275579 | 0.275580 | 0.275580 | 1.23e-04 |
| the six-layer Tiny Instant-Only model (SM130) | instant | – | 0.275018 | 0.275018 | 0.275022 | 0.275022 | 1.23e-04 |
| the shipped big model (fork RWKV) | curve | 0.300225 | 0.298550 | 0.298550 | 0.298548 | 0.298548 | 3.58e-04 |
| the shipped big model (fork RWKV) | instant | 0.277559 | 0.275124 | 0.275124 | 0.275125 | 0.275125 | 5.50e-05 |
| the big model (1 leak-free epoch) (SM72) | curve | 0.299580 | 0.297869 | 0.297869 | 0.297868 | 0.297868 | 5.44e-04 |
| the big model (1 leak-free epoch) (SM72) | instant | 0.277157 | 0.274715 | 0.274715 | 0.274715 | 0.274715 | 7.50e-05 |
