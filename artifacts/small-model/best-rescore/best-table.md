# Best models on one LogLoss scale (732-user standard set, newer scorer setup)

One scale: label `<tag>/w8+s8hx8@e2s-query`, pool 732 with `sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json` (723 users = the 732 set minus 9 never-fit), flags `--inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets 0,1,3,5,9,16,32,128,300,1000`. Review-weighted benchmark LogLoss over the 723 users that every scored model has (reviews per head: 30,479,310). Lower is better. Instant-Only models never trained the curve head, so their curve is not shown.

| model | role | curve | instant | users | label | source |
|---|---|---|---|---|---|---|
| the show-time big model (SM91s2) | release | pending | pending | 0 | `sm91s2-big-release/w8+s8hx8@e2s-query` | `sm187/artifacts/small-model/sm187/gpu/sm187-rows-732.jsonl` |
| the show-time instant-only big model (SM99) | release | pending | pending | 0 | `sm99-big-inst-e2/w8+s8hx8@e2s-query` | `best-rescore/artifacts/small-model/best-rescore/gpu/best-rows-732.jsonl` |
| Small two-head (SM118) | release | 0.301981 | 0.278625 | 723 | `sm118-th-release/w8+s8hx8@e2s-query` | `sm185/artifacts/small-model/sm185/gpu/sm185-rows-732.jsonl` |
| Small Instant-Only (SM113) | release | pending | pending | 0 | `sm113-io-release/w8+s8hx8@e2s-query` | `best-rescore/artifacts/small-model/best-rescore/gpu/best-rows-732.jsonl` |
| the six-layer Tiny two-head model (SM130) | release | 0.303390 | 0.280071 | 723 | `sm130-th-release/w8+s8hx8@e2s-query` | `sm183/artifacts/small-model/sm183/gpu/sm183-rows-732.jsonl` |
| the six-layer Tiny Instant-Only model (SM130) | release | – | 0.279512 | 723 | `sm130-io-release/w8+s8hx8@e2s-query` | `sm183/artifacts/small-model/sm183/gpu/sm183-rows-732.jsonl` |
| the Big cool-down with session inputs (SM187) | session | pending | pending | 0 | `sm187-big-ses/w8+s8hx8@e2s-query` | `sm187/artifacts/small-model/sm187/gpu/sm187-rows-732.jsonl` |
| the Small two-head cool-down with session inputs (SM185) | session | 0.301879 | 0.277095 | 723 | `sm185-th-ses/w8+s8hx8@e2s-query` | `sm185/artifacts/small-model/sm185/gpu/sm185-rows-732.jsonl` |
| the Small Instant-Only cool-down with session inputs (SM185) | session | – | 0.276232 | 723 | `sm185-io-ses/w8+s8hx8@e2s-query` | `sm185/artifacts/small-model/sm185/gpu/sm185-rows-732.jsonl` |
| the Small Instant-Only control retrain of SM185 (SM185 control) | control | – | 0.277954 | 723 | `sm185-io-ctl/w8+s8hx8@e2s-query` | `sm185/artifacts/small-model/sm185/gpu/sm185-rows-732.jsonl` |
| the Tiny two-head cool-down with session inputs (SM183) | session | 0.303303 | 0.278674 | 723 | `sm183-th-ses/w8+s8hx8@e2s-query` | `sm183/artifacts/small-model/sm183/gpu/sm183-rows-732.jsonl` |
| the Tiny Instant-Only cool-down with session inputs (SM183) | session | – | 0.277866 | 723 | `sm183-io-ses/w8+s8hx8@e2s-query` | `sm183/artifacts/small-model/sm183/gpu/sm183-rows-732.jsonl` |
| the shipped big model (fork RWKV) | reference | pending | pending | 0 | `fork-shipped-big/w8+s8hx8@e2s-query` | `best-rescore/artifacts/small-model/best-rescore/gpu/best-rows-732.jsonl` |
| the big model (1 leak-free epoch) (SM72) | reference | pending | pending | 0 | `big-leakfree-1ep/w8+s8hx8@e2s-query` | `best-rescore/artifacts/small-model/best-rescore/gpu/best-rows-732.jsonl` |

Roles: release = shipped in the RWKV family release of 2026-11-28; session = cool-down with session inputs (candidate); control = matched control retrain; reference = older big models.

## Older card rows on the same users (bridge, w8+s8 rows of the older setup)

These models have no rows in the newer setup. Their older show-time rows (w8+s8 state format, same scorer flags except the state format) recomputed on the same users. The checks below show that the state format moves no user's LogLoss measurably, so these sit on the same scale.

| model | curve | instant | card value (old 722 users) | label | source |
|---|---|---|---|---|---|
| the show-time retrain of the default small model (SM92) | 0.302318 | 0.278900 | 0.300356 / 0.276876 | `sm92-e26-dec1ep32k/w8+s8@e2s-query` | `sm92/artifacts/small-model/sm92/gpu/sm92-inputs.jsonl` |
| the default small model, 25 epochs (SM63) | 0.302373 | 0.279740 | 0.300414 / 0.277718 | `s-w64kd-final-sc-lanes-leakfree-dec25-1ep32k-muon/w8+s8@e2s-query` | `sm31/artifacts/small-model/sm31/gpu/sm31-inputs.jsonl` |
| the Small Instant-Only model (SM98) | – | 0.278210 | – / 0.276191 | `sm98-inst-e35st-st-dec1ep32k/w8+s8@e2s-query` | `sm98/artifacts/small-model/sm98/gpu/sm98-rows.jsonl` |
| the Tiny Instant-Only model (SM101) | – | 0.278740 | – / 0.276720 | `sm101-c1-e38st-st-dec1ep32k/w8+s8@e2s-query` | `sm101/artifacts/small-model/sm101/gpu/sm101-rows.jsonl` |

## Checks: older setup vs this scale (same model)

Old rows on the old 722 users should reproduce the card; the 723rd user (user 4852) explains the offset; old and new rows of the same model should agree per user.

| model | head | card (old, 722 users) | old rows, 722 users | old rows, 723 users | new rows, 723 users | new rows without the 723rd user | max per-user abs. diff old vs new |
|---|---|---|---|---|---|---|---|
| Small two-head (SM118) | curve | – | 0.300016 | 0.301980 | 0.301981 | 0.300016 | 1.26e-04 |
| Small two-head (SM118) | instant | – | 0.276599 | 0.278623 | 0.278625 | 0.276601 | 8.20e-05 |
| the six-layer Tiny two-head model (SM130) | curve | – | 0.301416 | 0.303389 | 0.303390 | 0.301417 | 9.40e-05 |
| the six-layer Tiny two-head model (SM130) | instant | – | 0.278049 | 0.280070 | 0.280071 | 0.278050 | 1.23e-04 |
| the six-layer Tiny Instant-Only model (SM130) | instant | – | 0.277490 | 0.279508 | 0.279512 | 0.277494 | 1.23e-04 |
