# Session models at the shipped state formats (SM186): tables

% change of the review-weighted benchmark LogLoss, paired user bootstrap (2,000 draws), 95% CI; 732 set.

| model | format | head | (a) new vs release, both at format | (b) own format cost (new format vs new REF) | release format cost | budget: new format vs Big int8 (ceiling) | verdict |
|---|---|---|---|---|---|---|---|
| six-layer Tiny two-head with session inputs (SM183) | T24 | curve | -0.028% [-0.046, -0.008] | +0.041% [+0.032, +0.049] | +0.040% [+0.031, +0.048] (growth +0.001%) | +0.694% [+0.521, +0.868] (+1.0%) pass | FITS |
| six-layer Tiny two-head with session inputs (SM183) | T24 | instant | -0.496% [-0.576, -0.418] kept | +0.077% [+0.070, +0.084] | +0.074% [+0.067, +0.082] (growth +0.003%) | +0.248% [+0.149, +0.339] (+1.0%) pass | FITS |
| six-layer Tiny Instant-Only with session inputs (SM183) | T24 | instant | -0.591% [-0.703, -0.486] kept | +0.087% [+0.079, +0.096] | +0.090% [+0.082, +0.099] (growth -0.003%) | +0.076% [-0.047, +0.188] (+1.0%) pass | FITS |
| Small two-head with session inputs (SM185) | F6 | curve | -0.032% [-0.054, -0.013] | +0.035% [+0.027, +0.043] | +0.033% [+0.026, +0.040] (growth +0.002%) | +0.214% [+0.057, +0.372] (+0.5%) pass | FITS |
| Small two-head with session inputs (SM185) | F6 | instant | -0.555% [-0.656, -0.458] kept | +0.055% [+0.050, +0.061] | +0.061% [+0.056, +0.066] (growth -0.006%) | -0.342% [-0.447, -0.252] (+0.5%) pass | FITS |

Report only: new vs release at REF int8 (reproduces SM183 / SM185) and release at format vs Big int8 (reproduces SM164's 732-set cells).

| model | head | new vs release at REF | release format vs Big int8 |
|---|---|---|---|
| six-layer Tiny two-head with session inputs (SM183) | curve | -0.029% [-0.047, -0.008] | +0.722% [+0.548, +0.899] |
| six-layer Tiny two-head with session inputs (SM183) | instant | -0.499% [-0.578, -0.420] | +0.746% [+0.693, +0.802] |
| six-layer Tiny Instant-Only with session inputs (SM183) | instant | -0.589% [-0.699, -0.484] | +0.668% [+0.619, +0.717] |
| Small two-head with session inputs (SM185) | curve | -0.034% [-0.060, -0.014] | +0.246% [+0.088, +0.409] |
| Small two-head with session inputs (SM185) | instant | -0.549% [-0.650, -0.453] | +0.211% [+0.185, +0.238] |
