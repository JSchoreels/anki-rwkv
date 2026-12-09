# Speed checks 0094: F22 longer exactness check

F22 = `"nondeterministic": true` (`torch.use_deterministic_algorithms(False)`), run tree `wt/speed-run` (`cd220759`, unchanged). PASS = every update of the stretch (loss, gradient norm, labels, LR, user, offset, seed) and every master/optimizer tensor at the comparison point identical to the exact reference. See `design.md`.

| Model | Stretch | F22 vs reference | Verdict | First differing update | F22 reviews/s | Reference reviews/s | Change |
|---|---|---|---|---|---|---|---|
| Big two-head with session inputs (SM187 recipe) | 400 users, 1,958 updates | N vs recorded: identical, N vs SM187: identical | **PASS** | — | 16,263 | 15,237 (reference run of 2026-12-08, update log) | +6.73% |
| six-layer Tiny two-head with session inputs (SM183 recipe) | 1,200 users, 3,199 updates | N vs recorded: identical, C vs recorded: identical, N vs C: identical | **PASS** | — | 71,393 | 64,362 (exact arm, same session) | +10.92% |
| Small two-head with session inputs (SM185 recipe) | 400 users, 954 updates | N vs recorded: identical, C vs recorded: identical, N vs C: identical | **PASS** | — | 30,718 | 28,175 (exact arm, same session) | +9.03% |

One-epoch time at these speeds (Tiny/Small: one 8k-user pass of 581.9M reviews; Big: one epoch of 370.3M reviews):

- Big two-head with session inputs (SM187 recipe): F22 6.3 h vs 6.8 h; 10 epochs 63.2 h vs 67.5 h.
- six-layer Tiny two-head with session inputs (SM183 recipe): F22 2.3 h vs 2.5 h; 10 epochs 22.6 h vs 25.1 h.
- Small two-head with session inputs (SM185 recipe): F22 5.3 h vs 5.7 h; 10 epochs 52.6 h vs 57.4 h.
