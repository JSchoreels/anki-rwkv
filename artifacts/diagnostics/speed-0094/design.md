# Speed checks 0094: F22 longer exactness check

Requested on 2026-12-09 after speed checks 0093 ([RESULT](../speed-0093/RESULT.md)). Report only: nothing here changes a default, a recipe or a production config. Ledger: row F22 and the dated note in [docs/GPU_OPTIMIZATIONS.md](../../../docs/GPU_OPTIMIZATIONS.md).

## Question

F22 is the existing trainer option `"nondeterministic": true`, i.e. `torch.use_deterministic_algorithms(False)` (read by `scripts/expertium_decay.py`), track suffix `-F22`. Speed checks 0093 found it 10.67% faster on the six-layer Tiny two-head with session inputs (SM183) and 8.61% faster on the Small two-head with session inputs (SM185), with bit-identical weights after the first 100 users. Before it can become the default, does it stay bit-identical over a much longer stretch, on all three sizes? A rare operation (scatter or index-add style atomics on an unusual user or shape) might be exact only in deterministic mode.

## Runs

All on the run tree `C:/Users/jonat/workspace/wt/speed-run` (`cd220759`, the trainer of SM183/SM185/SM187/SM208, unchanged; `exact_run.py` refuses a moved or dirty tree). Arm C = exact (production options), arm N = F22 (the same options plus `nondeterministic: true`). Everything else is the source folder's: start weights, optimizer state, LR position, seeds, KD replay targets, carried state, session inputs, neighbour deleted cards, memory fraction 0.8.

| Model | Recipe | Stretch | Arms run | Exact reference | GPU minutes (expected) |
|---|---|---|---|---|---|
| Big two-head with session inputs | SM187 epoch (`sm208-big-ctlcheck` folder = SM187's, fresh AdamW, warmup 200) | first 400 users of the epoch order, 1,958 updates, 28.9M reviews | N only | SM208's G1 reproduction (`wt/sm179-run/.../sm208-big-ctlcheck`, deterministic, 12-08, PASS vs SM187) and SM187's epoch itself, both at `users-00400`, plus their `users-00050` .. `users-00350` snapshots | ~35 |
| Six-layer Tiny two-head with session inputs | SM183 pass 2 | first 1,200 users of the recorded pass-2 order, 3,199 updates, 83.6M reviews | N (C optional, speed only) | the recorded SM183 pass 2: its first 3,199 updates and its `users-01200` snapshot (also `users-00400`, `users-00800`) | ~25 (+25) |
| Small two-head with session inputs | SM185 pass 2 | first 400 users, 954 updates, 24.2M reviews | C and N | the recorded SM185 pass 2 (`users-00400`, first 954 updates) and arm C | ~2 x 16 |

- **Tiny goes to 1,200 users, not 1,000:** the recorded run snapshotted every 400 users, so 1,200 is the first point past 1,000 where its weights and optimizer state exist for a bit-exact comparison. Reusing the recorded run as the reference halves the cost, as allowed.
- **Tiny and Small** train a prefix of the source pass (`rows[:N]`, `lr_resume` with `segment: true`: same LR at every update, the speed-0093 method whose 100-user runs matched the recorded updates). The run ends exactly where the recorded run took its snapshot, so the run's final `master.pth` / `optimizer.pth` are compared with that snapshot.
- **Big cannot be a prefix:** its LR schedule spans the whole epoch's reviews. The run uses the full epoch protocol; a watcher thread in `exact_run.py` writes `control/STOP` as soon as `snapshots/users-00400/snapshot.json` exists, and the trainer stops at the next user boundary (the SM208 G1 method). The comparison point is that snapshot.
- **Smokes first:** one trainer smoke per run (2 users x 512 reviews, scratch copy). A failed smoke or run marks that run failed (`gpu/fail-<model>-<arm>`); the other models go on.
- **Order:** Big N, Tiny N, Small C, Small N, then Tiny C only if the GPU minutes used + 28 <= 150. Budget about 2 hours, hard cap 180 GPU minutes (`BUDGET_TOTAL`).
- **Reboots:** no resume inside a run (a resumed run would split its update log across attempts). A run cut by a reboot is moved aside to `<folder>.aborted-K` and restarted from its start; finished runs and smokes are skipped.

## Pass condition (`exact_check.py`, CPU)

Per model, F22 PASSES when, against every exact reference: every update of the stretch is identical (step, user, offset, reviews, seed, loss, gradient norm, curve and instant labels, LR; exact float equality), the run has exactly that many updates up to the comparison point, the snapshot counters and done users agree, and every `master.pth` tensor and every `optimizer.pth` tensor or value is identical (same dtype, shape, `torch.equal`), at the comparison point and at every intermediate snapshot both sides have. Otherwise FAIL, with the first differing update (index, step, user, fields).

`exact_check.py selftest` (run by the launcher before any GPU step) checks the comparators on known answers: SM208's G1 equals SM187 at all 8 Big snapshots and 1,958 updates; speed-0093's 100-user Tiny F22 and exact runs equal the recorded first 251 updates; its TF32 run differs from update 1; two different snapshots differ.

## Speed

- **Small:** F22 vs the exact arm of the same session (`result.json` reviews/s, one run each; not a replicated-block measurement).
- **Tiny and Big:** F22 vs the reference's own update log over the same updates (reviews of updates 1..K-1 over the host time from the start of update 1 to the start of update K), computed the same way on both sides. The references ran on other days (Tiny 11-28, Big 12-08), so this is indicative only; the replicated measurement is speed-0093's. If the optional Tiny exact arm runs, Tiny also gets a same-session comparison.
- One-pass / one-epoch time and 10-epoch time at both speeds.

## Not covered

- No held-out scoring: identical weights make it unnecessary; any FAIL would need a separate tolerance study.
- One run per arm: a PASS shows these stretches are exact on this GPU, driver and PyTorch (2.9.1+cu128, RTX 5080); it does not prove every possible user or shape is.
- Full cool-downs and the scorer path in non-deterministic mode are not run.
