# Speed checks 0093: F05 on today's trainer, precision screen, F22 re-measure

Requested by the user on 2026-12-08 ("Design, prove on CPU, and queue ... a few hours of GPU speed checks"). Report-only: nothing here changes a default or the production recipe. Ledger rows: F05, F22, F94 (TF32), F95 (BF16 autocast) in [docs/GPU_OPTIMIZATIONS.md](../../../docs/GPU_OPTIMIZATIONS.md).

## The configuration timed

- **Tiny:** the six-layer Tiny two-head with session inputs, SM183 pass-2 recipe (`wt/sm179-run/artifacts/small-model/sm183-th-ses-p2`): `w64-c1-d2p1u1`, track `E89-F65e-F77a`, KD replay targets from the SM91s2 Big teacher, strided state carry, 32,768-review windows, one window per update, Muon `expertium-iter53`, show-time intervals, `gpu_memory_fraction` 0.8. Recorded speed 64,479 reviews/s, peak allocated 4,226 MiB.
- **Small** (budget permitting, queued after Tiny): Small two-head with session inputs, SM185 pass-2 recipe (`sm185-th-ses-p2`, `w64`), 28,684 reviews/s.
- **Code:** run tree `C:/Users/jonat/workspace/wt/speed-run` = `cd220759`, the trainer of SM183/SM185/SM207/SM208, **unchanged** (`speed_run.py` refuses a dirty or moved tree). Every arm is applied from outside the tree by `speed_run.py`.
- **Precision today:** the trainer keeps an FP32 master and computes in a **BF16 child** (`config.DTYPE = "bfloat16"`, `copy_downcast_`), with float32 matmul precision `highest` and TF32 off. Only the output-head linears (`DTYPE_EXCLUDE`: w/s/d/k/p/ahead linears) and the GRU head stay FP32, plus the loss. So "BF16 autocast" can only move those FP32 islands; most of the model is BF16 already.
- **Why speed is host-bound** (SM183 pass 2, 22,078 updates): summed host dispatch 8,748 s, summed GPU span 8,877 s, training 9,025 s, preparation queue wait 0.0 s; mean GPU power 87 W of 400 W. The GPU span tracks the host dispatch update by update (median 474 vs 475 ms on full 32,768-review windows), as F72 found on R01.

## F05: CUDA Graphs (proved on CPU, no GPU run)

- **Code:** option `dynamic_graphs` (`scripts/gpu_batch1.DynamicGraphs` + `scripts/gpu_optimizations.GraphTrainingAdapter`, wired in `scripts/gpu_r01_training.py`).
- **Refused by today's path, twice:** `scripts/expertium_options.CatchUp` raises on `dynamic_graphs` with an architecture variant or distillation (`NOT_WITH_VARIANTS`), and `scripts/state_carry_train.validate_options` lists it as a clash with state carry.
- **Wrong loss even if allowed:** `GraphTrainingAdapter` recompiles `SrsRWKV._get_loss` of the base model; production runs `VariantSrsRWKV._get_loss_variant` with KD replay mixing (`kd_mix`) and the carried-state streams (`StateCarry`, a per-user table re-allocated at each user).
- **No replay possible:** `f05_shape_audit.py` prepares, on the CPU with the production preparation code, the first 300 users of the Tiny pass 2 and records the exact key DynamicGraphs caches on. Result ([f05-shape-audit-300.json](f05-shape-audit-300.json)): 717 updates, **717 distinct keys, 0 second-use hits** (unbounded or one-graph limit); all 417 full 32,768-review windows are distinct. The update sequence (user, offset, reviews) equals the recorded run's first 717 updates.
- **What a working F05 would need** (not small, not done): fixed-shape capture through padded shape buckets (non-exact reduction order; R01's bucket audit already showed +9.9% padding still gave 166 keys of 167), a graph-safe variant loss with a static KD-target buffer, a static per-user carry table (lookups by `searchsorted` into a fixed-size universe), static dropout seeding, and removal of both guards. Then an exactness check against eager on the same padded shapes.

## Arms (each one process per run, `speed_run.py`)

| Arm | Track folder | What changes |
|---|---|---|
| C | `E89-F65e-F77a` | nothing: production options (exact control) |
| T | `E89-F65e-F77a-TF32` | `torch.backends.cuda.matmul.allow_tf32 = cudnn.allow_tf32 = True`, `set_float32_matmul_precision("high")` (F94) |
| A | `E89-F65e-F77a-BF16AC` | `CatchUp.loss` (student forward + loss) under `torch.autocast("cuda", torch.bfloat16)`; backward and optimizer outside (F95) |
| N | `E89-F65e-F77a-F22` | `"nondeterministic": true` (F22, the existing opt-in; `torch.use_deterministic_algorithms(False)`) |

Extra cheap check (the brief allows two, one is used): **F22**, because the ledger measured +46.29% on R01 Expertium (iteration 0011, before the exact kernels), it needs no code (`expertium_decay.py` reads the option) and it has never been timed on this path. No second check: no other ledger entry shows a likely gain over 3% at low risk on a host-bound path without new code.

## Runs

- **Unit:** the first 100 users of the source pass-2 order (Tiny and Small: 6,331,405 reviews), from the source's start weights and optimizer state, at the same LR position (`lr_resume` with `segment: true`: same total and offset, checked on CPU: the first three LRs equal the recorded ones bit for bit), same seeds, same KD replay targets, carried state. About 100 s (Tiny) / 220 s (Small) of training per run.
- **Smokes first:** one trainer smoke per arm and model (2 users x 512 reviews, scratch copy). A failed control smoke stops the launcher; a failed candidate smoke marks that arm failed and the others go on.
- **Timing blocks** (one `r01_queue.py --timing` ticket each, exclusive GPU, system CPU <= 10% before a block for at most 10 minutes): Tiny 6 blocks, Small 4 blocks; each block runs C, T, A, N once in an order rotated by block (C T A N, T A N C, A N C T, N C T A, ...).
- **Quick held-out:** block-1 checkpoint of every arm, 150 users of the 732 set (stratified prefix), fp32 variant, show-time inputs (`e2s-query`), neighbour deleted cards, the SM207 scorer tree `wt/sm195-run` (`7b7a86c7`).
- **Expected GPU minutes:** smokes ~20, Tiny blocks ~60, Small blocks ~75, held-out ~45: about 200 minutes; hard cap 360.

## Checks and read-out (`speed_report.py`, CPU)

- **Exactness (control):** every control replica has the same final weight hash and identical updates (loss, gradient norm, labels, LR); the control's updates equal the source run's first updates bit for bit (anchor, like SM208's G1).
- **Candidates:** same weights as control or not, first differing update, max |loss difference|, end-of-run train loss (label-weighted mean over the run and over its last fifth) in % vs control, held-out curve/instant LogLoss % vs control with a user-bootstrap 95% CI.
- **Speed:** `scripts/r01_replicate_stats.analyse` of the main checkout, per candidate vs the control runs of the same blocks: trimmed 5-MAD per-update gain, t 95% CI, calibrated SD 1.01%, one-sided 95% lower bound. Plus geometric-mean reviews/s, the 8k-user 10-epoch ETA, peak allocated/reserved MiB, mean and busy-median GPU power (`gpu_power.jsonl`, `power_summary.json`).
- **Not a validation:** 100 training users, one seed per arm, 150 held-out users. A tolerance-track decision would need the seed-gated screen of the accuracy loop.
