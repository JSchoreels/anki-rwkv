# SM212: interp() upper clamp (outside PR #4)

Question: does the PR's change to `interp()` (clamp `label_elapsed_seconds` to `point_space[-1]` and `right_idx` to `num_points - 1`) leave every in-range result bit-identical, and does it matter for our data? The PR branch was not checked out or run; its 4-line diff (`gh pr diff 4`) was applied as text to a scratch worktree of origin/main (commit 2efb1430). `check_sm212.py` in this folder reproduces the numbers below (CPU only, torch 2.9.1).

## Verdict

The change is bit-identical on everything that can occur in our pipelines and costs nothing on the in-range path. It only changes what happens above the top knot, where the old code crashed. It is a safe robustness fix, but it is not an accuracy change (0% effect on every score), and it does touch files whose hashes are pinned (see "Tests").

## Bit-identical check (step 2)

Grid: every knot, the float32 value just below and just above every knot, midpoints between knots, 0, 0.5, 1, 1.5, 2, 59, 60.5, 3600, 86400, 86400.5, 1e6, 1e7, 3.15e8 s, 20,000 log-uniform values up to the top knot, 2,000 fractional values in 0 to 100 s, and the top knot itself (about 22,300 to 22,500 values per class, only values at or below the top knot are fed to the old code). Logits are random normal, with two scales (1 and 5), plus float64 labels. Result of `torch.equal(old, new)`:

| Class | Eager (`PYTORCH_JIT=0`) | TorchScript path |
|---|---|---|
| `rwkv.SrsRWKV` (128 knots) | yes | yes (scripted) |
| `rwkv.SrsRWKVRnn` | yes | yes (plain nn.Module in the repo, so the same code runs) |
| `expertium.SrsRWKV` (64 knots) | yes | yes (scripted) |
| `expertium.SrsRWKVRnn` | yes | yes (plain nn.Module in the repo) |

The top knot is 1,318,815,744 s, which is 41.79 years, for both families (it does not depend on the number of knots).

## Above the top knot, +inf, NaN (step 2)

| Input | Old code | New code |
|---|---|---|
| 1.0001 x top knot, 1e10 s | raises (eager: `IndexError: index 128 (or 64) is out of bounds`; TorchScript: `RuntimeError` from the interpreter) | returns exactly the value at the top knot (checked with `torch.equal`) |
| +inf | raises, same as above | returns the top-knot value |
| NaN | raises (searchsorted places NaN after all knots, so the index is `num_points`) | returns NaN (the clamps pass NaN through; no exception) |

Note that on CPU the old code raises a clean error; on CUDA the same out-of-bounds `gather` would be a device-side assert that kills the context, so the guard matters more there. NaN now propagates silently to the loss instead of crashing, which is a mild behaviour change (a NaN label would previously have stopped the run).

## Real-data exposure (step 3)

Source: `data/anki-revlogs-10k-original-20261011/revlogs` (read-only, columns `card_id` and `elapsed_seconds` only, aggregate numbers only). The label of a review is the `elapsed_seconds` of the next review of the same card, so every non-first review of a card is one label (this matches `rwkv/data_processing.get_rwkv_data`).

| Pool | Users | Labelled reviews | Max interval | Reviews above the top knot |
|---|---|---|---|---|
| 732 pool (validation users with id below 5000, from `run.json`) | 732 | 42,731,403 | 395,536,858 s = 12.53 years | 0 |
| All users with id below 5000 (superset of the 2,225 decisive pool) | 4,999 | 310,050,234 | 13.06 years | 0 |
| All 10,000 users | 10,000 | 632,109,498 | 19.64 years | 0 |

So no review in any scoring or training pool reaches the top knot (the longest interval is about half of it), and the clamp changes no score or loss: 0% effect. Donation datasets were not scanned. The clamp only matters for inference on a collection with an interval above 41.8 years (impossible with real Anki data) or for NaN or inf inputs.

## Other copies of the same gap (step 4, not edited)

All of these use `np.searchsorted` followed by an index at `right` without a clamp, so each has the same upper-bound gap (an `IndexError` above the top knot):

- `release/package/big/reference/small_model_numpy.py:219`, `release/package/w64/reference/small_model_numpy.py:219`
- `release/package/big/reference/small_model_recurrent.py:212` (`points[right]` on the next lines), and `release/package/w64/reference/small_model_recurrent.py` (same code)
- `artifacts/models/{sm36,sm40v2,sm55,sm56,sm72,sm72e20,sm72e25}/reference/small_model_numpy.py:219`
- `scripts/fast_evaluation.py:486` calls the model's `interp` (patched by the PR), so it needs no change.
- `expertium/model/variant_model.py` and `variant_rnn.py` define `point_spread` but have no `interp` of their own (they use the parent's).

The fork's Rust runtime (`C:/Users/jonat/workspace/anki`, branch main) has no such gap: `rslib/src/rwkv/engine.rs` `predict_curve` (line about 6542) evaluates only the forgetting-curve mixture (`0.9^(t/s)`, no index lookup), and the `ahead_logits` vector is stored but never interpolated there, so there is no `searchsorted` equivalent to guard. The old release worktrees under `anki/.local/` are copies of the same Rust.

## Tests (step 5)

The repo has no `tests/` directory. The checks that exercise these files on the patched worktree, CPU only:

- `scripts/check.py`: fails as-is on the patched tree with `AssertionError: rwkv/model/srs_model_rnn.py`. Reason: `upstream.json` pins the SHA-256 of the upstream-vendored `rwkv/model/srs_model.py` and `rwkv/model/srs_model_rnn.py` as unmodified upstream files, and `expertium/upstream.json` pins the two `expertium/model/srs_model*.py` files. The PR changes all four, so adopting it also needs four updated hashes (and the two rwkv files moved to the `adapted` list with an adaptation note, since they stop being upstream copies). With the hashes updated temporarily in the scratch tree (not committed), `scripts/check.py` passes completely (finite float32 and bfloat16 training updates, strict recurrent load, 3 CPU recurrent steps). Unpatched origin/main passes it.
- `scripts/check_expertium_catch_up.py` (uses the patched `expertium.model.srs_model*`): 0 failed.

## Files

`check_sm212.py` (`interp --mode eager|script`, `data --users 732|lt5000|all`), this file. The four source files carry the PR's change unchanged.
