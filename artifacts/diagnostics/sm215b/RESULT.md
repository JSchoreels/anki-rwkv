# SM215b - re-check of outside PR #6 (opt-in monotone curve) after the author's second commit, CPU only

Done 2026-12-12. PR #6 by mcgrizzz ("Add opt-in non-increasing learned forgetting curve (`monotone_curve`) and
`curve_terms` options"), linked to issue #5, is now marked ready, head `a600f06b` (two commits, base `8a0a6c1b`). The PR
diff was read line by line, applied as text (`gh pr diff 6 | git apply`) onto origin/main `b5a95a2b`, and the applied
files equal the PR head byte for byte (line endings aside). The PR's code is not committed on this branch. The author's
test script was not run; only its `eval_monotone_curve` function was imported, after reading it, as in the first review
(SM215).

**Outcome: the new commit answers all three SM215 requests, every check passes, and the PR was merged** (merge commit
`2da2d07f`, `gh pr merge 6 --merge`). Our follow-up commit on main, `186c0a47`, updates the `ported_files` hash in
`expertium/upstream.json` and adds the two options to `docs/EXPERTIUM_CATCH_UP.md` with credit to mcgrizzz.
`scripts/check.py` passes on main after the follow-up.

Reproduce with `artifacts/diagnostics/sm215b/check_sm215b.py` on a tree with the diff applied (SM215's harness, with the
second commit's option functions and stricter assertions). Outputs: `check.out`, `check-eager.json`, `check-script.json`
(aggregates only), `check-py.out`, `catch-up.out`.

## What the second commit changed

1. **Float32 floor (SM215 request 1): done as asked.** `_monotone_knot_curve` returns
   `torch.maximum(zl + (zr - zl) * frac, zr)`, and the NumPy reference evaluator in `scripts/check_monotone_curve.py`
   has the same line.
2. **Option validation (SM215 request 2): done.** A new `apply_monotone_curve(model, spec)` in
   `scripts/expertium_options.py` accepts `true` (lambda 1e-3), `false` / `null` (nothing), or a dict whose only key is
   `reentry_lambda` (finite, at least 0, not a bool), and rejects anything else and GRU-head models. `apply_curve_terms`
   now also rejects bools, non-finite values and non-dicts. `scripts/gpu_r01_training.py` calls both functions.
3. **Source-watch coverage (SM215 request 3): done.** `scripts/curve_terms.py` is deleted; both functions live in
   `scripts/expertium_options.py`, which `R01SourceWatch` in `scripts/run_gpu_r01.py` already covers.
4. The author's own check script gained a large-residual float32 stress test (residual standard deviation 5 logits,
   every knot and the float32 value just below each knot) and option-validation cases.

Nothing suspicious in the second commit or in the whole diff: no network calls, no subprocess calls, no file writes, no
install steps, no CI or workflow changes, and no change to `scripts/check.py`, `upstream.json` or
`expertium/upstream.json`.

## Check 1 - default off is still bit-identical

PR class vs main's class (loaded side by side from `git show b5a95a2b`), same seed, three real users' batches (2,656
rows, read-only), training mode with dropout and evaluation mode, every loss statistic and every gradient compared with
`torch.equal`. Same result in eager and TorchScript mode.

| Class (preset) | Eager | TorchScript |
|---|---|---|
| `VariantSrsRWKV` iter36, perturbed weights | identical | identical |
| `VariantSrsRWKV` iter36, trained checkpoint (E89, 192,800 parameters, loads strictly) | identical | identical |
| `VariantSrsRWKV` iter36, distillation (KD) path | identical | identical |
| `VariantSrsRWKV` iter36, `curve_terms` set explicitly to the defaults | identical | identical |
| `VariantSrsRWKV` w64-sequential (GRU head) | identical | identical |
| `VariantSrsRWKV` w80 (GRU head, interleaved) | identical | identical |

State_dict keys, shapes and initial values are equal for all three presets.

## Check 2 - the opt-in path

Four curve sets: 256 random mixtures with random residuals (standard deviation 1 logit, 64 of them pushed to the
1 - 1e-5 recall ceiling), the same with a zero residual, the same with residuals five times larger (the author's stress
level), and 820 real curves of the trained iter36 checkpoint. Grid: 4,292 delays from 0 s to 1e11 s including every
knot, every knot times (1 +- 1e-6), and 1 day +- 1 s.

- **Non-increasing, now bit for bit in float32: 0 upward steps** in the logit and in the probability, on all four sets,
  eager and TorchScript (SM215 had found 7 upward steps of at most 2.4e-7 logit in the stress set without the floor).
  The PR's values equal SM215's floor version bit for bit on every set.
- The PR's NumPy reference is non-increasing on the same grid (0 upward steps on all sets) and matches the torch path
  within 2.7e-6 in probability.
- Unchanged from SM215 (same numbers): clamps below the first knot and above the last knot, the expm1 knot logit within
  1.2e-6 of a float64 reference on real curves, the knot curve vs the continuous mixture (up to 0.021 in probability below
  1 day, 0.0007 from 1 day on, for the 64-knot iter36 model), `get_loss` with the option on (finite loss and gradients,
  gradients into `w_linear` and `ahead_linear`), zero penalty on a fresh model, and the `curve_terms` decomposition.
- **Option validation:** `false`, `null`, `true`, `{}` and `{"reentry_lambda": 0}` behave as documented; a misspelled
  key, a negative, NaN, infinite, bool or text lambda, a bare number, the string `"true"`, a list, and a GRU-head model
  are all rejected; for `curve_terms` a misspelled key, a bool, NaN, text, `true` and a list are rejected. One small
  leniency remains: a numeric string such as `"0.5"` is accepted as a number (harmless).

## Check 3 - our repository checks

- `scripts/check.py` passes on the PR tree (45 s) and on main after the merge and our follow-up commit.
- `scripts/check_expertium_catch_up.py`: 0 failed; all 33 recorded values are equal to a run on clean main
  `b5a95a2b` on the same machine. (The committed `artifacts/expertium-catch-up/check-cpu.json` holds slightly different
  CatchUp w80 losses, 2.2026 vs 2.2030 for the first update, on both main and the PR tree: that file is older than the
  current machine state and is not affected by the PR. It was not changed.)
- **Indicative CPU speed** (2 threads, forward and backward of three batches, 10 timed repeats, median): option off vs
  main 1.04x the time in eager mode and 0.96x in TorchScript mode, option on 1.03x and 0.94x: equal within noise, as in
  SM215.

## What remains after the merge (unchanged from SM215, not blocking)

1. **Big training tree.** Big trains in the `*-run` tree lineage (the `fork` architecture with `stream_major`), where the
   diff does not apply; a port must define how `curve_terms` combines with `curve_loss_weight` and `instant_loss_weight`,
   and re-run check 1 on the `fork` class.
2. **The flag is not saved with the checkpoint**, so scorers and exports would silently use the old curve.
3. **Scorer support** (`scripts/small_model_heldout.py` `fork::` path, gated by the saved flag).
4. **Fork runtime and export**, only if a monotone model ships: a third curve path in `predict_curve`, the exporter flag,
   the packaged NumPy reference and a Rust parity test.
