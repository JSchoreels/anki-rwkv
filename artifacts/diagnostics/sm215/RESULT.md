# SM215 - review of outside draft PR #6 (opt-in monotone curve), CPU only

Done 2026-12-10. PR #6 by mcgrizzz ("Add opt-in non-increasing learned forgetting curve (`monotone_curve`) and
`curve_terms` options"), linked to issue #5. State: **draft**, one commit `d39b166f`, based on `8a0a6c1b` (before the
PR #4 merge). It merges cleanly into origin/main `067fbdd4`. Nothing was merged, approved, commented or changed on the
PR. The PR's code is not committed on this branch: it was applied as text (`gh pr diff 6 | git apply`) into the scratch
worktree after every line was read, and the applied files equal the PR head byte for byte (line endings aside).
Reproduce checks 1 and 2 (and the timing) with `artifacts/diagnostics/sm215/check_sm215.py` on a tree with the diff
applied; outputs `check.out`, `check-eager.json`, `check-script.json` (aggregates only, no per-user data).

## Verdict

**Merge with a follow-up commit from us (as for PR #4), once the author marks it ready.** The code is safe on main as an
opt-in option: with the options unset every touched class is bit-identical to main, in eager and TorchScript mode, and
the speed is unchanged. The opt-in path does what it claims, except for a float32 rounding detail at the knots that a
one-line follow-up removes. Merging into main is, however, **not enough for the next from-scratch Big training**: Big
trains in the `*-run` tree lineage (the `fork` architecture), where this diff does not apply, and neither our scorer nor
the fork runtime can evaluate a monotone-curve model yet. Those are separate steps, listed below.

## Is anything suspicious in the diff?

No. The diff touches 5 files: `expertium/model/variant_model.py` (the curve and the loss weights),
`scripts/gpu_r01_training.py` (11 lines of option wiring), `scripts/gpu_r01_prefetch.py` (two keys added to the
option allowlist), and two new files, `scripts/curve_terms.py` (21 lines that set three model attributes) and
`scripts/check_monotone_curve.py` (the author's NumPy reference and test). There are no network calls, no subprocess
calls, no file writes, no install steps, no CI or workflow changes, and no change to `scripts/check.py`, `upstream.json`
or `expertium/upstream.json`. The author's test script was not run as such; only its `eval_monotone_curve` function
was imported, after reading it, to compare it with the torch path.

## Check 1 - default off is bit-identical: yes, for every class and mode tested

The PR adds Python attributes only (one bool, four floats), no parameters or buffers. For the three variant presets
that main can build, the PR class and main's class (loaded side by side from `git show 067fbdd4`) were built from the
same seed and compared with `torch.equal`:

| Class (preset) | Eager | TorchScript |
|---|---|---|
| `VariantSrsRWKV` iter36 (mixture + residual), perturbed weights | identical | identical |
| `VariantSrsRWKV` iter36 with a trained checkpoint (E89 `master.pth`, 192,800 parameters) | identical | identical |
| `VariantSrsRWKV` iter36, distillation (KD) path | identical | identical |
| `VariantSrsRWKV` iter36, `curve_terms` set explicitly to the defaults 0.5 / 0.5 / 1.0 | identical | identical |
| `VariantSrsRWKV` w64-sequential (GRU head, no residual) | identical | identical |
| `VariantSrsRWKV` w80 (GRU head, interleaved) | identical | identical |

"Identical" means: the same state_dict keys, shapes and initial values; every field of the loss statistics (loss,
per-row losses, `p_curve`, `p_imm`, weights, counts) and every parameter gradient equal with `torch.equal`, on three
real users' batches (read-only, 2,656 rows in all), in training mode with dropout and in evaluation mode. The trained
checkpoint loads strictly into the PR class. `scripts/check_expertium_catch_up.py` gives the same 32 values on the PR
tree as on main.

Not covered: the `fork` architecture that trains Big (SM187's class) is not on main, so it could not be built here. The
recurrent classes (`VariantSrsRWKVRnn`, `SrsRWKVRnn`) and the vendored `SrsRWKV` files are not touched by the PR.

## Check 2 - the opt-in path: claims verified, with one rounding detail

Curves tested: 256 random mixtures (including 64 with recall pushed to the 1 - 1e-5 ceiling, where the float32 logit
cancels) with large random residuals (standard deviation 1 logit, a stress test), the same mixtures with a zero
residual, and 820 real curves from the trained iter36 checkpoint on a real user. The grid has 4,292 delays from 0 s to
1e11 s, including every knot, every knot times (1 +- 1e-6), and 1 day +- 1 s. Results are the same in eager and
TorchScript mode.

- **Non-increasing.** Real curves: 0 upward steps (374 of the 820 curves had knot rises that the projection removed).
  Zero residual: 0 upward steps. Stress test: 7 upward steps out of about 1.1 million, all below 1 day, all exactly at a
  knot (the interpolation at the end of one segment rounds a little below the next knot's value), the largest
  2.4e-7 logit. So the claim "cannot bend upward for any t" holds mathematically and on real curves, but not bit for bit
  in float32. **Follow-up fix (checked):** floor the interpolated value at the right knot,
  `torch.maximum(zl + (zr - zl) * frac, zr)`. It gives 0 upward steps in z and in p on all three sets, and changes
  values by at most 2.4e-7 logit.
- **Clamps.** Below the first knot (0.5 s) and above the last knot (41.8 years) the curve is exactly the end knot's value,
  consistent with the PR #4 top-knot clamp.
- **expm1 logit.** Against an independent float64 reference, the PR's knot logit is within 5.1e-6 (random) and
  1.2e-6 (real curves), while the current float32 expression is off by up to 0.018 (random, near the ceiling) and
  1.7e-4 (real). The current float32 expression gave 0 upward knot steps (1,105 flat steps near the ceiling), as SM211
  found. One subtlety: the expm1 form computes 1 - m as if the mixture weights summed to exactly 1, while float32
  softmax weights miss 1 by up to 2.3e-7; against the raw weights the logit then differs by up to 0.016 near the
  ceiling, which is at most 5.6e-7 in probability. Harmless, but the runtime must use the same formula to match.
- **NumPy reference vs torch.** Maximum difference in probability 3.6e-7 on real curves and 2.7e-6 in the stress test
  (float32 accumulation order in the cumulative sum); knot logits agree to 6e-6 relative.
- **What the curve is.** The opt-in curve is not "today's curve plus a projection": the base mixture is evaluated only at
  the knots (64 for the iter36 model tested here, 128 for Big) and interpolated linearly in ln(t), and the residual is interpolated in ln(t) instead of t. With a zero
  residual this differs from the continuous mixture by up to 0.021 in probability on real iter36 curves (below 1 day,
  where the first knots sit at 0.5 s, 4.7 s and 10 s) and up to 0.0007 from 1 day on (mean 6.5e-5). Big's 128 knots are twice as dense, so its error is smaller. The model trains on this curve,
  so it adapts, but every scorer and runtime must reproduce the knot curve exactly.
- **Training path.** With the option on, `get_loss` uses the knot curve (`p_curve` equals the direct evaluation), the
  loss and every gradient are finite, and `w_linear` and `ahead_linear` both get gradients. A fresh model
  (`ahead_linear` initialised to zero) has no knot rises, so the penalty starts at 0.
- **`curve_terms`.** It sets three loss weights: `ahead` (the full curve's BCE, default 0.5), `ahead_raw` (the base
  mixture's BCE, default 0.5) and `residual_reg` (a multiplier on the residual size and smoothness penalties, 1e-4 and
  1e-3, default 1.0). Absent, nothing changes. The loss decomposition was checked (to 1e-7), and an unknown key is
  rejected. The issue's recipe uses `ahead` 1.0, `ahead_raw` 0.0.

## Check 3 - our repository checks

- `scripts/check.py`: passes on the PR tree, including the TorchScript compile of every model class (35 s).
- `scripts/check_expertium_catch_up.py`: 0 failed, all 32 values equal to main.
- **Pins:** no pin that `check.py` enforces changes (the PR touches no file listed in `upstream.json` or in
  `expertium/upstream.json` "files"). By convention (commit `5b9bc599`), `expertium/upstream.json` keeps the hash of our
  `expertium/model/variant_model.py` under `catch_up.ported_files`; it would move from `ddc39937...` to
  `2c91e3c91bc7594855d5d226a11aeb43bdf51871ecd702be772f94beff2f7da9` (recompute after the follow-up edits). This hash is
  not checked by any script.
- `release/package` is not touched, so the package test vectors are unaffected.
- **Speed (indicative only, CPU, 2 threads, forward and backward of three batches, 10 timed repeats, median):** option
  off vs main 1.02x the time in TorchScript mode and 1.02x in eager mode, option on 1.01x and 0.99x: equal within noise.
  With the option off the only added work is one one-element `torch.zeros` and three attribute reads per loss call.

## Check 4 - code quality, fit, and what a merge needs from us

Good: both options are gated and off by default, the defaults keep the old constants bit for bit, the two new option
keys are in the prefetch allowlist, the trainer refuses `monotone_curve` on GRU heads, and the PR ships a NumPy
reference. Gaps:

1. **The Big training tree.** Big trains through `gpu_r01_training.run_case` with the `fork` architecture in the
   `*-run` lineage (`sm179-run` up to `sm214-run`), which is not on main. The diff does not apply there
   (`variant_model.py`, `gpu_r01_training.py` and `gpu_r01_prefetch.py` all conflict). That tree already has
   `curve_loss_weight` (SM57) and `instant_loss_weight` (SM26), so a port must define how `curve_terms` combines with
   them (for example `AHEAD_SCALE = ahead_weight * curve_loss_weight`), and re-run check 1 on the `fork` class.
2. **The flag is not saved with the model.** `monotone_curve` lives only in the run's report. A checkpoint trained with it
   looks like any other, so scorers and exports would silently use the old curve. It should be written to the
   checkpoint metadata or `architecture.json`.
3. **Scorer.** `scripts/small_model_heldout.py` scores Big through the `fork::` path, which builds
   `rwkv/model/srs_model.py`'s `SrsRWKV` (no monotone option): a monotone model would be scored on the old residual
   curve. `scripts/accuracy_eval.py` and `scripts/heldout_fast_metrics.py` read `p_curve` from `get_loss`, so they are
   right only if the model they build has the flag set. The knot curve needs porting to the scorer's model classes,
   gated by the saved flag.
4. **Fork runtime and export (only if such a model ships).** `predict_curve` in `rslib/src/rwkv/engine.rs` has two paths
   (power mixture; Big residual with the 1-day floor from 12-09). A monotone model needs a third path chosen by an
   `architecture.json` flag: the knot logits with the expm1 form (float64, or a float32 form shown to match), the
   cumulative rise removal and running minimum, linear interpolation in ln(t) clamped to [0.5 s, 41.8 years], the floor
   fix above; `interval_for_curve` on that curve (the 1-day floor becomes unnecessary); the exporter writing the flag;
   the packaged NumPy reference (`release/package/big/reference`) gaining the same path; and a Rust parity test against
   the reference.
5. **Small items for the follow-up commit:** add the floor fix to `_monotone_knot_curve` and to the reference
   evaluator; add `scripts/curve_terms.py` to the `R01SourceWatch` list in `scripts/run_gpu_r01.py` (AGENT.md pitfall),
   or move it into `scripts/expertium_options.py`, which is already watched; validate the `monotone_curve` option (a
   bare `true` crashes on `.get`, unknown keys pass silently); update the `ported_files` hash; add a short entry with
   credit to the author and issue #5 in the options documentation and the decision log.

## Recommendation

Merge with a follow-up, after the author marks the PR ready (a draft cannot be merged). The follow-up commit on main
holds item 5. Before any GPU run, a separate step ports the option into the Big training tree and adds scorer support
with the saved flag (items 1 to 3), with check 1 repeated on the `fork` class; the fork runtime work (item 4) waits for a
go on a trained monotone model. If we prefer the author to do part of it, the requests are the floor fix, the option
validation and moving `curve_terms` into a watched file.
