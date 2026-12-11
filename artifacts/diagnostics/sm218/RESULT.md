# SM218 - review of outside PR #8 (`fork` / `fork-interleaved` presets, training-only `contractive` penalty), CPU only

Done 2026-12-12. PR #8 by mcgrizzz ("Add opt-in `fork` / `fork-interleaved` presets and training-only `contractive`
penalty for the 2.76M model"), one commit `d19844ed`, base `65416887`, +318 -1 in 6 files. The description and the
whole diff were read line by line; the diff was applied as text (`gh pr diff 8 | git apply`) onto origin/main
`b5a95a2b` in this review tree, and the applied files equal the PR head byte for byte (line endings aside). The PR's code
is not committed on this branch, and the author's test script `scripts/check_big_interleaved.py` was not run. Nothing
was merged, approved, commented or changed on the PR.

Reproduce with `artifacts/diagnostics/sm218/check_sm218.py` (SM215's harness: main's `variant_model.py` loaded side by
side from `git show`). Outputs: `check.out`, `check-eager.json`, `check-script.json` (aggregates only, no per-user
data), `check-py.out`, `catch-up.out`.

## Verdict (tentative, to be validated by Jonathan)

**Safe as an opt-in option, worth merging after a rebase and two small changes; not usable as-is for our next Big
training.** With the options unset every touched class is bit-identical to main, in eager and TorchScript mode. The two
presets build exactly our Big (2,762,884 parameters, the same config code as our training tree), and `fork-interleaved`
reproduces our training tree's interleaved forward bit for bit. The contraction bound is mathematically sound and the
penalty's inputs equal the time mixer's own values. Requests: (1) rebase on main (PR #6's merge now conflicts in 4
files), (2) keep the penalty records on the model instead of a module-global dictionary, and make `contractive: false`
switch it off. Our follow-up would add the provenance hashes and an options-doc row. Using it for a real Big run needs a
port into the Big training tree (state carry, session inputs) and a matched GPU screen on our pipeline; the gains in the
description are the author's own measurements and are not reproduced here.

## Is anything suspicious in the diff?

No. No network calls, no subprocess calls, no file writes, no install steps, no CI or workflow changes, and no change to
`scripts/check.py`, `upstream.json` or `expertium/upstream.json`. The new test script only imports the repository and
NumPy. One design point to change (not a security issue): the penalty is collected through a module-level mutable
dictionary `_CONTRACTIVE_PARTS` keyed by a global counter (side effects below).

## Check 1 - default off is bit-identical

PR class vs main's class, same seed, three real users' batches (2,656 rows, read-only), training mode with dropout and
evaluation mode; every loss statistic and every parameter gradient compared with `torch.equal`; state_dict keys, shapes
and initial values compared. The new presets were built through main's class from the PR's config (main's class takes
any config), so the PR's layer changes are tested on Big too.

| Class (preset) | Weights | Eager | TorchScript |
|---|---|---|---|
| `VariantSrsRWKV` iter36 | perturbed; trained E89 (strict load); KD path | identical | identical |
| `VariantSrsRWKV` w64-sequential (GRU head) | perturbed | identical | identical |
| `VariantSrsRWKV` w80 (GRU head, interleaved) | perturbed | identical | identical |
| `VariantSrsRWKV` fork (Big, sequential) | perturbed; trained Big SM99 (strict load) | identical | identical |
| `VariantSrsRWKV` fork-interleaved (Big, round-robin) | perturbed; trained Big SM99 (strict load) | identical | identical |

Each preset was also identical with the option given explicitly as `false`, `null` and `{"scale": 0}`. The PR adds
only Python attributes (`contractive_on`, `_contractive_key` per layer, `contractive_scale` on the model), no parameters
or buffers, and no random draws.

## Check 2 - what the presets build, against our Big

- **Config.** `fork_config()` is the same code, line for line, as `fork_config()` in our Big training tree
  (`wt/sm179-run`, SM72): the fork's `DEFAULT_ANKI_RWKV_CONFIG` (d_model 128, stream depths card 3, deck 4, note 2,
  preset 3, user 4), 128 curves, 128 knots, multipliers 4. Both presets have 2,762,884 parameters and the same 504
  state_dict keys and shapes as the trained Big SM99 (92 inputs), which loads strictly into both. Big with session inputs
  (SM187) differs in one shape only, `features2card.0.weight` [512, 98] vs [512, 92]: session inputs (SM179) are not on
  main, so SM187's recipe cannot be trained from main with this PR. The recurrent class builds for both presets.
- **`fork`** runs main's sequential path. Our training tree's `fork` runs the same order through the canonical
  gather/scatter path (`stream_major`, needed for state carry). On SM99's weights and three real users (2,227 labelled
  rows), the average loss and every labelled row's instant probability, curve probability and row loss are **bit-identical**
  between the two. Raw outputs differ only on padding rows (up to 7.9 in a logit), which no loss or score reads.
- **`fork-interleaved`** runs layer r of every stream in hierarchy order, then layer r + 1 (the round-robin schedule of
  Small and Tiny): (card 0, deck 0, note 0, preset 0, user 0), (card 1, ...), ..., (deck 3, user 3). Against our training
  tree's `fork` with `interleave` on and `stream_major` off, the outputs are **bit-identical, padding rows included**.
- It is a different function: SM99's (sequentially trained) weights run interleaved give a loss of 1.146 instead of
  1.101 on one user, and instant probabilities move by up to 0.29. An interleaved Big must be trained as such (the PR's
  results come from a from-scratch run); it is not a schedule switch for existing checkpoints.

## Check 3 - the `contractive` penalty

What it does: for every penalised layer (default: all layers of the deck, preset and user streams, 11 of 16), it
recomputes the WKV transition inputs (w, a, kd) from the layer input and adds
`scale * mean over layers of mean over active positions and heads of relu(bound - 1)^2` to the training loss, where
`bound = max(max w, mean(a) |kd|^2 - min w) + |kd| |(a - mean(a)) kd|` bounds the spectral norm of the state transition
`M_t = diag(w) - kd (a kd)^T` (Weyl's inequality for the symmetric part plus the rank-1 remainder). Default scale 0.1.

- **Inputs are the real ones:** in eager mode, the recomputed (w, a, kd) equal the tensors the time mixer passes to the
  WKV kernel, bit for bit, for all 11 penalised layer calls.
- **The bound is a true upper bound:** on every active real transition of SM99 (one user, all 16 layers and all heads,
  32,768 transitions), the bound is at least the exact spectral norm (computed in float64).
- **NumPy float64 parity** of `contractive_excess`: 93.63245 vs 93.63245 (relative 7e-8); uniform a with w = 0.99999
  gives exactly 0, as the author states.
- **Finding - a trained Big is far from contractive per step.** In SM99, 63% to 91% of real transitions per stream have
  a spectral norm above 1 (maximum 1.13, card 1.13, deck 1.13, note 1.08, preset 1.11, user 1.12), and the bound is above
  1 for 96% to 100% of them. A per-step norm above 1 does not by itself mean the state grows (products of transitions
  can still shrink), so the penalty is a conservative, sufficient condition: it pushes much more than "remove the rare
  blow-up". On SM99's weights the penalty at scale 0.1 adds 0.0044 to a loss of 0.218 (+2.0% of the loss) on one user.
  At random initialisation it is exactly 0. This fits the author's use (a short cool-down from an interleaved model)
  but means its scale should be screened, not assumed.
- **Gradients:** finite; the penalty's gradient reaches every trunk block and `features2card` (through the layer
  inputs), not only the penalised layers' projections.
- **Training-only:** it enters only `average_loss`; the per-row loss, `p_curve`, `p_imm` and every other statistic are
  identical with it on, so evaluation metrics and scores are unaffected. It is still computed in evaluation passes when
  the option is on (extra cost, no effect).
- **Side effects of the module-global record store:** (a) a forward outside `get_loss` (scorers, fast evaluation)
  leaves 11 records in the dictionary until the next `get_loss` clears them; (b) `copy.deepcopy` of the model shares the
  record keys, so two copies would write into the same lists; (c) `apply_contractive_penalty(model, false)` after `true`
  returns without switching anything off (scale stays 0.1, 11 layers stay on). None of these affects the default path or
  the trainer as wired today (one model, option applied once), but (a) and (b) are traps for later code; concurrent
  split execution on GPU (`concurrent_splits`) was not tested.
- **TorchScript:** the option switches on in a scripted model (the ignored Python methods run from the scripted forward), and the loss with the penalty (0.2220735), its delta and the side effects are the same as in eager mode, to the last bit of the loss.

## Check 4 - our repository checks and speed

- `scripts/check.py` passes on the PR tree (41 s), including the TorchScript compile of every model class.
- `scripts/check_expertium_catch_up.py`: 0 failed; all values equal to a run on clean main on the same machine.
- **Indicative CPU speed** (4 threads, forward and backward of three Big batches, 6 timed repeats, median, SM99 weights):
  PR with the option off vs main 0.97x (`fork`) and 1.00x (`fork-interleaved`), equal within noise; penalty on
  **1.04x** the time of off in eager mode and 1.03x in TorchScript mode; `fork-interleaved` vs `fork` 1.03x in both. In TorchScript mode, option off vs main is 1.01x for both presets. GPU cost was not measured (the GPU runs SM217).
- **Merge state:** the PR was cut before PR #6 was merged; it now conflicts with main in `variant_model.py`,
  `expertium_options.py`, `gpu_r01_prefetch.py` and `gpu_r01_training.py` (adjacent insertions, easy to resolve).

## Pins and provenance a merge would need

- `expertium/upstream.json` `catch_up.ported_files`: new hashes for `expertium/variants.py` and
  `expertium/model/variant_model.py` (recompute after the rebase and our follow-up). No pin enforced by `check.py`
  changes.
- `docs/EXPERTIUM_CATCH_UP.md`: the two presets in the `"architecture"` row and a row for `"contractive"`, with credit.
- `release/package` is not touched.

## What a real Big training with it would need

1. **Port into the Big training tree** (the `*-run` lineage, where SM187 trained): add `fork-interleaved` there as
   `fork` with `interleave` on and `stream_major` off (shown bit-identical above), check state carry with the
   interleaved Big schedule (Small and Tiny already train interleaved with carried state), and keep session inputs.
2. **The penalty under state carry:** the recompute rebuilds the token shift with a gather inside the chunk; with carried
   state the first token's shift comes from the carried previous input, so the port must take the same values the time
   mixer uses (the eager equality test above should be repeated in that tree). The author also mentions float32 carry
   tables against float16 overflow; that patch is not in this PR.
3. **A matched GPU screen on our pipeline** (same start, same data, our 732-user readout and held-out users, curve and
   instant at show time) for interleaving alone and for the penalty, with its scale screened; and GPU speed for both.
4. **Export and runtime:** an interleaved Big exports `layer_schedule: "interleaved"` with its `layer_steps`, which the
   format and the fork runtime already use for Small and Tiny; a Big parity test against the packaged reference is
   still needed. The penalty changes nothing at inference.
