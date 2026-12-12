# SM218b - re-review of the updated outside PR #8 (`fork` / `fork-interleaved` presets, training-only `contractive` penalty), CPU only

Done 2026-12-12. PR #8 by mcgrizzz, updated on 12-12 at 00:08 UTC: now **one commit `67ad894c`** on base `9d08a29d`
(already rebased on main, after PR #6's merge `2da2d07f` and our follow-up `186c0a47`), +413 -1 in 6 files. The
whole new diff (`gh pr diff 8`) was read line by line and compared with the first version `d19844ed` reviewed in SM218.
It was applied as text (`git apply`) onto origin/main `3ab2cb5f` in this review tree (branch `sm218b`); the applied
files equal the PR head byte for byte (line endings aside). The PR's code is **not** committed on this branch, and the
author's `scripts/check_big_interleaved.py` was read but not run. Nothing was merged, approved, commented or changed on
the PR.

Reproduce with `check_sm218b.py` (SM218's harness, adapted: main's and the first PR version's `variant_model.py`
loaded side by side from `git show`) and `probe_script_mode.py`. Outputs: `check.out` (final run), `check-eager.json`,
`check-script.json`, `probe-script-mode.json`, `check-py.out`, `catch-up.out`, `catch-up-cpu.json` (aggregates only).
`check-run1.out` / `check-*-run1.json` are the first run, before the two TorchScript test fixes explained in Check 5.

## Verdict (tentative, to be validated by Jonathan)

**All four requests are done, and correctly. Recommend merging after Jonathan's OK**, then our follow-up
(`followup.patch`: provenance hashes and options-doc rows crediting mcgrizzz). Default off is still bit-identical to
main for every class and preset, eager and TorchScript, training and evaluation mode. The penalty's loss and every
gradient are bit-identical to the first version in training mode. The PR merges into main without conflict. One small
leftover (not a blocker, mention only): if the forward raises inside `get_loss`, the layers' `_contractive_active` flags
stay on until the next `get_loss`. Using it for a real Big run still needs the port and the GPU screen listed in SM218.

## What changed since SM218

- **Rebased** on main (PR #6 merged): the penalty is now added after PR #6's `reentry_lambda` term; no conflict left.
- **Records on the model:** `_CONTRACTIVE_PARTS` and the global counter are gone. Each `VariantRWKV7Layer` owns
  `_contractive_sq` / `_contractive_n` (typed `List[Tensor]` class attributes) and a `_contractive_active` flag. The
  layer recomputes only when `self.training and contractive_on and _contractive_active`. `_get_loss_variant` sets the
  flags (`_reset_contractive_parts`) only when `self.training and contractive_scale > 0`, and collects right after the
  forward, **before** the NaN early return. Collection clears the lists and the flags. Both helpers are
  `@torch.jit.ignore`. Records are reassigned (`x = x + [sq]`), not appended, so a ScriptModule writes them back.
- **`apply_contractive_penalty(model, False | None)`** now sets `contractive_scale = 0.0` and, on every layer,
  `contractive_on = False`, `_contractive_active = False`, and empty lists. Applying `true` or a dict also resets the
  flags and lists.
- **Evaluation mode:** no reset, no recompute, no collect.
- **`check_big_interleaved.py`** gained tests for the four points (not run here; our own versions are below).
- `variants.py`, `gpu_r01_prefetch.py` and `gpu_r01_training.py` are unchanged from the first version apart from the
  rebase.

## Is anything new suspicious?

No. No network, subprocess, file write, install, CI or workflow change. No change to `scripts/check.py`, `upstream.json`
or `expertium/upstream.json`; no check is weakened. The test script imports only the repository, NumPy and `copy`.

## Check 1 - default off is still bit-identical

Same as SM218: PR class vs main's class (`3ab2cb5f`), same seed, three real users' batches, training mode with dropout
and evaluation mode. Every statistic and every gradient compared with `torch.equal`. State_dict keys, shapes and
initial values also compared, and `contractive` given as `false`, `null` and `{"scale": 0}`. **All 68 check-1 cases pass
in both modes**: iter36 (perturbed, trained E89, KD path), w64-sequential, w80, `fork` and `fork-interleaved` (perturbed
and the trained Big SM99, strict load).

## Check 2 - the presets still match our Big

Unchanged from SM218, all bit-identical again: 2,762,884 parameters and 504 keys (SM99 loads strictly; SM187 with session
inputs differs only in `features2card.0.weight` [512, 92] vs [512, 98]). On SM99 and three users (2,227 labelled rows),
`fork` gives bit-identical average loss and labelled-row predictions vs our training tree's `fork` (`wt/sm179-run`,
read-only). `fork-interleaved` is bit-identical, padding rows included, vs that tree's `fork` with `interleave` on.
Sequential weights run interleaved still give a different function (loss 1.146 vs 1.101 on one user).

## Check 3 - penalty values unchanged vs SM218 (training mode)

- Loss off / on on SM99, `fork-interleaved`, user 1234, seed 5: **0.21764659881591797 / 0.2220735102891922**, equal to
  SM218's values to the last bit, eager and TorchScript (+2.03% of the loss at scale 0.1).
- **Updated PR vs first PR version (`d19844ed`), penalty on: the loss and all 504 gradients are `torch.equal`, eager and
  TorchScript.**
- Eager: the recomputed (w, a, kd) are bit for bit the WKV kernel inputs for all 11 penalised layer calls. The bound
  is at least the exact spectral norm on every active transition (all 16 layers). The NumPy float64 parity is
  93.6324462890625 (same value as SM218), and uniform a gives exactly 0. Because recording now happens only in training
  mode, this pass ran in training mode with every Dropout switched off, which is the same forward as SM218's evaluation pass.
- Penalty at random init: 0. Gradients: finite; per-row loss and every other statistic unchanged.

## Check 5 - the four requests

| Request | Test | Result |
|---|---|---|
| 1. Rebase on main | `git merge-tree origin/main pr8-head` | clean (tree `837f1650`); the diff also applies as text on `3ab2cb5f` |
| 2. Records on the model: nothing left after a bare forward | penalty on: `forward_batch_variant` outside `get_loss` in training and in evaluation mode; then a training `get_loss` | 0 records, 0 active flags everywhere; 0 recompute calls for the bare forwards; `get_loss` makes 11 recompute calls, gives 0.2220735102891922, and leaves 0 records / 0 flags. Eager and TorchScript |
| 2. `copy.deepcopy` isolation | copy of a penalty-on model; switch the copy off; open a `get_loss` on the original (flags on) and run a bare training forward on the copy, then on the original; losses and every gradient of copy on / original on / copy off | isolated: switching the copy off leaves the original at 0.1 with 11 layers on; the copy records nothing while the original is active (0 recompute calls); the original records its 11; copy-on = original-on and copy-off = never-on model, all statistics and gradients `torch.equal`. Eager only: in TorchScript, `copy.deepcopy` returns a `RecursiveScriptModule` without `get_loss` for **main's class too**, so it does not apply there |
| 3. `false` after `true` | `true` then `false`, `null`, `{"scale": 0}` | scale 0.0, 0 layers on, 0 recompute calls; every statistic and every gradient equal to main's class, training and evaluation mode, eager and TorchScript. `true` then `{"streams": ["user_id"]}` narrows to the 4 user layers |
| 4. Skip in evaluation mode | penalty on, `eval()`: `get_loss` without and with backward | 0 recompute calls; all 20 statistics and every gradient equal to main's class; no records left. Eager and TorchScript |

**Robustness probe (not one of the requests).** We injected a failure inside the recompute during a training `get_loss`.
The `RuntimeError` propagates, and the 11 `_contractive_active` flags stay on (no records). A later bare training-mode
forward then records 11 entries that nobody collects. The next `get_loss` resets everything and gives the exact loss
(0.2220735102891922). Harmless for the trainer, which does not catch exceptions mid-step. A `try/finally` around the
forward would close it; this is optional.

**Two TorchScript test issues in the first run (`check-run1.out`), both in our harness, not in the PR:**
- "updated vs first version" gradients differed by up to about 1e-8 in TorchScript. `probe_script_mode.py` shows why.
  The profiling executor gives a class's first call slightly different gradients from later calls (main's class too:
  485 of 489 tensors differ between call 1 and call 4, up to 1.0e-8). That state is shared per class, and the PR class
  was already warm while the first-version class was cold. At equal call counts (calls 1 to 4) the two versions are
  bit-identical. The harness now warms the first-version class before comparing (final run: equal).
- `copy.deepcopy` of a scripted model loses `get_loss` (main's class as well), as above. The harness now records it as
  not applicable in TorchScript.

## Check 4 - repository checks, merge, speed

- `scripts/check.py`: passes on the PR tree (30 s), including the TorchScript compile of every model class.
- `scripts/check_expertium_catch_up.py`: 0 failed; every printed value is identical to SM218's run.
- TorchScript compile: every class and both presets compile and run in `--mode script` (checks 1, 3 and 5 above).
- **Merge:** clean into main (`git merge-tree`, no conflicts); main moved only in pages and donation scripts since the
  PR's base.
- **Indicative CPU speed** (4 threads, forward and backward of three Big batches, 6 timed repeats, median, SM99 weights,
  two runs). Option off vs main: 0.94x to 1.02x in eager mode and 0.99x to 1.01x in TorchScript, within noise. Penalty
  on vs off: 0.98x and 1.09x eager (noisy), **1.03x and 1.06x TorchScript** (SM218: 1.03x to 1.04x). GPU cost was not
  measured (the GPU runs SM217).

## Follow-up after a merge (prepared, not pushed)

`followup.patch`, computed against the merge result (tree `837f1650`; it applies there and the hashes match the merged
files):
- `expertium/upstream.json` `catch_up.ported_files`: `expertium/variants.py` `cbe4be00...7395b10` and
  `expertium/model/variant_model.py` `ba5b8339...bfef7276` (sha256 of the LF blobs, the same convention as `186c0a47`).
- `docs/EXPERTIUM_CATCH_UP.md`: rows 6c (`fork` / `fork-interleaved` presets) and 6d (`contractive`) crediting
  mcgrizzz (PR #8, SM218 / SM218b), with the limits: an interleaved Big needs its own training; the penalty is training
  only and needs a scale screen; it is not ported to the Big training tree.

What a real Big run would need is unchanged from SM218: a port into the Big training tree (state carry, session
inputs, carried token shift for the recompute), then a matched GPU screen of interleaving and of the penalty's scale.
