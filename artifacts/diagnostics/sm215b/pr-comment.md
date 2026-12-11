Thanks a lot @mcgrizzz, merged! We re-checked the second commit as experiment **SM215b** (CPU), with the same harness as SM215: the diff was read line by line, applied onto our current main, and checked with our own scripts.

**All three requests are in.** The float32 floor `max(interp, z_right)` is in the torch path and in the NumPy reference, `monotone_curve` and `curve_terms` are validated in `scripts/expertium_options.py` (which our training source-watch already covers), and `scripts/curve_terms.py` is gone.

**Default off is still bit-identical.** With the options unset, every loss statistic and every gradient matches main exactly (`torch.equal`), eager and TorchScript, training and evaluation mode, on 3 real users' batches, for iter36 (perturbed and a trained checkpoint, plus the distillation path and explicit default `curve_terms`), w64-sequential and w80.

**The opt-in curve is now non-increasing bit for bit in float32.** 0 upward steps in logit and probability on a 4,292-delay grid (every knot, knot times 1 +- 1e-6, 1 day +- 1 s), on 256 random mixtures (including mixtures at the recall ceiling), the same with zero residual and with residuals five times larger, and 820 real curves of a trained model. Your NumPy reference is also non-increasing there and matches the torch path within 2.7e-6 in probability. Bad option values (typos, negative, NaN, bool, bare `"true"`, GRU heads) are all rejected.

**Our checks:** `scripts/check.py` and `scripts/check_expertium_catch_up.py` pass (catch-up values equal to main), and CPU speed is unchanged within noise.

We added a small follow-up commit on main (`186c0a47`): the provenance hash of `expertium/model/variant_model.py` and two rows in `docs/EXPERTIUM_CATCH_UP.md` for the options, crediting you and issue #5.

Tentative next steps on our side, to be validated by Jonathan: our Big trains in a separate tree (the `fork` architecture with state carry), so using the option for a real Big run still needs a port there, a flag saved with the checkpoint so scorers and exports pick the knot curve, and scorer support; the fork runtime would only follow if such a model ships. Thanks again for the careful work and the quick update!
