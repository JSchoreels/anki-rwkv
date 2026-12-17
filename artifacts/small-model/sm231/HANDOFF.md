# Matched six-bit Small scheduling (SM231)

**Closed on December 17.** Factory Log owns the [result](result.md) and [design](design.md). The overnight scoring ticket (002660-sm231) exited zero and ended DONE after 10,814.985 s. All 23 blocks, 723 histories, 30,476,751 matched events and 91,766 pool cards passed, with no exclusions. Both CPU preflights matched original query and answer inputs bitwise on three smoke histories and passed the smallest pool of 62. The operator ran `readout.py` once after completion. Do not relaunch or repeat the readout.

**NO-GO** for the current Small (SM205) boundary score against prior Small (SM113). Pooled Instant LogLoss increased 0.000653 [0.000485, 0.000881]. Both calibration gates failed despite better question-time predictions. Investigate cost and native parity before considering the two-state fallback. No deployment, training or cohort expansion.

Keep generated evidence local under `gpu/`. Use `launch-sm231-gpu.log`, `score.out`, `matched-*.json`, `passed.json`, both arms' receipts and predictions, `per-user.json` and `aggregate.json`. The logged clean revision covers the stock scorer. Separate pins cover both checkpoints, cohort and three wrapper files. The wrapper checkout and dirty state were not captured at launch. See the [provenance and cost notes](result.md#cost-and-reproducibility).

## Supplemental idle refresh and timing (ISSUE40)

See [Thursday timing decision (D-1217-01)](https://github.com/JSchoreels/anki-rwkv/blob/5093a81e89d32276723d500b3f386c41b085e933/docs/decisions/DECISIONS-full.md#d-1217-01---separate-idle-refresh-from-the-primary-comparison-agent). The [final timing supplement and release checks](https://github.com/JSchoreels/anki-rwkv/blob/aed84e75994e621f7cbe7b16aeffcd22646df77d/docs/SMALL_IDLE_TIMING.md) are complete. All primary counts and loss totals matched. Results received the public findings. Do not repeat the run, readout, timing supplement or report. No native release or fit authorized.

The [prospective head proposal](prospective.md) remains a design. The CPU fixtures in idle-contracts.py and prequery-contract.py use synthetic inputs only. They leave native parity, actual state extraction and training provenance unresolved.
