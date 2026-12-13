# Mixed-weight Tiny Instant-Only (SM222, originally SM221-MIX)

**Registered 13 December 2026.** Jonathan authorized automatic continuation including this one-seed screen. The final test cohort remains sealed. No broad validation, export or change of Anki defaults is included.

## What would change?

Can retaining 20% of the conditional grade loss recover grade quality while preserving a useful share of [SM221’s 0.1490% T24 ensemble gain](https://github.com/JSchoreels/anki-rwkv/blob/9a8357abcce3fe89ecb0017e41f9dc8457fa2ea8/artifacts/small-model/sm221/sm221-result.md)? At K = 0, conditional grade loss was already 135.5544% worse before the extra pass. SM216’s short K = 0.2 pass motivates one test. It gives no assurance that two full passes will meet the grade limits.

- **Control** — Reuse sm217tio (SM217 tk0b), the stock K = 1 SM204 arm I cool-down followed by the K = 0 extra pass. Pin the reference commits, rows, dumps and checkpoint hashes. Keep sm217tth and the SM219 T24 export unchanged.
- **Cool-down, rk2** — Copy SM204 arm I from its original pass-1 starting master, changing only `instant_recall_kappa` to 0.2 for both passes. Train on labels alone with `0.2 × CE4 + 0.8 × BCE(recall)`, Curve weight zero. Preserve Tiny `w64-c1-d2p1u1`, session inputs, BF16 with FP32 master, one 32,768-review chunk per batch, strided carry, seed 2025, original row order then shuffle seed 2, fresh Muon state continued through pass 2 and one continuous learning-rate decay. Each pass targets 8,000 final-tier users, 581,942,724 presentations, 505,739,554 Instant labels and 22,078 updates. Offsets run from 905,198 through 927,276 to 949,354.
- **Decision model, rk2x** — Apply the identical `sm216_train.py --kappa 0` extra pass to rk2, seed 2026, maximum 81,920 reviews per visit. Phase A uses 500 of the 5,000 gate users and phase B uses all 5,000. Match 5,500 visits, 222,996,818 presentations and 2,750 updates.

## Implementation and checks

The [SM221 scripts](https://github.com/JSchoreels/anki-rwkv/tree/9a8357abcce3fe89ecb0017e41f9dc8457fa2ea8/artifacts/small-model/sm221) use `sm179-run@cd220759` for SM204 inputs, `sm221-run@5bacb654` for cool-down and `sm195-run@7b7a86c7` for the extra pass and scoring. The pinned cool-down trainer accepts any K in [0, 1] without distillation. Its variant loss already implements this mixture. No trainer edit is needed.

1. Copy the harness into a fresh namespace. In `sm221_prepare.py` change the KAPPA map and pass-2 arm choice, keeping ctlcheck’s key absent. In `sm221_updates.py` and `sm221_check.py` add a 0.2 calculation alongside the 0.3 check and test the actual trainer against that value instead of zero. Retain the K = 0 and 1 endpoint checks. Update arm names, metadata, outputs, paths, flags and report labels across those scripts, `sm221_run.py`, `sm221_gpu_check.py`, `launch-sm221-gpu.sh` and `sm221_report.py`. Preserve the real run-tree paths, SM217 tags, byte-identical extra-pass wrapper and its K = 0 smoke. Never reuse old completion markers.
2. Verify clean pinned sources, input and checkpoint hashes, matched protocols and disjointness of both training pools from both evaluation cohorts and sealed users. Reproduce SM217 report fixtures. On six CPU updates across two users require identical batches, bitwise stock losses and gradients on the default path, finite weights, exact trainer agreement with the 0.2 side calculation and independent BCE, CE4 and mixture agreement within 1e−6 relative error.
3. Require a two-user scratch GPU smoke recording 0.2 in both options and result, stock 400-user snapshot parity including master, optimizer, counters and update log, longest-user extra-pass smoke and three-user T24 row and dump reproduction. Reuse compatible documented proofs. Verify both full pass results, exposure, K and checkpoint lineage before scoring. Stop on any failed check.

## Decision rule

Use the [SM221 protocol](https://github.com/JSchoreels/anki-rwkv/blob/014d2727355a19ea7c69f68ac87aab9100ced08d/artifacts/small-model/sm221/design.md) with show-time session inputs, e2s-query, split-existing and neighbour deleted cards. Freeze the reference IDs before scoring. Require all 723 standard users out of 732 and 761 decisive users out of 765, finite rows and grade terms where required, matched counts, identical T24 review IDs and labels and dump LogLoss within 2e−6 of rows. **PENDING** for any missing or inconsistent evidence, including grade controls. The read-out pins the three reference revisions and checks coverage before a verdict.

Compute 100 × (candidate summed loss / control summed loss − 1) with paired user resampling, 2,000 draws, NumPy default_rng(0), percentile 95% intervals. Preserve SM221’s four-decimal percentage comparisons. **GO** requires every condition below. If coverage is complete and any condition fails, record **NO GO**. Read the verdict from JSON because the reporter exits zero for either decision.

- Instant benchmark LogLoss against sm217tio must change by ≤ −0.02% with upper bound < 0 on each of standard REF, decisive REF and standard T24.
- On standard REF against sm204tio, label-weighted CE4 may rise at most 0.5% and its conditional grade contribution (CE4 minus binary loss on the same labels) at most 1.0%, both point estimates.
- On standard T24, mix per-review logits with 0.68 Instant-Only and 0.32 sm217tth. Replacing sm217tio with rk2x must improve pair LogLoss by ≥ 0.02% with upper bound < 0. Disable the reporter’s exploratory weight grid.

## Cost and exit

Allow about **505 GPU minutes** including checks (43), cool-down (330), extra pass (60), required scoring (57) and optional rk2 standard REF diagnostics (15). Cap at 570 including retries. Admit each ticket against recorded elapsed minutes plus its estimate, monitor the long passes and request a snapshot before the limit. The queue has no hard preemption for short scoring jobs. Respect queue and quiet windows, 0.8 GPU memory fraction (0.92 only for scoring OOM retries) and 6 GB CPU process limit. Preserve raw logs, full revisions, source snapshots, hashes and resume history. Report matched training seconds and raw presentations/s separately from preparation, scoring and total elapsed time. Report user means alongside weighted results. Curve is outside this screen.

Only a full GO with ≥ 0.05% standard T24 pair gain counts under D-1207-01. SM209 qualified in week 50. If neither week 51 nor 52 qualifies, stop opening screens on 28 December. Reassess after the verdict. A GO requires confirmation with cool-down seed 2026 before export. No repeat, fork change or release is included.

## Pinned sources

The full trainer revisions are `5bacb65424d4a5b2c7995c5e2138ad1836fb797c` for cool-down, `cd22075923ab092adec4abf06cac141b235c0b1e` for control inputs and `7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090` for the extra pass and scoring. Checkpoint hashes and the source comparison are in check-cpu-sm222.json. The registered outcome is measured against the next-family Tiny pair. Repeating the control and scorer checks verifies the new run folders, trainer switch and held-out paths before the two long passes.
