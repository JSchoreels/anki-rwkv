# Tiny lapse memory (SM240)

Jonathan requested all four variants on Tiny first. This is a paired discovery
screen for **Instant recall at question time**. No real tags are needed.
Recent failures within a session (SM239) and the descriptive early warning
analysis (SM79) answer different questions. Neither supplies a matched control.

| Arm | Extra inputs known before this answer |
| --- | --- |
| Baseline (SM240-A) | None. Keep all six session inputs in all four arms. |
| Card history (SM240-B) | Log prior qualifying reviews, log prior lapses and lapse fraction on this card. |
| Synthetic leech (SM240-C) | One bit, set after any card on this note has reached eight qualifying lapses. |
| Sibling history (SM240-D) | Same three statistics as B, pooled over other cards on the note only. |

These are separate contrasts against A. Use log(1 + count) and a zero rate
when the count is zero. Count an interday review (state 2 with positive
elapsed days) as an opportunity and Again on such a review as a lapse.
Neither initial learning nor same-day retries add lapses. At answer eight the
query still sees seven. A later sibling can see the newly flagged note.
Do not join unknown notes. A missing note gets its own card history.
Use the fixed export mapping only, which may differ from historical membership.
Threshold changes, manual edits, removals, suspension and undo are unobserved.
The proxy measures earlier review evidence, not actual tag membership.

## Frozen pilot

Use the pinned Tiny source and public filtered exports of [the session
study](../FACTORY_SESSION_RESERVE.md). Restrict to its 8,000 public training
histories. Keep rows whose allowed range starts at zero and includes 16,384
reviews. Sort by SHA-256 of UTF-8 `SM240/2026/{user_id}` with decimal IDs.
The first 768 train, the next 128 are reserved for this pilot. One prefix
of 16,384 per history, without replacement. Training uses 12,582,912
presentations and 768 updates per arm. Screen 2,097,152 presentations per
arm, excluding the first 1,000 from metrics. Score exactly the same repeat
questions in each arm. Report actual label counts. The split holds out
histories from these four fits only. No campaign, private, validation or
sealed test inputs. No historical weights, targets or optimizer state.

Start four copies of the same freshly initialized Tiny
(`w64-c1-d2p1u1`, seed 2026, FP32). Use the stock six session columns,
disabled state column 22, and seven identical zero-initialized projection
columns. Enable only the assigned columns per arm. Use prefix-stable ID
and calendar randomness. The clock comes from the existing aligned export.
Check timing sensitivity on strictly ordered, positive sub-minute durations.
Snapshot metadata and inferred question times still limit interpretation.
One update per history, one pass. AdamW at 0.001, weight decay 0.01,
gradient norm cap 1, identical per-step randomness. Instant objective is
80% binary recall plus 20% four-grade cross-entropy, equivalent to retaining
20% conditional grade weight. Curve excluded. No tuning on scored histories.

Primary metric is pooled binary LogLoss. Report equal-history loss, bias,
ten-bin calibration error, four-grade and conditional costs, and slices with
three or more prior lapses, synthetic leeches and sibling evidence. Compare all
three to A by resampling the same histories 10,000 times (seed 2026).
Use two-sided 98.3333% intervals per primary contrast for 95% family coverage.
Require at least 0.05% relative improvement, an upper bound below zero,
no worse calibration error and grade costs below 0.5% and 1% respectively
for a follow-up. Sparse slices are descriptive. No shipping decision.

## Operator boundary

One paired ticket (SM240-PAIR) after the higher-priority session work.
Estimate 65 GPU minutes for all arms, maximum 120 including setup and readout.
This estimate allows for FP32 and Python preparation overhead relative to
the longer BF16 passes. Record shared preparation, per-arm elapsed time,
throughput and peak memory. Abort on source, roster, prefix, label or
initial parity failure, nonfinite results, budget breach or partial output.
Preserve failures. Do not retry automatically. Factory Log owns admission,
dispatch and the verdict. Never count the arms as four independent permits.

## Review evidence and admission

The [implementation](../../scripts/sm240_tiny.py) imports the Tiny model and
batch builder from revision `5bacb65424d4a5b2c7995c5e2138ad1836fb797c`.
The original training protocol pins the rows and both exclusion receipts
are checked. There were 5,461 eligible prefixes. The ordered split digest
is `0e41a6ae9d136d7884758477b166aa94734f473d8aeace2aa308ae4075e6bb29`.
Known notes are joined using the base export only. Unknown ones get separate
keys before dense recoding. The second export supplies the existing session
clock using the training loader's shared index, rating and duration checks.
This does not certify individual timestamp reconstruction. The primary metric
uses recorded order. The clock slice additionally requires all previous
answers by the estimated show time and duration strictly between 0 and 60 s.

On December 20 the following [CPU checks](../../scripts/check_sm240_tiny.py)
passed with CUDA disabled. Run from the repository root.

```powershell
.venv/Scripts/python.exe -B scripts/check_sm240_tiny.py
```

- Synthetic features matched across 14 splits and 60 current or future
  mutations. The trigger answer, siblings, learning, same-day failures,
  missing notes and distinct wide IDs were checked explicitly.
- After three invented updates the baseline matched unmodified Tiny within
  0.00002 absolute and relative tolerances. The extra columns changed only
  for their assigned arms. This checks past the initially zero output weights.
- A reduced end-to-end fixture produced four distinct checkpoints, five
  paired receipts and 22 matched scoring labels. Overlaps, duplicate output
  and mismatched counts were rejected. The synthetic readout checked
  confidence bounds, grade costs, calibration and zero-coverage handling.
- A separate single-thread input check on the first fitting prefix prepared
  31,462 query and answer rows, 15,078 repeat questions and 285 flagged
  questions. That prefix had no qualifying sibling history. No pilot scores
  or training on real inputs were produced in these checks.

Only the operator can admit the packet. Bind the unchanged implementation
as `run.py` and this file as `protocol.md` under `SM240-PAIR`, owner
`sm240`, one work ID, training source and GPU claims. Use the existing
dispatcher and its independent 120-minute cutoff. No direct invocation.
Before relying on the result, check the ticket exit, receipt and file digests,
all 896 paired rows, four distinct final checkpoints, training exposure,
feature counts and post-warm-up coverage. A failed gate closes this attempt
with its evidence preserved. No scoring of any other cohort follows.
