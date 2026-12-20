# Tiny lapse paired evidence verifier (SM240-RECEIPT)

Under [the December 20 decision](../decisions/DECISIONS-full.md#d-1220-84---verify-the-small-history-mask-and-tiny-evidence-agent),
test the [independent reader](../../scripts/sm240_receipt.py) with
[invented records](../../scripts/check_sm240_receipt.py) only. Keep the approved
[training protocol](HANDOFF.md) and its launcher unchanged. No model,
dataset, existing score, training process or GPU access.

## CPU procedure

After checking pause markers and the host queue with
`.venv/Scripts/python.exe -B scripts/r01_queue.py status --read-only`, use one
detached CPU-heavy ticket with one numerical thread. The reservation is five
minutes with a 275-second worker limit. The wrapper is
`artifacts/factory-page/codex/sm240-receipt/fixtures.py`. Check the wrapper
bytes and the two UTF-8 source digests with LF endings before launch.

| File | SHA256 |
| --- | --- |
| fixtures.py | `90f422405088b5ffa872dfa37887e25a03c0b14e9becc1c8d8a76c5364eed66b` |
| sm240_receipt.py | `ec9538565b596679cff5c232c12770eb7f45c77b0c001be1a020faf31735d4d0` |
| check_sm240_receipt.py | `8577d1213583e0022f9a88880ded2d33acfd103e54c37ff98e38866ce0d6e70d` |

The operator runs the wrapper with `source` to verify pins and `launch` once
through the hidden detached workflow. On completion verify ticket identity,
terminal exit and lane release, then read the adjacent `queue.log` and
`passed.json`. Preserve STOP on missing evidence, drift, timeout, discrepancy
or pause. No automatic retry.

The synthetic fixture has 768 fitting rows and 128 pilot rows with either
two or six scored events. The expected pooled cost is 0.625 and the
equal-history mean is 0.75. An independent calculation uses the number of
long histories per draw to check the uncertainty interval. Require 512
events, the expected decisions, rejection of all 18 injected faults and
all three additional loss guards. These values describe invented records.

## Later use

Only after a successful paired Tiny run and independent dispatch, source,
ticket and file verification, pass the exact `paired.jsonl` bytes,
`complete.json` bytes and terminal ticket string to `sm240_receipt.verify`.
The reader checks the ordered outcome digest, exposure, timing, matched
counts, slices, calibration and three contrasts against the saved report.
It cannot recover raw outcomes from hashes, prove the truth of reported
timing, or authenticate checkpoint content. Check each checkpoint separately
against its digest and expected arm. Preserve any mismatch and stop the
readout. There is no new validation or scoring permission.

## Synthetic receipt result

The Tiny paired evidence verifier (003006-sm240receipt) finished at 19:10
Brussels on December 20 with exit 0 in 1.7 seconds. Receipt SHA256
`85e3252c9a964c2df52e5981ec91e579da2018808f797769e0e3d15dede1550d`.
The reader recovered both expected means, paired intervals and follow-up
decisions across 896 records, including 512 events in 128 invented pilot
histories. It rejected all 18 injected faults and passed the three additional
loss guards. No real model accuracy was measured. Do not repeat this test.

## Tiny lapse arm identity (SM240-IDENTITY)

Under the same decision run the [arm identity check](../../scripts/check_sm240_identity.py)
once on invented CPU arrays. The Tiny projection at the pinned training
revision has 128 rows (64 model dimensions times two) and 98 original
inputs. The seven added inputs occupy zero-based columns 98–104.
Require no learned weights there for the baseline, support only on 98–100
for card history, only on 101 for the synthetic leech flag and only on
102–104 for sibling history. Every assigned column must have nonzero
support. A single unexpected nonzero weight fails the check. The original
preset column does not distinguish these arms.

Use the CPU procedure above with the separate wrapper
`artifacts/factory-page/codex/sm240-identity/fixtures.py` (SHA256
`5a726afc4dd1c1046e2829b0adbafe77d50fee3d5774e9d561a915feb73309f5`)
and LF-normalized checker SHA256
`7a07f5161a61f8cf0f63cea73fa392944384fade264c74146a32b0573dfd6172`.
Reserve five minutes, one CPU thread, hard worker cutoff 275 seconds.
Check the adjacent `queue.log`, `passed.json` or STOP, terminal exit and
release. Require exactly four accepted arm and pattern combinations
among 512, only ABCD among 24 permutations and rejection of all 14
additional faults. No model loading, training, scoring or device use.
Preserve discrepancies and stop without retry.

Only after the paired run succeeds and all four checkpoint hashes are
independently verified, check the corresponding CPU state arrays with
`verify_group`. Keep file and schema checks separate. Support identifies
the arm's projection pattern, but cannot prove training provenance or
prediction quality.
