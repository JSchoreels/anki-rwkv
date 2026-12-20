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

## Synthetic arm identity result

Tiny lapse arm identity (003008-sm240identity) finished at 19:15 Brussels
on December 20 with exit 0 in 1.2 seconds. Receipt SHA256
`5ee039c450a25c71f2dd01f34a8fce5fa9ba96bccd4d1d7d4b5e59b573971f68`.
Exactly four of 512 arm and pattern combinations passed. Reading the
seven extra columns from 98 through 104 as bits from least to most
significant, the accepted masks were 0 for baseline, 7 for card history,
8 for the synthetic leech flag and 112 for sibling history. Only ABCD
passed among 24 permutations. All 14 additional faults were rejected.
This verifies classification on invented arrays only. Keep both independent
checks for the eventual paired readout. Do not repeat the synthetic run.

## Tiny lapse outcome and slice coverage (SM240-COVERAGE)

Under [the CPU refill decision](../decisions/DECISIONS-full.md#d-1220-85---check-tiny-evidence-against-independent-references-agent),
use the [independent coverage check](../../scripts/check_sm240_coverage.py)
on one invented 16,384-review history. Reconstruct the ordered digest from
all repeat events and grades. Use the review index for the 1,000-review
warm-up. Reconstruct prior failures, note flags, sibling evidence and
strict clock eligibility before each update. Include a capped duration,
overlap, two unknown notes, same-day retries and the eighth lapse.
The fixture has 18 repeat labels and eight primary events. Require exact
membership for all five synthetic slices and rejection of 16 faulty
records or prefixes. Separately test whether moving strict eligibility
between two failed reviews leaves the reported counts unchanged. Counts
do not authenticate individual membership.

Use the CPU procedure above with the dedicated wrapper
`artifacts/factory-page/codex/sm240-coverage/fixtures.py` (SHA256
`1535c522a6b05392b0d293cf3da84ef26b8fc3ae9159acc01e98d03b43a8420c`)
and LF-normalized checker SHA256
`745d69b3738c20503369240880ed9ea347b06f3e98d0e85020318ca226f5f226`.
Reserve five minutes, one CPU thread, 275-second worker limit. Verify
the terminal ticket, release, adjacent `queue.log` and `passed.json`
or STOP. Preserve discrepancies and stop without retry. No real source
records, weights, scoring, packet edits or GPU use.
