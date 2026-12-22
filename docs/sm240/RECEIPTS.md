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

## Synthetic coverage result

Tiny lapse outcome coverage (003011-sm240coverage) finished at 19:22
Brussels on December 20 with exit 0 in 0.9 seconds. Receipt SHA256
`d6719a290c41a1b314b2257f8cbfdf7856fcbecb1a1738ae1a2e133dff91779f`.
All five slices matched the expected membership. The checker rejected
all 16 injected faults. Moving strict eligibility from failed review index
1003 to failed review index 1004 preserved all counts and the outcome
digest. The digest covers repeat positions and grades. It cannot certify
which reviews met the timing criteria. Keep these slices descriptive.
No real reviews were read. Do not repeat this test.

## Tiny lapse checkpoint structure (SM240-SCHEMA)

Use the [independent state check](../../scripts/check_sm240_schema.py) once
under the same CPU procedure. The archived Tiny inventory retained a
fingerprint, so build a single storage-free 105-input template from pinned
source `5bacb65424d4a5b2c7995c5e2138ad1836fb797c`. Do not repeat the prior
six-arm inventory. Reverse only the seven-column expansion in the shape
metadata. Require the original Tiny inventory fingerprint
`c10cd94cbbc642b6526e598c303e771e90e1a879788478cfbd78784c54c7f634`.
Use invented FP32 arrays for all four arms. Require 210 tensors, 186,721
elements per arm, correct projection support and rejection of nine faults.
Include a control exchanging equal-shaped tensors to distinguish structural
checks from content authentication. Keep the independent file hash gate.
No real checkpoints, data, GPU access, inference or changes to training.

Use the separate wrapper `artifacts/factory-page/codex/sm240-schema/fixtures.py`
and check the following SHA256 pins. Source digests use LF endings.

| File | SHA256 |
| --- | --- |
| fixtures.py | `88e0092546fff28dbe614c70d06c9210934495b76228ea7650100b5db0f2f97c` |
| check_sm240_schema.py | `cac64febe5caea6de945934f2ae36565c61cfba5183e8e79514e4cc844dd3269` |
| check_sm240_identity.py | `7a07f5161a61f8cf0f63cea73fa392944384fade264c74146a32b0573dfd6172` |
| check_session_export_schema.py | `5be050cb368a5546e5a01bff1b2bf9e8777ba3902abef6cd36724180aa0e3d32` |

Reserve five minutes, one CPU thread and a 275-second worker limit. Verify
the adjacent `queue.log`, `passed.json` or STOP, terminal exit and release.
Preserve discrepancies and stop without retry.

## Synthetic checkpoint structure result

Tiny lapse checkpoint structure (003013-sm240schema) finished at 19:27
Brussels on December 20 with exit 0 in 5.2 seconds. Receipt SHA256
`67fa58a8842baaaa75bf2cc068cf3fa169dd9fd67232adf57333a3e32f01373a`.
All four invented states matched the original inventory after reversing
the projection expansion in metadata. Each expanded state had 210 tensors
and 186,721 elements. The expanded fingerprint was
`e15b02a0f0c367e5020d1ceaccebc765880205d92f47db46c9f359341ff5bf79`.
The checker rejected all nine injected faults. Exchanging two bias vectors
of the same shape preserved the fingerprint despite different contents.
Require independent file hashes, structure and arm identity before any
readout. No real weights were inspected. Do not repeat this test.

## Tiny lapse loss and calibration arithmetic (SM240-LOSS)

Use the [arithmetic check](../../scripts/check_sm240_loss.py) on invented
CPU logits only under the same procedure. Extract only the pinned loss and
summary functions. No packet execution, model loading, training, scoring
of real inputs or device use. Preserve all original decision thresholds.

Use 240 observations covering all four grades, nine interior calibration
boundaries and both probability clamps. Compare FP32 costs with an
independent log-space reference on the same input values. Check binary
loss at the observed probability separately from probability rounding.
Require finite values, absolute discrepancies at most 4e-7 for recall,
2e-6 for binary loss at the observed probability and 5e-6 for both grade
costs. Verify four summaries including empty and no-recall cases to 1e-10.
Report bin shifts and binary cost differences relative to the higher
precision reference. Test whether clipping removes an apparent improvement
on a pair of extreme logits. Compare opposite outcomes close to 0.5 with
a fixed calibration reference of 0.01. These are isolated components of
the decision rule. No study verdict follows.

Use `artifacts/factory-page/codex/sm240-loss/fixtures.py` (SHA256
`143a82c7fc5b3264f80e318b9297e7e15219b5c5dfbb9d47bedba2edce582500`),
LF-normalized checker SHA256
`2cc75cb55ae9dadc64d9ef132b5aa22d8c89f41a1f510d8d28958aef8647dfc5`
and original `scripts/sm240_tiny.py` bytes SHA256
`455682c0346dc55389f63a21b5bf8aac2e2d6578bc5a6ad3b382439a54890181`.
Reserve five minutes, one CPU thread and a 275-second worker limit.
Verify terminal exit and release, adjacent `queue.log` and `passed.json`
or STOP. Preserve discrepancies and stop without retry.

## Synthetic arithmetic result

Tiny loss arithmetic (003015-sm240loss) finished at 19:32 Brussels on
December 20 with exit 0 in 2.0 seconds. Receipt SHA256
`e4adac443d839bc2e13ef7da1b6761cfc1873c240ec922a89cc9462d7e310bc7`.
The four summaries matched the independent calculation using the observed
probabilities. The cost and probability checks passed on 240 invented
observations covering four grades, nine bin boundaries and both clamps.

- The maximum absolute probability difference from the higher-precision
  reference was 7.65e-8. Recomputing probabilities at higher precision
  changed individual binary costs by up to 0.00135749. The separate binary
  cost check at the same observed probability stayed within 2e-6.
- Rounding changed 44 bin assignments in this boundary-focused fixture.
  Two opposite outcomes near 0.5 fell into one bin in FP32, giving zero
  calibration error. They fell into adjacent bins in the higher-precision
  calculation, giving 0.49999999. That changed which side of the illustrative
  0.01 reference they fell on.
- For a separate pair of extreme logits with grade 2, the relative binary
  cost difference was −6.7108% without clipping and zero after clipping.

Keep the registered arithmetic and decision thresholds. These constructed
examples cannot estimate the frequency of such changes in actual predictions
or establish a follow-up decision. No model or real data was used. Do not
repeat the synthetic check.

## Tiny lapse checkpoint verification (SM240-BIND)

Under [D-1220-87](../decisions/DECISIONS-full.md#d-1220-87---verify-tiny-checkpoint-files-before-loading-agent),
run the [checkpoint reader](../../scripts/check_sm240_binding.py) on four
invented states serialized in memory. All four hashes must match before
the first CPU decode. Require rejection before decoding for a file swap,
truncation, equal-shape substitution, missing or extra arm and mutable input.
When both the files and hashes are relabeled together, the learned columns
must expose the error. No real files, model execution or GPU use.

Follow the CPU procedure above once with
`artifacts/factory-page/codex/sm240-bind/fixtures.py` (SHA256
`803cad77ee3165874ebd7613b2573a98189243488fc5ac6b26915038e3ae6375`).
The LF-normalized reader SHA256 is
`2f94541bc74fe91660b97d961c13ba60ce8a7c6f66ac22345471e1e75f63a8a6`.
Check all five pins, exit, release and receipt. Preserve any stop.

For later use after successful paired completion, verify the ticket,
source and paired receipt first. Pass a dictionary of the immutable bytes
from each `arm-{letter}.pth` and the independently verified checkpoint
digests to `verify`. A digest obtained from the file being checked cannot
serve as its own reference. Matching hashes do not establish provenance.

### Synthetic file verification result

Tiny lapse checkpoint verification (003018-sm240bind) exited zero at
21:51:56 Brussels on December 20. The lane was released after seven
seconds. All five pins matched. Receipt SHA256
`92a5d6409545219d0c287db7b8621803be794d5b68ac1ab1af2f86b68e53eff1`.
All four invented checkpoints passed. All six file faults stopped before
decoding, including the same-shape exchange. Reassigning both hashes and
files passed the digest check but failed the learned-column check.
No real weights were accessed. Keep both checks for the paired readout.

## Completed paired run

See the [verified result and file handoff](RESULT.md#execution-and-handoff) for the four-arm comparison (003047-sm240) and CPU verification (003049-sm240read). Both passed the evidence checks. No variant qualified.
