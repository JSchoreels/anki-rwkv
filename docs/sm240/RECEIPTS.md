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
