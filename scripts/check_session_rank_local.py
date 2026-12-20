"""Separate same-session and cross-session AUC on matched invented observations."""
from hashlib import sha256
from itertools import product
import json
from math import isclose

from session_auc import paired_ranks, ranks


# Scores are fixed first. Timing is used only for the reporting strata.
# Columns are grade, control, history live and history boundary (units of 1/8).
VALUES = {
    9: [(1, 6, 2, 2)] * 3 + [(3, 7, 1, 2), (1, 1, 7, 6)] + [(3, 2, 6, 6)] * 3,
    4: [(1, 4, 4, 4), (1, 4, 4, 4), (2, 4, 4, 4)],
    2: [(3, 4, 4, 4), (4, 4, 4, 4), (1, 4, 4, 4)],
}
GAPS = {9: [0, 1000, 1799999, 500, 1800000, 500, 25, 800],
        4: [0, 50, 1800001], 2: [0, 50, None]}


def source():
    manifest = []
    for user, rows in VALUES.items():
        last = 0
        for i, (row, gap) in enumerate(zip(rows, GAPS[user], strict=True), 1):
            last += (gap or 0) + 100
            manifest.append((user, i, row[0], last, None if gap is None else 100))
    return manifest


def digest(rows):
    return sha256(json.dumps(rows, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def sessions(manifest, pin):
    if digest(manifest) != pin:
        raise ValueError("clock source changed")
    result, unknown, last, segment = {}, [], {}, {}
    for u, i, grade, answer, duration in manifest:
        if duration is None:
            # Only a final event can be omitted without affecting the next boundary.
            if i != len(VALUES[u]):
                raise ValueError("unresolved session suffix")
            unknown.append((u, i))
            continue
        gap = answer - duration - last[u] if u in last else 0
        if gap < 0 or duration < 0 or (u, i) in result:
            raise ValueError("untrusted boundary")
        segment[u] = segment.get(u, 0) + int(gap >= 1800000)
        last[u] = answer
        result[u, i] = (grade, segment[u])
    return result, unknown


def report(rows, clock, segments):
    expected = [(u, i, clock, g) for (u, i), (g, _) in segments.items()]
    if any([r[:4] for r in cell] != expected for cell in rows):
        raise ValueError("ordered membership or grade")
    reference = paired_ranks(tuple(VALUES), *rows, clock)
    assert reference["excluded"] == [2] and reference["included"] == [9, 4]
    result = {}
    for arm, stream in zip(("none", "history"), rows, strict=True):
        for u in VALUES:
            events = [r for r in stream if r[0] == u]
            counts = {"same": [0, 0, 0], "cross": [0, 0, 0]}
            for hit, miss in product(events, repeat=2):
                if hit[3] == 1 or miss[3] != 1:
                    continue
                same = segments[hit[:2]][1] == segments[miss[:2]][1]
                category = 0 if hit[4] > miss[4] else 1 if hit[4] == miss[4] else 2
                counts["same" if same else "cross"][category] += 1
            by_session = {}
            for row in events:
                by_session.setdefault(segments[row[:2]][1], []).append(row)
            local = [ranks(group) for group in by_session.values()]
            assert sum(x is None for x in local) == {9: 0, 4: 2, 2: 1}[u]
            for metric, actual in zip(("correct", "ties", "pairs"),
                                      (*counts["same"][:2], sum(counts["same"])), strict=True):
                assert actual == sum(x[metric] for x in local if x is not None)
            whole = reference["counts"][arm][u]
            correct, ties, wrong = [a + b for a, b in zip(*counts.values())]
            n = correct + ties + wrong
            if whole is None:
                assert n == 0
            else:
                assert (correct, ties, n) == (whole["correct"], whole["ties"], whole["pairs"])
                assert (correct + .5 * ties) / n == whole["auc"]
            result[arm, u] = counts
    assert result["none", 9] == {"same": [6, 0, 0], "cross": [1, 0, 9]}
    assert result["history", 9] == {"same": [0, 0, 6] if clock == "live" else [0, 6, 0],
                                    "cross": [9, 0, 1]}
    assert result["none", 4] == result["history", 4] == {"same": [0, 0, 0], "cross": [0, 2, 0]}
    assert isclose(reference["change"], (2 if clock == "live" else 5) / 32)
    return dict(correct_tied_reversed={f"{a}-{u}": c for (a, u), c in result.items()},
                equal_history_change=reference["change"])


def check():
    if not __debug__:
        raise RuntimeError("Assertions required")
    manifest = source()
    witness = digest(manifest)
    segments, unknown = sessions(manifest, witness)
    assert unknown == [(2, 3)] and len(segments) == 13
    assert [s for _, s in segments.values()] == [0]*4 + [1]*4 + [0, 0, 1, 0, 0]
    output = {}
    faults = 0
    for clock, column in (("live", 2), ("boundary", 3)):
        rows = [[(u, i, clock, row[0], row[col]/8) for u, records in VALUES.items()
                 for i, row in enumerate(records, 1) if (u, i) not in unknown] for col in (1, column)]
        output[clock] = report(rows, clock, segments)
        a, b = rows
        other = "live" if clock == "boundary" else "boundary"
        for changed in [b[:-1], [b[1], b[0], *b[2:]], [(9, 1, clock, 3, .25), *b[1:]],
                        [(9, 1, other, 1, .25), *b[1:]]]:
            try:
                report([a, changed], clock, segments)
            except ValueError:
                faults += 1
            else:
                raise RuntimeError("missed evidence mismatch")
    altered = manifest.copy()
    altered[4] = (*manifest[4][:4], 101)
    for bad in [altered, [manifest[1], manifest[0], *manifest[2:]]]:
        try:
            sessions(bad, witness)
        except ValueError:
            faults += 1
        else:
            raise RuntimeError("missed clock fault")
    return dict(clocks=output, missing=len(unknown), rejected=faults, real_verdict=None)
