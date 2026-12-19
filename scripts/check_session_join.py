"""Invented paired evidence, with separate closed-form identities across a carry seam."""
import hashlib
import io
import json
from collections import Counter
from dataclasses import astuple, replace

from check_session_endpoints import Review, table
from session_export import Event
from session_join import join
from session_recall import f32


def check(lengths=(31, 513, 32769)):
    def line(record):
        return (json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n").encode()

    def probability(user, ordinal, clock, grade):
        again = ((ordinal + user + 3 * (clock == "boundary")) % 17) / 16
        raw = 1. - again
        reported = f32(min(1-1e-5, max(1e-5, raw)))
        stream = live if clock == "live" else boundary
        stream.append((user, ordinal, clock, grade, again, reported))
        return again, raw, reported

    counts = Counter()
    manifest, live, boundary, expected = [], [], [], hashlib.sha256()
    for user, length in zip((9, 3, 4), lengths, strict=True):
        sample = []
        for i in range(1, length+1):
            # Every seventh review of the stream returns to the same card.
            card, grade = (i-1) % 7, 1 + i % 4
            cycle = 4 if i == 32769 else i % 11
            duration = {2: None, 3: 101, 4: 100}.get(cycle, 80)
            meta = Review(card, 100*i, duration, cycle != 1, cycle != 0, cycle == 5)
            event = Event(user, i, grade, meta.instant, meta.benchmark)
            manifest.append((event, meta))
            reason = "new" if i <= 7 else {0: "no Instant label", 1: "outside benchmark",
                                          2: "unknown show", 3: "overlap"}.get(cycle, "paired")
            prior = None if i <= 7 else i-7
            counts.update(["events", reason])
            if cycle == 5:
                counts["substituted"] += 1
            a = b = None
            if cycle:
                a = probability(user, i, "live", grade)
                counts["labels"] += 1
                counts["passes"] += grade != 1
                counts["benchmark_labels"] += cycle != 1
            if reason == "paired":
                b = probability(user, i, "boundary", grade)
                counts["paired_original_metadata"] += cycle != 5
            expected.update(line([user, i, card, prior, grade, cycle == 5, reason, a, b]))
            if i <= 31:
                sample.append((meta, (i, card, prior, cycle == 5, reason)))
        assert table([m for m, _ in sample]) == [ref for _, ref in sample]
        if user == 9:
            short = manifest.copy(), live.copy(), boundary.copy(), dict(counts)

    def digest(rows):
        h = hashlib.sha256()
        for row in rows:
            h.update(line(row))
        return h.hexdigest()

    pins = dict(manifest=digest((*astuple(e), *astuple(m)) for e, m in manifest),
                live=digest(live), boundary=digest(boundary))
    contract = dict(pins=pins, counts=dict(counts))
    out = io.BytesIO()
    result = join(iter(manifest), iter(live), iter(boundary), contract, out)
    assert result == expected.hexdigest() == hashlib.sha256(out.getvalue()).hexdigest()
    faults = 0

    manifest, live, boundary, small_counts = short
    small_pins = dict(manifest=digest((*astuple(e), *astuple(m)) for e, m in manifest),
                      live=digest(live), boundary=digest(boundary))
    control = dict(pins=small_pins, counts=small_counts)
    join(manifest, live, boundary, control, io.BytesIO())

    def reject(source=manifest, a=live, b=boundary, reference=control):
        nonlocal faults
        sink = io.BytesIO()
        try:
            join(source, a, b, reference, sink)
        except ValueError:
            assert sink.tell() == 0
            faults += 1
            return
        raise AssertionError("corruption accepted")

    # Use the first short history for fault probes so late checks stay inexpensive.
    for stream, name in ((live, "a"), (boundary, "b")):
        row = stream[0]
        for field, value in ((0, 7), (1, row[1]+1), (2, "live" if name == "b" else "boundary"),
                             (3, row[3]%4+1), (4, .1234567), (5, .99)):
            changed = list(row)
            changed[field] = value
            reject(**{name: [tuple(changed), *stream[1:]]})
        reject(**{name: stream[1:]})
        reject(**{name: [row, *stream]})
        reject(**{name: [stream[1], row, *stream[2:]]})
    e, m = manifest[0]
    for change in (dict(instant=False), dict(benchmark=True), dict(grade=4), dict(review=2)):
        reject([(replace(e, **change), m), *manifest[1:]])
    for change in (dict(answer=-1), dict(substituted=True)):
        reject([(e, replace(m, **change)), *manifest[1:]])
    reject(reference=dict(pins=small_pins, counts={**small_counts, "paired": small_counts["paired"]+1}))
    reject(a=[(*live[0][:4], 0.5, 0.5), *live[1:]])
    return dict(counts=dict(counts), faults=faults, digest=result, lengths=lengths)
