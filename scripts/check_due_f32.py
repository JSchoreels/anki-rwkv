"""Invented float32 queue boundaries against the existing idle report. No native calls."""
from itertools import product
from math import isfinite
from struct import pack, unpack
from unittest.mock import patch

import session_pool as report
from check_session_guards import Entry


def f32(value):
    return unpack("<f", pack("<f", value))[0]


def adjacent(value, offset):
    bits = unpack("<I", pack("<f", value))[0]
    return unpack("<f", pack("<I", bits + offset))[0]


def valid(value):
    return type(value) in (float, int) and isfinite(value) and 0 <= value <= 1


def queue(rows, default, dynamic=None, steps=None, *, direct=False):
    """Build 126 source rule. Positive finite near-target scores, no spacing or caps."""
    included = []
    for card, value in rows:
        score = f32(value)
        target = (dynamic or {}).get(card)
        # Python omits invalid overrides. A malformed supplied wire field is rejected.
        if not direct and not valid(target):
            target = None
        threshold = f32(default if target is None else target)
        if not valid(threshold) or not valid(score):
            raise ValueError("invalid wire value")
        if (steps or {}).get(card, score <= threshold):
            included.append((score, card))
    return tuple(card for _, card in sorted(included))


def report_order(rows, target):
    """Observe the actual unguarded ordered IDs before the reducer discards them."""
    entries = [Entry(card, "review", None, None) for card, _ in rows]
    grid = (0, 1000)
    pin = report.roster_pin(1, 1, entries, grid)
    packets = {arm: (arm, 1, 1, pin, [(ms, rows) for ms in grid]) for arm in ("none", "history")}
    pins = {arm: report.digest(packet) for arm, packet in packets.items()}
    captured = []
    reduce = report.reduce_series

    def observe(series, times):
        captured.append(tuple(series[0]))
        return reduce(series, times)

    with patch.object(report, "reduce_series", observe):
        output = report.compare(1, 1, entries, grid, pin, packets, pins)
    assert len(captured) == 2 * len(report.TARGETS) * 4
    index = report.TARGETS.index(target) * 4
    order = captured[index]
    assert order == captured[index + 4 * len(report.TARGETS)]
    assert len(order) == output["none"][target]["moving"]["initial"]
    return order


def check():
    if not __debug__:
        raise RuntimeError("Boundary tests require assertions")
    assert set(report.TARGETS) == {.80, .82, .85}
    ids = (7, 3, 5, 1)
    cases = different = first = controls = 0
    for target in report.TARGETS:
        lo, equal, hi = (adjacent(target, i) for i in (-1, 0, 1))
        assert lo < target < hi and (equal > target) == (target in (.80, .85))
        for scores in product((lo, equal, hi), repeat=4):
            rows = tuple(zip(ids, scores))
            lower = tuple(sorted(c for c, s in rows if s == lo))
            tied = tuple(sorted(c for c, s in rows if s == equal))
            source = queue(rows, target)
            current = report_order(rows, target)
            assert source == lower + tied
            assert current == (lower if equal > target else lower + tied)
            cases += 1
            different += current != source
            first += current[:1] != source[:1]
            if current and source:
                assert current[0] == source[0]

        rows = ((7, lo), (3, equal), (5, hi), (1, equal))
        assert queue(rows, target) == (7, 1, 3)
        assert queue(rows, target, {7: 0., 5: 1.}) == (1, 3, 5)
        assert queue(rows, target, steps={7: False, 5: True}) == (1, 3, 5)
        controls += 3
        for bad in (float("nan"), float("inf"), -.1, 1.1):
            assert queue(rows, target, {7: bad}) == (7, 1, 3)
            try:
                queue(rows, target, {7: bad}, direct=True)
            except ValueError:
                controls += 1
            else:
                raise AssertionError("invalid supplied target accepted")
    return dict(cases=cases, membership_changes=different, first_or_empty_changes=first, controls=controls)


if __name__ == "__main__":
    print(check())
