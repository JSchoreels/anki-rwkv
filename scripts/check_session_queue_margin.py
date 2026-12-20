"""Smallest independent FP32 perturbations of invented near-threshold review pools."""
from itertools import product

from check_due_f32 import adjacent, queue
from session_pool import TARGETS


def ordered(offsets):
    return tuple(sorted((i for i in offsets if offsets[i] <= 0), key=lambda i: (offsets[i], i)))


def margins(offsets, k):
    """Distances in max absolute ULPs. All variable cards start within one ULP.

    A member of the initial top k can leave by crossing the threshold or
    being overtaken. In the latter case the most favorable pair moves the
    outsider down and the insider up, capped at eligibility. When initially
    short, only membership can change the set. No other card needs to move.
    """
    if not offsets or type(k) is not int or k not in (1, 10) or any(
        type(i) is not int or type(x) is not int or abs(x) > 1 for i, x in offsets.items()
    ):
        raise ValueError("outside near-target design")
    old = ordered(offsets)
    inside = old[:k]
    found = {}

    def record(event, changed):
        distance = max(abs(changed[i] - x) for i, x in offsets.items())
        if event not in found or distance < found[event][0]:
            found[event] = distance, changed

    for i, x in offsets.items():
        crossing = dict(offsets)
        crossing[i] = 1 if x <= 0 else 0
        record("membership", crossing)
        if i in inside or (x > 0 and len(inside) < k):
            record("selection", crossing)
        if not old:
            record("empty", crossing)
    if old:
        record("empty", {i: max(x, 1) for i, x in offsets.items()})

    if len(inside) == k:
        for i in inside:
            for j in offsets.keys() - set(inside):
                # By two steps j can reach -1 and i can reach zero.
                for radius in (1, 2):
                    a, b = min(0, offsets[i] + radius), offsets[j] - radius
                    if (b, j) < (a, i):
                        moved = dict(offsets)
                        moved[i], moved[j] = a, b
                        record("selection", moved)
                        if j in old:
                            record("fixed", moved)
                        break
    return found


def changes(before, after, k):
    same = set(before) == set(after)
    selected = set(before[:k]) != set(after[:k])
    return dict(membership=not same, empty=bool(before) != bool(after),
                selection=selected, fixed=same and selected)


def audit(target, start, k, anchors):
    # Nine earlier reviews stay eligible and in the first nine throughout
    # the two-step search, even if they independently move by two steps.
    assert not anchors or (k == 10 and len(anchors) == 9 and max(anchors.values()) + 2 < -3)

    def actual(point):
        rows = [(i, adjacent(target, x)) for i, x in {**anchors, **point}.items()]
        return queue(rows, target)

    before = actual(start)
    assert before == ordered({**anchors, **start})
    events = ("selection", "fixed") if anchors else ("membership", "empty", "selection", "fixed")
    # Independent reference enumerates all 125 combinations through the
    # proven radius bound. Use the existing FP32 source rule for every call.
    best = {}
    for shift in product(range(-2, 3), repeat=len(start)):
        point = {i: x + d for (i, x), d in zip(start.items(), shift, strict=True)}
        flags = changes(before, actual(point), k)
        radius = max(map(abs, shift))
        for event in events:
            if flags[event]:
                best[event] = min(radius, best.get(event, 3))

    witnesses = margins(start, k - len(anchors))
    for event in events:
        if event not in witnesses:
            assert event not in best
            continue
        radius, moved = witnesses[event]
        assert set(moved) == set(start) and radius == best[event]
        assert radius == max(abs(moved[i] - start[i]) for i in start)
        assert changes(before, actual(moved), k)[event]
    return best


def check():
    if not __debug__:
        raise RuntimeError("Assertions required")
    assert TARGETS == (.82, .80, .85)
    ids = (7, 3, 5)
    anchors = {100 + j: -30 + j for j in range(9)}
    summary = {}
    for target in TARGETS:
        assert all(adjacent(target, i) - adjacent(target, 0) == i * 2**-24 for i in range(-32, 4))
        counts = {}
        for case in product((-1, 0, 1), repeat=3):
            start = dict(zip(ids, case, strict=True))
            first = audit(target, start, 1, {})
            short = audit(target, start, 10, {})
            tenth = audit(target, start, 10, anchors)
            assert first["selection"] == tenth["selection"] and first.get("fixed") == tenth.get("fixed")
            assert short["membership"] == first["membership"] == short["selection"]
            assert short["empty"] == first["empty"] and "fixed" not in short
            for event in ("membership", "empty", "selection", "fixed"):
                histogram = counts.setdefault(event, [0, 0, 0])  # impossible, 1 ULP, 2 ULPs
                histogram[first.get(event, 0)] += 1
        assert counts["membership"] == [0, 26, 1]
        assert counts["empty"] == [0, 8, 19]
        assert counts["fixed"][0] == 7  # fewer than two eligible cards
        summary[str(target)] = counts
    assert len({str(x) for x in summary.values()}) == 1
    rejected = 0
    for bad in ({}, {7: 2}, {7: -2}, {7: False}, {"7": 0}):
        try:
            margins(bad, 1)
        except ValueError:
            rejected += 1
        else:
            raise RuntimeError("unsupported case accepted")
    return dict(histograms=summary, pools=81, comparisons=81 * 3 * 125,
                rejected=rejected, verdict=None)


if __name__ == "__main__":
    print(check())
