"""Audit pooled and local calibration with invented, exactly representable scores."""
from fractions import Fraction
from math import fsum

from session_order import bind
from session_pool import TARGETS
from session_recall import f32
from session_report_stream import Calibration


ROSTER = (9, 4)
# Each control score k/64 has k remembered outcomes among 64 observations.
# Histories have different lengths and are deliberately in nonnumeric order.
GROUPS = ((9, (51, 52)), (4, (53, 54, 55)))
SIDES = ("due", "defer", "outside")


def fixture(clock, shift):
    control, history = [], []
    for user, groups in GROUPS:
        pos = 0
        for k in groups:
            delta = {52: -shift, 53: shift}.get(k, 0)
            for i in range(64):
                pos += 1
                key = (user, pos, clock, 3 if i < k else 1)
                control.append((*key, k / 64))
                history.append((*key, (k + delta) / 64))
    return control, history


def side(p, target):
    if abs(p - target) > .02:
        return "outside"
    return "due" if p <= target else "defer"


def summarize(roster, control, history, clock, target):
    bind(roster, {"none": control, "history": history})
    if clock not in ("live", "boundary") or target not in TARGETS:
        raise ValueError("unregistered endpoint")
    pooled = [Calibration(), Calibration()]
    fixed = [[] for _ in range(10)]
    local = {s: [[], []] for s in SIDES}
    moved = 0
    for a, b in zip(control, history, strict=True):
        if a[2] != clock:
            raise ValueError("wrong clock")
        p, q = a[4], b[4]
        if not all(0 <= v <= 1 and f32(v) == v for v in (p, q)):
            raise ValueError("expected raw FP32")
        y = int(a[3] > 1)
        group = local[side(p, target)]
        for idx, score in enumerate((p, q)):
            pooled[idx].add(score, y)
            group[idx].append(score - y)
        bucket = min(9, int(p * 10))
        fixed[bucket].append(q - y)
        moved += bucket != min(9, int(q * 10))
    n = len(control)
    result = {}
    for idx, role in enumerate(("none", "history")):
        signed = {s: fsum(local[s][idx]) for s in SIDES}
        count = {s: len(local[s][idx]) for s in SIDES}
        means = {s: signed[s]/count[s] if count[s] else None for s in SIDES}
        total, bias, ece = pooled[idx].result()
        assert sum(count.values()) == total == n and abs(fsum(signed.values()))/n == bias
        cancel = abs(signed["due"]) + abs(signed["defer"]) - abs(signed["due"] + signed["defer"])
        band = count["due"] + count["defer"]
        result[role] = dict(count=count, signed=signed, mean=means, bias=bias, ece=ece,
                            cancellation=cancel/band if band else None)
    fixed_ece = fsum(abs(fsum(bucket)) for bucket in fixed)/n
    result.update(moved=moved, fixed_ece=fixed_ece, migration=result["history"]["ece"] - fixed_ece)
    return result


def verify(result, percent, shift):
    # Independent calculation using integer successes, rational cutoffs and
    # one total per probability group, without the row reader or its buckets.
    target = Fraction(percent, 100)
    for role, step in (("none", 0), ("history", shift)):
        bins = [0]*10
        residuals = dict.fromkeys(SIDES, 0)
        counts = dict.fromkeys(SIDES, 0)
        for k in range(51, 56):
            p = Fraction(k, 64)
            group = ("due" if p <= target else "defer") if abs(p-target) <= Fraction(1, 50) else "outside"
            predicted = k + step * ((k == 53) - (k == 52))
            counts[group] += 64
            residuals[group] += predicted - k
            bins[10 * predicted // 64] += predicted - k
        cell = result[role]
        assert cell["count"] == counts and cell["signed"] == residuals
        assert cell["bias"] == 0 and cell["ece"] == sum(map(abs, bins)) / 320
        assert cell["mean"] == {s: residuals[s] / counts[s] for s in SIDES}
        assert cell["cancellation"] == (step / 64 if percent == 82 else 0)
    assert result["moved"] == 64 and result["fixed_ece"] == 0
    assert result["migration"] == 2 * shift / 320


def check():
    if not __debug__:
        raise RuntimeError("Assertions required")
    assert TARGETS == (.82, .80, .85)
    report = {}
    rejected = 0
    for clock, shift in (("live", 3), ("boundary", 1)):
        a, b = fixture(clock, shift)
        report[clock] = {}
        for target, percent in zip(TARGETS, (82, 80, 85), strict=True):
            result = summarize(ROSTER, a, b, clock, target)
            verify(result, percent, shift)
            report[clock][str(percent)] = result
            outside = [(9, 1, clock, 3, .5)]
            empty = summarize((9,), outside, outside, clock, target)
            for role in ("none", "history"):
                assert empty[role]["cancellation"] is None
                assert all(empty[role]["mean"][s] is None for s in ("due", "defer"))
        other = "boundary" if clock == "live" else "live"
        for trial in (b[:-1], [b[1], b[0], *b[2:]], [(9, 1, other, 3, .5), *b[1:]],
                      [(9, 1, clock, 1, .5), *b[1:]], [(9, 1, clock, 3, .81), *b[1:]]):
            try:
                summarize(ROSTER, a, trial, clock, .82)
            except ValueError:
                rejected += 1
            else:
                raise RuntimeError("missed membership or precision fault")
    return dict(cells=report, rejected=rejected, rows_per_clock=len(a), verdict=None)
