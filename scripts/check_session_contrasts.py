"""Synthetic references for the public session studies. No model or data access."""
import math
from fractions import Fraction
from itertools import groupby, product
from random import Random
from statistics import fmean

from check_session_evidence import reject, require


def paired_losses(arms, names):
    """Keep ordered history and event IDs, endpoint and grade identical across arms."""
    require(set(arms) == set(names))
    control = arms[names[0]]
    keys = [row[:-1] for row in control]
    require(keys and keys == sorted(keys) and len({k[:2] for k in keys}) == len(keys))
    require(all(clock == "live" and grade in (1, 2, 3, 4) for _, _, clock, grade in keys))
    per_history = {}
    for arm in names:
        rows = arms[arm]
        require([r[:-1] for r in rows] == keys)
        require(all(math.isfinite(r[-1]) and r[-1] >= 0 for r in rows))
        per_history[arm] = [fmean(r[-1] for r in group)
                            for _, group in groupby(rows, key=lambda x: x[0])]
    return per_history


def contrasts(table, sample):
    means = {arm: fmean(v[i] for i in sample) for arm, v in table.items()}
    n, h = means["none"], means["history"]
    require(n > 0)
    result = {"history_pct": 100 * (h - n) / n}
    if "gap" in means:
        g, b = means["gap"], means["both"]
        result.update(gap_without_history=g-n, gap_with_history=b-h,
                      history_with_gap=b-g, history_without_gap=h-n,
                      interaction=(b-g)-(h-n))
    return result


def limits(values, coverage):
    """Two-sided empirical quantiles, using the inverse CDF."""
    ordered = sorted(values)
    require(ordered and all(math.isfinite(x) for x in ordered))
    require(type(coverage) in (float, Fraction) and 0 < coverage < 1)
    tail = (1 - Fraction(str(coverage))) / 2
    return tuple(ordered[math.ceil(q*len(ordered))-1] for q in (tail, 1-tail))


def paired_intervals(arms, names, draws, seed, coverages):
    """Caller supplies all resampling choices. Each draw uses the same indices across cells."""
    require(type(draws) is int and draws > 0 and type(seed) is int)
    require(tuple(names) in (("none", "history"), ("none", "history", "gap", "both")))
    table = paired_losses(arms, names)
    n = len(table["none"])
    point = contrasts(table, range(n))
    require(coverages and coverages.keys() <= point.keys())
    samples = {key: [] for key in coverages}
    rng = Random(seed)
    for _ in range(draws):
        draw = contrasts(table, [rng.randrange(n) for _ in range(n)])
        for key in samples:
            samples[key].append(draw[key])
    return {key: (point[key], limits(values, coverages[key])) for key, values in samples.items()}


def check_intervals():
    require(limits(range(1, 2001), .975) == (25, 1975))
    require(limits(range(1, 2001), .95) == (50, 1950))
    require(limits([-1]*1974 + [0]*26, .975) == (-1, 0))
    require(limits([0]*2000, .975) == (0, 0))
    # Different history lengths, exact cancellation across cells, seeded test inputs only.
    arms = {name: [(i, j, "live", 3, (v+i)/16) for i in range(7) for j in range(i+1)]
            for name, v in zip(("none", "history", "gap", "both"), (2, 1, 2, 1))}
    bounds = {"history_pct": .975, "interaction": .95}
    args = (tuple(arms), 2000, 41, bounds)
    result = paired_intervals(arms, *args)
    require(result == paired_intervals(dict(reversed(list(arms.items()))), *args))
    require(result["interaction"] == (0, (0, 0)))
    # Independent reference, sorted percentages computed from integer sums.
    rng = Random(41)
    ordered = sorted(-700 / (14 + sum(rng.randrange(7) for _ in range(7))) for _ in range(2000))
    point, interval = result["history_pct"]
    require(point == -20 and all(math.isclose(x, y) for x, y in zip(interval, (ordered[24], ordered[1974]))))
    tiny = ("none", "history")
    require(paired_intervals({k: arms[k] for k in tiny}, tiny, 2000, 41,
                             {"history_pct": .975})["history_pct"] == result["history_pct"])
    reject(paired_intervals, {**arms, "gap": arms["gap"][1:]}, *args)
    reject(paired_intervals, arms, tuple(arms), 0, 41, bounds)
    reject(paired_intervals, arms, tuple(arms), 2000, None, bounds)
    for invalid in (0., 1., math.nan):
        reject(limits, [1.], invalid)
    print("Exact interval ranks, deterministic paired draws and ties verified on invented histories.")


def check():
    # Unequal history lengths make an accidental review-weighted estimate visible.
    keys = [(i, j, "live", 1+j%4) for i in range(4) for j in range(1+i)]
    base = [1, 2, 3, 4]
    losses = dict(none=base, history=[2, 2, 3, 3], gap=[2, 3, 4, 5], both=[3, 3, 4, 5])
    arms = {a: [(*key, v[key[0]]/8) for key in keys] for a, v in losses.items()}
    small = paired_losses(arms, ("none", "history", "gap", "both"))
    tiny = paired_losses({k: arms[k] for k in ("none","history")}, ("none","history"))
    require(contrasts(small, range(4))["history_pct"] == 0)
    require(fmean(r[-1] for r in arms["history"]) < fmean(r[-1] for r in arms["none"]))
    primary, secondary = [], []
    for draw in product(range(4), repeat=4):
        x, y = contrasts(small, draw), contrasts(tiny, draw)
        expected = 100*(draw.count(0)-draw.count(3))/sum(i+1 for i in draw)
        require(y == {"history_pct": x["history_pct"]} and math.isclose(x["history_pct"], expected))
        require(x["interaction"] == draw.count(3)/32)
        require(x["gap_without_history"] == 1/8)
        require(x["gap_with_history"] - x["gap_without_history"] == x["interaction"])
        primary.append(x["history_pct"])
        secondary.append(x["interaction"])
    require(limits(primary, .975) == (-300/14, 60))
    require(limits(primary, .95) == (-20, 50))
    require(limits(secondary, .95) == (0, 3/32))
    rows = arms["both"]
    bad = [rows[:-1], rows[::-1], [rows[1], *rows[1:]]]
    for field, value in ((0, 7), (1, 8), (2, "boundary"), (3, 4),
                         (4, float("nan")), (4, float("inf")), (4, -1)):
        first = list(rows[0])
        first[field] = value
        bad.append([tuple(first), *rows[1:]])
    for variant in bad:
        reject(paired_losses, {**arms, "both": variant}, tuple(arms))
    reject(paired_losses, arms, tuple(tiny))
    reject(paired_losses, {a: [r[0], *r] for a, r in arms.items()}, tuple(arms))
    print("256 paired draws per size, 12 invalid comparisons rejected. Synthetic checks only.")


if __name__ == "__main__":
    check()
    check_intervals()
