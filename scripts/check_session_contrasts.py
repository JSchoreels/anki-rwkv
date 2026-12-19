"""Synthetic references for the public session studies. No model or data access."""
import math
from itertools import groupby, product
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
    tail = (1-coverage)/2
    return tuple(ordered[math.ceil(q*len(ordered))-1] for q in (tail, 1-tail))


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
