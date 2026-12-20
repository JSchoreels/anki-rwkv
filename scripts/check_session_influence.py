"""Exact point-criterion sensitivity on paired, invented per-history summaries."""
from fractions import Fraction
from itertools import combinations, product
from math import isfinite

from check_session_evidence import reject, require


def distance(margins):
    """Positive favors passing. For each k, take the most adverse k omissions."""
    if not margins:
        return dict(n=0, passed=None, omit=None)
    score = sum(margins.values())
    passed = score >= 0
    worst = sorted(margins, key=margins.get, reverse=passed)
    # Dropping every defined history gives no criterion, never a reversal.
    for k, user in enumerate(worst[:-1], 1):
        score -= margins[user]
        if (score >= 0) != passed:
            return dict(n=len(margins), passed=passed, omit=worst[:k])
    return dict(n=len(margins), passed=passed, omit=None)


def report(roster, records):
    # Each row has a history ID, two paired mean loss tuples and paired raw AUC
    # (None for a single-class history). No resampling or changing the full report.
    require(roster and all(type(u) is int and u > 0 for u in roster))
    require(len(set(roster)) == len(roster))
    columns = dict(live={}, boundary={}, auc={})
    excluded = []
    for expected, (user, live, boundary, auc) in zip(roster, records, strict=True):
        require(type(user) is int and expected == user)
        for key, pair in zip(columns, (live, boundary, auc), strict=True):
            if key == "auc" and pair is None:
                excluded.append(user)
                continue
            require(isinstance(pair, tuple) and len(pair) == 2)
            require(all(type(x) in (float, int) and isfinite(x) and x >= 0 for x in pair))
            reference, candidate = map(Fraction, pair)
            if key == "auc":
                require(max(pair) <= 1)
                columns[key][user] = candidate - reference
            else:
                # A strictly positive control keeps every nonempty subset defined.
                require(reference > 0)
                scale = Fraction(1999, 2000) if key == "live" else 1
                columns[key][user] = scale * reference - candidate
    cells = {key: distance(values) for key, values in columns.items()}
    # A canonical witness uses roster order for exact ties. Overlap need not be unique.
    overlaps = {}
    for a, b in combinations(cells, 2):
        x, y = cells[a]["omit"], cells[b]["omit"]
        overlaps[a + "_" + b] = [u for u in roster if u in x and u in y] if x and y else None
    return dict(cells=cells, excluded=excluded, overlaps=overlaps, verdict=None)


def point(records, key):
    """Independent criterion from ratios of means or a paired AUC difference."""
    idx = {"live": 1, "boundary": 2, "auc": 3}[key]
    pairs = [row[idx] for row in records if row[idx] is not None]
    if not pairs:
        return None
    ref, alt = (sum(map(Fraction, arm)) / len(pairs) for arm in zip(*pairs, strict=True))
    if key == "auc":
        return alt >= ref
    return alt / ref - 1 <= (Fraction(-1, 2000) if key == "live" else 0)


def verify(records, result):
    for key, cell in result["cells"].items():
        full = point(records, key)
        assert full == cell["passed"] and point([], key) is None
        witness = cell["omit"]
        minimum = None
        for size in range(1, len(records)):
            for keep in combinations(records, len(records) - size):
                value = point(keep, key)
                if value is not None and value != full and minimum is None:
                    minimum = size
        assert minimum == (len(witness) if witness else None)
        if witness:
            kept = [row for row in records if row[0] not in witness]
            assert point(kept, key) is (not full)


def check():
    if not __debug__:
        raise RuntimeError("Assertions required")
    ids = (9, 2, 5, 3, 8, 1)
    rows = tuple((u, (2000*i/8192, (1999*i-d)/8192), (.5, .5-e/128),
                  None if a is None else (.5, .5+a/16))
                 for i, (u, d, e, a) in enumerate(zip(ids, (4, 3, -2, -1, -1, 0),
                                                      (4, 2, 2, -1, 0, 0),
                                                      (-3, -2, 1, 1, None, None), strict=True), 1))
    outcome = report(ids, rows)
    verify(rows, outcome)
    assert outcome["excluded"] == [8, 1]
    assert outcome["cells"] == dict(live=dict(n=6, passed=True, omit=[9]),
                                    boundary=dict(n=6, passed=True, omit=[9, 2, 5]),
                                    auc=dict(n=4, passed=False, omit=[9]))
    assert list(outcome["overlaps"].values()) == [[9], [9], [9]]

    # Include exact equality, both directions, ties, no possible flip and no defined AUC.
    for pattern in product((-1, 0, 1), repeat=4):
        fixture = tuple((u, (2000/4096, (1999-d)/4096), (.5, .5+d/16),
                         None if d == 0 else (.5, .5+d/16))
                        for u, d in zip(ids[:4], pattern, strict=True))
        result = report(ids[:4], fixture)
        verify(fixture, result)
        if not any(pattern):
            assert result["cells"]["auc"] == dict(n=0, passed=None, omit=None)
            for key in ("live", "boundary"):
                assert result["cells"][key] == dict(n=4, passed=True, omit=None)

    u, live, boundary, auc = rows[0]
    bad = (rows[::-1], rows[:-1], rows[:1] + rows[:1] + rows[2:],
           ((u, (0, .1), boundary, auc),) + rows[1:],
           ((u, live, (0, .1), auc),) + rows[1:],
           ((u, live, boundary, (1.1, .2)),) + rows[1:],
           ((u, live, boundary, (.5, None)),) + rows[1:],
           ((u, (float("nan"), .1), boundary, auc),) + rows[1:])
    for trial in bad:
        reject(report, ids, trial)
    reject(report, (), ())
    reject(report, ids[:1] + ids[:1] + ids[2:], rows)
    return dict(outcome, patterns=81, rejected=len(bad)+2)


if __name__ == "__main__":
    print(check())
