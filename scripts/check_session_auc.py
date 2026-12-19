"""Synthetic, independent check of equal-history recall discrimination."""
from bisect import bisect_left, bisect_right
from itertools import groupby
from statistics import fmean

from check_session_evidence import reject, require


def auc(rows):
    """Compare a rank calculation to all pairs on small invented fixtures."""
    hit = [p for _, _, _, grade, p in rows if grade != 1]
    miss = sorted(p for _, _, _, grade, p in rows if grade == 1)
    if not hit or not miss:
        return None
    ties = sum(p == q for p in hit for q in miss)
    correct = sum(p > q for p in hit for q in miss)
    ranks = sum(bisect_left(miss, p) + bisect_right(miss, p) for p in hit)
    require(ranks == 2*correct + ties)
    n = len(hit)*len(miss)
    return ranks/(2*n), ties, n


def paired(control, candidate, endpoint):
    keys = [r[:-1] for r in control]
    require(endpoint in ("live", "boundary") and keys and keys == sorted(keys))
    require(len({k[:2] for k in keys}) == len(keys))
    require(all(clock == endpoint and grade in (1, 2, 3, 4) for _, _, clock, grade in keys))
    require(keys == [r[:-1] for r in candidate])
    require(all(0 <= r[-1] <= 1 for rows in (control, candidate) for r in rows))
    results = [{i: auc(list(group)) for i, group in groupby(rows, key=lambda r: r[0])}
               for rows in (control, candidate)]
    a, b = results
    defined = {i for i in a if a[i] is not None}
    require(defined and defined == {i for i in b if b[i] is not None})
    return fmean(b[i][0]-a[i][0] for i in defined), defined, a.keys()-defined


def check():
    for endpoint in ("live", "boundary"):
        # Many remembered cards in the first history, many lapses in the second.
        rows = [(0, i, endpoint, 1 if i == 0 else 3) for i in range(9)]
        rows += [(1, i, endpoint, 2 if i == 0 else 1) for i in range(7)]
        rows += [(2, 0, endpoint, 4), (3, 0, endpoint, 1)]
        a = [(*r, .85-.7*r[0]-.05*(r[3] != 1)) for r in rows[:16]]
        b = [(*r, .15+.7*r[0]+.05*(r[3] != 1)) for r in rows[:16]]
        require(auc(a)[0] > auc(b)[0])
        a.extend((*r, .5) for r in rows[16:])
        b.extend((*r, .5) for r in rows[16:])
        require(paired(a, b, endpoint) == (1., {0, 1}, {2, 3}))
        require(paired(b, a, endpoint)[0] == -1.)
        tied = [(*r, .6) for r in rows]
        require(auc(tied[:9]) == (.5, 8, 8))
        require(paired(a, tied, endpoint)[0] == .5)
        reject(paired, a[16:], b[16:], endpoint)
        for field, value in ((1, 88), (2, "wrong"), (3, 3), (4, float("nan"))):
            first = list(b[0])
            first[field] = value
            reject(paired, a, [tuple(first), *b[1:]], endpoint)
        reject(paired, a, b[:-1], endpoint)
        reject(paired, a, b[::-1], endpoint)
    print("Both endpoints detected pooled reversals, ties and undefined AUC. 14 invalid pairs rejected.")


if __name__ == "__main__":
    check()
