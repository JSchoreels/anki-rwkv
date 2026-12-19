"""Paired raw-recall ranking with exact pair counts and no exhaustive pair loops."""
from itertools import groupby
from statistics import fmean

from session_order import bind


def ranks(rows):
    """Count all lower-scored misses once per hit. Ties earn half credit."""
    misses = hits = correct = ties = 0
    for _, group in groupby(sorted(rows, key=lambda row: row[-1]), key=lambda row: row[-1]):
        good = bad = 0
        for row in group:
            if row[3] == 1:
                bad += 1
            else:
                good += 1
        correct += good * misses
        ties += good * bad
        misses += bad
        hits += good
    count = hits * misses
    if not count:
        return None
    return dict(correct=correct, ties=ties, pairs=count, auc=(2*correct+ties)/(2*count))


def paired_ranks(roster, control, candidate, endpoint):
    ids, cells = bind(roster, {"none": control, "history": candidate})
    if endpoint not in ("live", "boundary"):
        raise ValueError("unknown endpoint")
    results = {}
    for name, rows in cells.items():
        if any(clock != endpoint or not 0 <= score <= 1 for _, _, clock, _, score in rows):
            raise ValueError("invalid probability or clock")
        results[name] = {ids[i]: ranks(list(group)) for i, group in groupby(rows, key=lambda row: row[0])}
    a, b = results["none"], results["history"]
    included = [uid for uid in ids if a[uid] is not None]
    excluded = [uid for uid in ids if a[uid] is None]
    if not included or any((a[u] is None) != (b[u] is None) for u in ids):
        raise ValueError("undefined or unmatched comparison")
    return dict(included=included, excluded=excluded, counts=results,
                change=fmean(b[uid]["auc"] - a[uid]["auc"] for uid in included))
