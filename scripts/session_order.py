"""Bind history-first evidence to independently supplied roster positions without sorting."""
import math
from itertools import groupby


def ordinal_rows(roster, rows):
    """Return original identities by ordinal and keyed events for paired loss or AUC."""
    ids = tuple(roster)
    if (not ids or any(type(i) is not int or i < 0 for i in ids) or len(set(ids)) != len(ids)):
        raise ValueError("ambiguous roster")
    result = []
    for pos, (original, group) in enumerate(groupby(rows, key=lambda x: x[0])):
        if pos >= len(ids) or ids[pos] != original:
            raise ValueError("unexpected history or order")
        last = 0
        for user, review, clock, grade, value in group:
            if (type(user) is not int or type(review) is not int or review <= last or
                    type(grade) is not int or grade not in range(1, 5) or
                    clock not in ("live", "boundary") or not math.isfinite(value)):
                raise ValueError("unexpected review")
            last = review
            result.append((pos, review, clock, grade, value))
    if not result or result[-1][0] != len(ids)-1:
        raise ValueError("missing histories")
    return ids, result


def bind(roster, cells):
    """Preserve the inverse mapping and require identical event identities in every cell."""
    ids = tuple(roster)
    if not cells:
        raise ValueError("no cells")
    result = {k: ordinal_rows(ids, rows)[1] for k, rows in cells.items()}
    keys = [row[:-1] for row in next(iter(result.values()))]
    if len({key[2] for key in keys}) != 1 or any([r[:-1] for r in v] != keys for v in result.values()):
        raise ValueError("unmatched endpoint, identity or grade")
    return ids, result
