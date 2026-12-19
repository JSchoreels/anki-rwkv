"""Independent exact synthetic ranking checks for both clocks."""
from check_session_auc import auc, paired
from check_session_evidence import reject, require
from session_auc import paired_ranks
from session_order import bind


def check():
    ids = [9, 3, 4]
    faults = 0
    for clock in ("live", "boundary"):
        a = [(uid, i+1, clock, 3 if uid == 4 else i%4+1, (i%5)/4)
             for uid, size in zip(ids, [11, 26, 5], strict=True) for i in range(size)]
        b = [(*r[:-1], 1-r[-1]) for r in a]
        result = paired_ranks(ids, a, b, clock)
        require(result["included"] == [9, 3] and result["excluded"] == [4])
        _, cells = bind(ids, dict(none=a, history=b))
        delta, used, skipped = paired(cells["none"], cells["history"], clock)
        require((delta, used, skipped) == (result["change"], {0, 1}, {2}))
        for name, rows in cells.items():
            for i in used:
                score, ties, total = auc([r for r in rows if r[0] == i])
                r = result["counts"][name][ids[i]]
                require((score, ties, total) == (r["auc"], r["ties"], r["pairs"]))
                require(r["correct"] == round(total*score - ties/2))
        for bad in (b[::-1], b[:-1], [b[0], *b], [(9, 1, clock, 4, .5), *b[1:]],
                    [(*b[0][:-1], float("nan")), *b[1:]], [(*b[0][:-1], 1.1), *b[1:]]):
            reject(paired_ranks, ids, a, bad, clock)
            faults += 1
        reject(paired_ranks, ids, a, b, "live" if clock == "boundary" else "boundary")
        reject(paired_ranks, [4], a[-5:], b[-5:], clock)
        faults += 2

    # 100,000 misses at .5. Half of the hits tie, the other half rank above every miss.
    n = 100_000
    a = [(9, i+1, "boundary", 1 if i < n else 3, .5) for i in range(2*n)]
    b = [(*r[:-1], 1. if i >= n+n//2 else .5) for i, r in enumerate(a)]
    result = paired_ranks([9], a, b, "boundary")
    require(result["counts"]["none"][9] == dict(correct=0, ties=n*n, pairs=n*n, auc=.5))
    require(result["counts"]["history"][9] == dict(correct=n*n//2, ties=n*n//2, pairs=n*n, auc=.75))
    require(result["change"] == .25)
    return dict(rows=len(a), faults=faults, counts=result["counts"])
