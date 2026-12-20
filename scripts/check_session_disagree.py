"""Audit an equal-history decomposition on invented previous-answer outcomes."""
from copy import deepcopy
from itertools import product
from math import fsum, isclose, log, log1p
from statistics import fmean

from check_session_contrasts import limits
from check_session_coverage import coverage, packet
from check_session_endpoints import Review
from check_session_evidence import reject, require
from check_session_score_report import PAIRS
from session_pool import TARGETS
from session_rank_stream import ARMS, reduce_block

# Grade, control and history recall in sixty-fourths. Only the recorded card
# has a grade. The first history deliberately exchanges two due decisions.
ROWS = {
    19: ((3, 56, 48), (1, 48, 56), (1, 48, 8), (4, 56, 63)),
    3: ((1, 48, 16), (2, 52, 52)),
    8: ((1, 48, 12), (4, 56, 53), (2, 54, 53)),
}
CELLS = ("both", "neither", "history", "control")
RESAMPLES = tuple(product(ROWS, repeat=len(ROWS)))


def fixture(size):
    # The second size has a different unchanged-card benefit.
    return {uid: [(g, c, h + (4 if size == 1 and h <= 16 else 0)) for g, c, h in rows]
            for uid, rows in ROWS.items()}


def build(data):
    sources, packets, truth = {}, {}, {}
    for uid, choices in data.items():
        events = [Review(7, 100, 25, instant=False), Review(8, 200, 25, instant=False)]
        events += [Review(7+i%2, 300+100*i, 25) for i in range(len(choices))]
        grades = [3, 2] + [g for g, _, _ in choices]
        source = coverage([(uid, events, grades)])[0][uid]
        sources[uid] = source
        for a, arm in enumerate(ARMS, 1):
            rows = []
            for e, card, previous, sub, why in source:
                live = boundary = None
                if why == "paired":
                    p = choices[e.review-3][a]/64
                    live = [.5, .5, .5]
                    boundary = [1-p, p, p]
                    truth[uid, e.review, arm] = p
                rows.append([uid, e.review, card, previous, e.grade, sub, why, live, boundary])
            packets[uid, arm] = rows
    return sources, packets, truth


def partition(sources, packets, truth, target):
    require(set(packets) == set(product(sources, ARMS)))
    result = {}
    seen = set()
    for uid, source in sources.items():
        for arm in ARMS:
            # Even fault packets have freshly computed transport hashes.
            reduce_block(uid, source, arm, *packet(arm, packets[uid, arm]))
        cells = result[uid] = {key: [] for key in CELLS}
        for pos, (event, card, previous, _, why) in enumerate(source):
            if why != "paired":
                continue
            values = []
            for arm in ARMS:
                raw, clipped = packets[uid, arm][pos][-1][1:]
                key = uid, event.review, arm
                require(key not in seen and raw == truth.get(key))
                seen.add(key)
                hit = event.grade > 1
                due = raw <= target
                loss = -log(clipped) if hit else -log1p(-clipped)
                values.append((due, loss, int(not hit and not due), int(hit and due)))
            a, b = values
            name = ("both" if b[0] else "control") if a[0] else ("history" if b[0] else "neither")
            cells[name].append((event.review, card, previous, b[1]-a[1], *a[2:], *b[2:]))
    require(seen == set(truth))
    return result


def estimate(cells, ids):
    # Contributions use each history's entire matched denominator, including
    # zero for an empty cell. A conditional mean for an empty cell is undefined.
    # Count, loss contribution, then deferred misses and due passes per arm.
    out = {}
    for key in CELLS:
        buckets = [cells[u][key] for u in ids]
        rows = [r for bucket in buckets for r in bucket]
        effect = fmean(fsum(r[3] for r in bucket)/sum(map(len, cells[u].values()))
                       for u, bucket in zip(ids, buckets, strict=True))
        out[key] = (len(rows), effect, *(sum(r[i] for r in rows) for i in range(4, 8)))
    return out


def oracle(data, ids, target):
    # Classify using integer cutoffs, then calculate each arm independently.
    cutoff = {.82: 52, .80: 51, .85: 54}[target]
    totals = {k: [0]*6 for k in CELLS}
    direct = []
    for uid in ids:
        history = data[uid]
        for g, c, h in history:
            k = ("neither", "history", "control", "both")[2*(c <= cutoff)+(h <= cutoff)]
            row = totals[k]
            row[0] += 1
            for arm, score in enumerate((c, h)):
                sign = 2*arm-1
                loss = -log((score if g > 1 else 64-score)/64)
                contribution = sign*loss/len(history)/len(ids)
                direct.append(contribution)
                row[1] += contribution
                row[2+2*arm] += int(g == 1 and score > cutoff)
                row[3+2*arm] += int(g > 1 and score <= cutoff)
    return totals, fsum(direct)


def check():
    require(TARGETS == (.82, .80, .85) and ARMS == ("none", "history"))
    cases = faults = reversals = empty_checks = 0
    intervals = []
    for size, names in enumerate(PAIRS):
        data = fixture(size)
        sources, packets, truth = build(data)
        for target in TARGETS:
            cells = partition(sources, packets, truth, target)
            cases += 1
            require(cells[3]["control"] == cells[3]["history"] == [])
            empty_checks += 2
            require(cells[19]["history"][0][:3] == (3, 7, 1))
            require(cells[19]["control"][0][:3] == (4, 8, 2))
            draws = []
            for ids in (tuple(data), *RESAMPLES):
                measured = estimate(cells, ids)
                independent, total = oracle(data, ids, target)
                for key, got in measured.items():
                    expected = independent[key]
                    require(got[0] == expected[0] and got[2:] == tuple(expected[2:]))
                    require(isclose(got[1], expected[1], abs_tol=1e-14))
                net = fsum(v[1] for v in measured.values())
                require(isclose(net, total, abs_tol=1e-14))
                if not draws:
                    point = measured
                changed = measured["history"][1] + measured["control"][1]
                draws.append((net, changed, *(measured[k][1] for k in CELLS)))
            overall, switched = draws[0][:2]
            require(overall < 0 < switched)
            reversals += 1
            intervals.append(dict(roles=names, target=target, overall=overall, changed=switched,
                                  cells=point, paired95={
                                      key: limits(list(group), .95)
                                      for key, group in zip(("overall", "changed", *CELLS),
                                                            zip(*draws[1:]), strict=True)}))
            for issue in ("swap", "future", "alternative", "denominator"):
                bad = deepcopy(packets)
                stream = bad[19, "history"]
                if issue == "swap":
                    stream[2][-1], stream[3][-1] = stream[3][-1], stream[2][-1]
                    require(sum(r[-1][1] <= target for r in stream[2:4]) == 1)
                elif issue == "future":
                    stream[2][-1] = stream[2][-2]
                elif issue == "alternative":
                    stream[2][2:5] = [8, 2, 1]
                else:
                    stream.pop()
                reject(partition, sources, bad, truth, target)
                faults += 1
    return dict(cases=cases, draws=len(RESAMPLES), rejected=faults, reversals=reversals,
                empty_checks=empty_checks, intervals=intervals, verdict=None)
