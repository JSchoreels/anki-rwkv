"""Synthetic paired scheduling uncertainty. No scoring admission or model choice."""
from dataclasses import astuple, replace
from itertools import product
import json
from math import fsum, isclose, log, log1p
from statistics import fmean

from check_session_contrasts import limits
from check_session_coverage import coverage, packet
from check_session_endpoints import Review
from check_session_evidence import digest, reject, require
from check_session_score_pins import MODES, route
from session_auc import ranks
from session_rank_stream import ARMS, reduce_block
from session_recall import f32
from session_report_stream import Calibration

OUTCOMES = {19: (0, 1, 0), 3: (0, 0, 1, 0, 1), 8: (0, 1, 1, 1)}
VIEWS = ("full", "matched", "boundary")
METRICS = ("loss", "auc", "bias", "ece")
DRAWS = tuple(product(OUTCOMES, repeat=3))


def score(case, arm, u, i, clock):
    # The first visit is deliberately misleading. Only later visits are known.
    if arm == "none":
        return .5
    if i == 1:
        return 1.
    hit = OUTCOMES[u][i-1]
    strength = (12 if clock == "live" else 8) + case - (i % 2)
    return (strength if hit else 16-strength) / 16


def witness(source):
    return digest([(*astuple(e), card, prev, sub, why) for e, card, prev, sub, why in source])


def fabricate(case):
    specs = [(u, [Review(7, 100*i, 25) for i in range(1, len(ys)+1)],
              [3 if y else 1 for y in ys]) for u, ys in OUTCOMES.items()]
    sources, counts, _, _ = coverage(specs)
    require((counts["live"], counts["boundary"]) == (12, 9))
    files, pins = {}, {}
    for u, source in sources.items():
        for arm in ARMS:
            rows = []
            for e, card, prev, sub, why in source:
                fields = []
                for c in ("live", "boundary"):
                    p = score(case, arm, u, e.review, c)
                    fields.append([1-p, p, f32(min(1-1e-5, max(1e-5, p)))]
                                  if c == "live" or prev else None)
                rows.append([u, e.review, card, prev, e.grade, sub, why, *fields])
            files[u, arm], pins[u, arm] = packet(arm, rows)
    return sources, files, pins


def collect(sources, files, pins, masks, expected):
    require(tuple(sources) == tuple(OUTCOMES) and tuple(files) == tuple(pins))
    table = {}
    for u, source in sources.items():
        require(witness(source) == masks[u])
        for a in ARMS:
            data = files[u, a]
            reduce_block(u, source, a, data, pins[u, a])
            groups = {v: [] for v in VIEWS}
            for (event, _, _, _, why), line in zip(source, data[1].splitlines(), strict=True):
                if not (event.instant and event.benchmark):
                    continue
                live, boundary = json.loads(line)[-2:]
                for v in VIEWS:
                    if v != "full" and why != "paired":
                        continue
                    _, raw, clipped = boundary if v == "boundary" else live
                    groups[v].append((event.review, event.grade, raw, clipped))
            for v, rows in groups.items():
                require(tuple(i for i, *_ in rows) == expected[u, v] and rows)
                ranked = ranks([(u, i, v, g, p) for i, g, p, _ in rows])
                loss = fmean(-log(c) if g > 1 else -log1p(-c) for _, g, _, c in rows)
                table[u, a, v] = (loss, ranked and ranked["auc"], [(p, int(g > 1)) for _, g, p, _ in rows])
    return table


def metrics(table, ids, a, v):
    cells = [table[u, a, v] for u in ids]
    bins = Calibration()
    for _, _, rows in cells:
        for p, y in rows:
            bins.add(p, y)
    _, bias, ece = bins.result()
    valid = [auc for _, auc, _ in cells if auc is not None]
    return fmean(loss for loss, _, _ in cells), fmean(valid) if valid else None, bias, ece


def oracle(case, ids, a, v):
    # Independent ordinal selection, explicit hit/miss comparisons and pooled residuals.
    losses, aucs, errors = [], [], []
    for u in ids:
        obs = [(score(case, a, u, i, "boundary" if v == "boundary" else "live"), y)
               for i, y in enumerate(OUTCOMES[u], 1) if i > 1 or v == "full"]
        loss = []
        for p, y in obs:
            clipped = f32(1-1e-5) if p == 1 else p
            loss.append(-log(clipped if y else 1-clipped))
            errors.append((p, p-y))
        losses.append(fsum(loss)/len(loss))
        pairs = [(p, q) for p, y in obs if y for q, z in obs if not z]
        if pairs:
            aucs.append(sum(.5 if p == q else float(p > q) for p, q in pairs)/len(pairs))
    ece = sum(abs(fsum(e for p, e in errors if min(9, int(10*p)) == j)) for j in range(10))
    return (fsum(losses)/len(ids), fsum(aucs)/len(aucs) if aucs else None,
            abs(fsum(e for _, e in errors))/len(errors), ece/len(errors))


def difference(left, right):
    return None if left is None or right is None else left-right


def evaluate(case, table):
    require([u for u in OUTCOMES if table[u, "history", "matched"][1] is None] == [8])
    results = {}
    for ids in DRAWS:
        delta = {}
        for v in VIEWS:
            scores = {}
            for a in ARMS:
                scores[a] = metrics(table, ids, a, v)
                for x, y in zip(scores[a], oracle(case, ids, a, v), strict=True):
                    require(x == y if y is None else x is not None and isclose(x, y, abs_tol=1e-12))
            for j, k in enumerate(METRICS):
                delta[v, k] = difference(scores["history"][j], scores["none"][j])
        for k in METRICS:
            delta["timing", k] = difference(delta["matched", k], delta["boundary", k])
            delta["membership", k] = difference(delta["full", k], delta["matched", k])
        results[ids] = delta
    point = results[tuple(OUTCOMES)]
    require(point["timing", "loss"] < 0 < point["full", "loss"] - point["boundary", "loss"])
    intervals, missing = {}, {}
    for key in point:
        values = [d[key] for d in results.values()]
        missing[key] = values.count(None)
        intervals[key] = None if missing[key] else limits(values, .95)
        require(missing[key] == int(key[1] == "auc" and key[0] != "full"))
        require((intervals[key] is None) == bool(missing[key]))
        if intervals[key] is not None:
            require(intervals[key] == (min(values), max(values)))
    return sum(x is None for x in intervals.values())


def check():
    rejected = withheld = 0
    expected = {(u, v): tuple(range(1 if v == "full" else 2, len(ys)+1))
                for u, ys in OUTCOMES.items() for v in VIEWS}
    for case, (size, mode) in enumerate(product(("SM238", "SM239"), MODES)):
        require(route(size+"-NONE", mode) == route(size+"-HISTORY", mode))
        sources, files, pins = fabricate(case)
        masks = {u: witness(s) for u, s in sources.items()}
        table = collect(sources, files, pins, masks, expected)
        withheld += evaluate(case, table)
        u = 3
        first, *rest = sources[u]
        altered = [(replace(first[0], benchmark=False), *first[1:]), *rest]
        reject(collect, {**sources, u: altered}, files, pins, masks, expected)
        reject(collect, sources, files, pins, masks, {**expected, (u, "matched"): (2, 3, 4)})
        key = u, "history"
        rows = [json.loads(line) for line in files[key][1].splitlines()]
        require(rows[-1][-1] != rows[-1][-2])
        rows[-1][-2:] = rows[-1][-2:][::-1]
        swapped, swap_pin = packet("history", rows)
        reject(collect, sources, {**files, key: swapped}, pins, masks, expected)
        # A rehashed pair is structurally valid but violates the clock oracle.
        altered = collect(sources, {**files, key: swapped}, {**pins, key: swap_pin}, masks, expected)
        reject(evaluate, case, altered)
        rows[-1][-2:] = rows[-1][-2:][::-1]
        rows[-1][1] += 1
        wrong, repinned = packet("history", rows)
        reject(collect, sources, {**files, key: wrong}, {**pins, key: repinned}, masks, expected)
        rejected += 5
    require(withheld == 16 and rejected == 20)
    return dict(cases=4, draws=len(DRAWS), excluded_history_count=1,
                undefined_draws_per_affected_interval=1, withheld=withheld,
                reversals=4, rejected=rejected, verdict=None)
