"""Reduce paired synthetic no-answer traces without assuming that due count captures churn."""
from dataclasses import astuple
from math import isfinite

from check_session_evidence import digest, require
from check_session_guards import selection

TARGETS = (.82, .80, .85)
RESET_MS = 1_800_000


def roster_pin(history, prefix, entries, grid):
    return digest([history, prefix, [astuple(e) for e in entries], grid])


def rank_delta(old, new):
    """Report top changes only where defined. Use card IDs for ties before this step."""
    comparable = min(len(old), len(new))
    return dict(top_changed=old[0] != new[0] if comparable else None,
                overlap10=len(set(old[:10]) & set(new[:10])) if comparable >= 10 else None,
                comparable=comparable)


def reduce_series(series, grid):
    """Transitions compare adjacent observations. A reversal is a repeat crossing by a card."""
    old, crossed = series[0], set()
    steps = []
    for prev_ms, ms, new in zip(grid[:-1], grid[1:], series[1:], strict=True):
        a, b = set(old), set(new)
        entered, left = b-a, a-b
        common = a & b
        changed = entered | left
        steps.append(dict(ms=ms, reset=prev_ms < RESET_MS <= ms,
                          count=len(new), added=len(entered), removed=len(left),
                          flat_swap=bool(entered) and len(entered) == len(left),
                          reversals=len(changed & crossed), reopened=not old and bool(new),
                          eligible=rank_delta(old, new),
                          common=rank_delta([i for i in old if i in common], [i for i in new if i in common])))
        crossed.update(changed)
        old = new
    counts = [len(row) for row in series]
    return dict(initial=counts[0], span=max(counts)-min(counts), steps=steps)


def compare(history, prefix, entries, grid, trusted, packets, score_pins):
    """One history and fixed prefix per call. Packets contain raw recalls at each clock."""
    ids = tuple(e.card for e in entries)
    require(ids and len(ids) == len(set(ids)) and all(type(i) is int for i in ids))
    require(len(grid) >= 2 and grid[0] == 0 and all(type(t) is int for t in grid))
    require(all(x < y for x, y in zip(grid, grid[1:])))
    require(all(e.kind in ("review", "intra", "inter") for e in entries))
    require(trusted == roster_pin(history, prefix, entries, grid))
    require(set(score_pins) == set(packets) == {"none", "history"})
    by_card = {e.card: e for e in entries}
    output = {}
    for arm, packet in packets.items():
        name, h, p, source, frames = packet
        require((name, h, p, source) == (arm, history, prefix, trusted))
        scores = []
        for ms, (actual, rows) in zip(grid, frames, strict=True):
            require(type(actual) is int and actual == ms)
            require(tuple(c for c, _ in rows) == ids)
            require(all(type(c) is int and type(v) is float and isfinite(v) and 0 <= v <= 1 for c, v in rows))
            scores.append(dict(rows))
        require(digest(packet) == score_pins[arm])
        output[arm] = {}
        for target in TARGETS:
            traces = dict(moving=[], fixed=[], moving_guards=[], fixed_guards=[])
            for ms, current in zip(grid, scores, strict=True):
                for policy, values in (("moving", current), ("fixed", scores[0])):
                    ordered = sorted((i for i in ids if values[i] <= target), key=lambda i: (values[i], i))
                    traces[policy].append(ordered)
                    # No shown card or lookahead. Timer timestamps are whole seconds relative to the prefix.
                    eligible, _, _ = selection([by_card[i] for i in ordered], ms//1000)
                    traces[policy+"_guards"].append([i for i in ordered if i in eligible])
            output[arm][target] = {k: reduce_series(v, grid) for k, v in traces.items()}
    return output
