"""Synthetic paired recall summaries. No grade linkage, scoring admission or selection verdict."""
from io import BytesIO
import json
from math import log
from random import Random
from statistics import fmean

from check_session_contrasts import contrasts, limits
from check_session_evidence import require
from session_rank_stream import ARMS, CLOCKS, reduce_block

GROUPS = ("all", "original", "substituted")


class Calibration:
    """Pool event errors, never average per-history calibration errors."""

    def __init__(self):
        self.count = 0
        self.bins = [0] * 10

    def add(self, raw, passed):
        # Exact FP32 probability residuals in [−1, 1] are multiples of 2**−149.
        self.count += 1
        self.bins[min(9, int(raw * 10))] += int(raw * (1 << 149)) - (passed << 149)

    def result(self):
        if not self.count:
            return 0, None, None
        scale = self.count << 149
        return self.count, abs(sum(self.bins)) / scale, sum(map(abs, self.bins)) / scale


def one(uid, source, arm, packet, pin, bins):
    # The rank reader validates identities, masks, FP32 inputs and clamps before use.
    ranks = reduce_block(uid, source, arm, packet, pin)
    losses = {clock: [] for clock in CLOCKS}
    for (event, _, _, sub, _), line in zip(source, BytesIO(packet[1]), strict=True):
        if not event.benchmark:
            continue
        passed = int(event.grade > 1)
        for clock, fields in zip(CLOCKS, json.loads(line)[-2:], strict=True):
            if fields is None:
                continue
            _, raw, clipped = fields
            losses[clock].append(-log(clipped if passed else 1 - clipped))
            for group in ("all", "substituted" if sub else "original"):
                bins[clock][group].add(raw, passed)
    for clock in CLOCKS:
        require(len(losses[clock]) == ranks[clock][0])
    return {clock: (fmean(losses[clock]), ranks[clock][1]) for clock in CLOCKS}


def summarize(roster, stream, counts):
    """Consume one (manifest, role-tagged packets) pair per trusted (uid, pins)."""
    losses = {clock: {arm: [] for arm in ARMS} for clock in CLOCKS}
    bins = {a: {c: {g: Calibration() for g in GROUPS} for c in CLOCKS} for a in ARMS}
    results = {c: dict(included=[], excluded=[], pairs=0) for c in CLOCKS}
    changes = {c: [] for c in CLOCKS}
    seen = set()
    actual = dict(labels=0, passes=0, live=0, boundary=0, substituted_pairs=0)
    for uid, pins in roster:
        require(type(uid) is int and uid >= 0 and uid not in seen and set(pins) == set(ARMS))
        seen.add(uid)
        block = next(stream, None)
        require(block is not None)
        source, packets = block
        require(isinstance(source, (list, tuple)) and set(packets) == set(ARMS))
        cells = {a: one(uid, source, a, packets[a], pins[a], bins[a]) for a in ARMS}
        for e, _, _, flag, why in source:
            actual["labels"] += e.instant
            actual["passes"] += e.instant and e.grade > 1
            actual["live"] += e.instant and e.benchmark
            actual["boundary"] += why == "paired"
            actual["substituted_pairs"] += flag and why == "paired"
        for c in CLOCKS:
            for a in ARMS:
                losses[c][a].append(cells[a][c][0])
            x, y = (cells[a][c][1] for a in ARMS)
            require((x is None) == (y is None))
            results[c]["excluded" if x is None else "included"].append(uid)
            if x is not None:
                require(x["pairs"] == y["pairs"])
                results[c]["pairs"] += x["pairs"]
                changes[c].append(y["auc"] - x["auc"])
        del block, source, packets, e
    sentinel = object()
    require(next(stream, sentinel) is sentinel and actual == counts and seen)
    for clock in CLOCKS:
        require(changes[clock])
        results[clock].update(loss={a: fmean(v) for a, v in losses[clock].items()},
                              raw_auc_change=fmean(changes[clock]))
        for arm in ARMS:
            require(bins[arm][clock]["all"].count == counts[clock])
    # Fixture settings match the small report. Resample history means as pairs.
    table = losses["live"]
    n = len(seen)
    point = contrasts(table, range(n))["history_pct"]
    rng = Random(41)
    draws = [contrasts(table, [rng.randrange(n) for _ in range(n)])["history_pct"]
             for _ in range(2000)]
    results["live"]["fixture_interval"] = {"history_pct": (point, limits(draws, .975))}
    results["calibration"] = {a: {c: {g: b.result() for g, b in groups.items()}
                                  for c, groups in clocks.items()} for a, clocks in bins.items()}
    return dict(results, counts=actual, verdict=None)
