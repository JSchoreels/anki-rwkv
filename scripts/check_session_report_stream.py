"""Cross-check one-history recall summaries using invented public-format packets."""
import json
from math import log
from statistics import fmean
from weakref import ref

from check_session_auc import paired
from check_session_contrasts import paired_intervals
from check_session_evidence import reject, require
from check_session_rank_stream import SMALL, packet, pin, prepare, source
from check_session_strata import measure
from session_join import encode
from session_order import bind
from session_rank_stream import ARMS, CLOCKS
from session_report_stream import summarize


def totals(spec):
    result = dict(labels=0, passes=0, live=0, boundary=0, substituted_pairs=0)
    for uid, grades in spec:
        result["labels"] += len(grades) + 2
        result["passes"] += sum(g > 1 for g in grades) + int(uid != 5)
        result["live"] += len(grades) + 1
        result["boundary"] += len(grades)
        result["substituted_pairs"] += 1
    return result


def short():
    ids, manifests, pins, cells = prepare(SMALL)
    roster = [(uid, {a: pins[a][i] for a in ARMS}) for i, uid in enumerate(ids)]
    blocks = [(block, {a: cells[a][i] for a in ARMS}) for i, block in enumerate(manifests)]
    counts = totals(SMALL)
    report = summarize(roster, iter(blocks), counts)
    require(report["verdict"] is None and report["counts"] == counts)
    trusted = [((e.history, e.review, card, prev, e.grade, sub, why), e.instant, e.benchmark)
               for block in manifests for e, card, prev, sub, why in block]
    blobs = {a: b"".join(v for _, v in cells[a]) for a in ARMS}
    require(report["calibration"] == measure(trusted, blobs, {a: pin((a, v)) for a, v in blobs.items()}))
    for j, clock in enumerate(CLOCKS, 7):
        ranks = {a: [] for a in ARMS}
        costs = {a: [] for a in ARMS}
        for a in ARMS:
            for (identity, _, benchmark), line in zip(trusted, blobs[a].splitlines(), strict=True):
                values = json.loads(line)[j]
                if not benchmark or values is None:
                    continue
                uid, ordinal, _, _, grade, _, _ = identity
                key = uid, ordinal, clock, grade
                _, raw, clipped = values
                ranks[a].append((*key, raw))
                costs[a].append((*key, -log(clipped if grade > 1 else 1 - clipped)))
            expected = fmean(fmean(row[-1] for row in costs[a] if row[0] == u) for u in ids)
            require(report[clock]["loss"][a] == expected)
        _, raw_rows = bind(ids, ranks)
        change, used, skipped = paired(*(raw_rows[a] for a in ARMS), clock)
        require(report[clock]["raw_auc_change"] == change)
        require(report[clock]["included"] == [ids[i] for i in sorted(used)])
        require(report[clock]["excluded"] == [ids[i] for i in sorted(skipped)])
        if clock == "live":
            _, losses = bind(ids, costs)
            require(report[clock]["fixture_interval"] ==
                    paired_intervals(losses, ARMS, 2000, 41, {"history_pct": .975}))

    rejected = 0
    for name in counts:
        reject(summarize, roster, iter(blocks), dict(counts, **{name: counts[name] + 1}))
        rejected += 1
    for bad in (blocks[:-1], blocks[::-1], blocks + blocks[:1], blocks[:1] + blocks):
        reject(summarize, roster, iter(bad), counts)
        rejected += 1
    reject(summarize, roster + roster[:1], iter(blocks + blocks[:1]), counts)
    reject(summarize, roster, iter([(blocks[0][0], {"none": cells["none"][0]})]), counts)
    rejected += 2
    for field, value in ((5, False), (7, None), (8, None), (8, [.5, .5, .1])):
        lines = cells["history"][0][1].splitlines(keepends=True)
        changed = json.loads(lines[3])
        changed[field] = value
        lines[3] = encode(changed)
        other = "history", b"".join(lines)
        bad = [(blocks[0][0], dict(blocks[0][1], history=other)), *blocks[1:]]
        signed = [(ids[0], dict(roster[0][1], history=pin(other))), *roster[1:]]
        reject(summarize, signed, iter(bad), counts)
        rejected += 1
    return counts, rejected


class Payload(bytearray):
    """Weak-referenceable fixture payload."""


def large():
    # A long block between short histories. No exhaustive oracle on this path.
    n = 32768
    spec = [(7, [1, 3]), (19, [1, 3] * n), (6, [1, 3] * 5)]
    roster = [(uid, {a: pin(packet(uid, grades, a)) for a in ARMS}) for uid, grades in spec]
    released = []

    def stream():
        for uid, grades in spec:
            events = list(source(uid, grades))
            packets = {a: (a, Payload(packet(uid, grades, a)[1])) for a in ARMS}
            refs = [ref(events[i][0]) for i in (0, len(events)//2, -1)]
            refs.extend(ref(packets[a][1]) for a in ARMS)
            yield events, packets
            del events, packets
            require(all(r() is None for r in refs))
            released.append(uid)

    report = summarize(roster, stream(), totals(spec))
    require(released == [7, 19, 6])
    require(report["live"]["raw_auc_change"] == .5 and report["boundary"]["raw_auc_change"] == -.5)
    require(report["boundary"]["pairs"] == n*n + 26)
    return report["boundary"]["pairs"], len(released)


def check():
    counts, rejected = short()
    pairs, released = large()
    return dict(counts=counts, faults=rejected, pairs=pairs, released=released,
                draws=2000, verdict=None)
