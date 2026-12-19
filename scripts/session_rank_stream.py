"""Reduce joined synthetic streams by history, retaining counts and no event table."""
from hashlib import sha256
from io import BytesIO
import json
from statistics import fmean

from check_session_evidence import require
from session_auc import ranks
from session_export import Event
from session_join import encode
from session_recall import recall_rows

ARMS = ("none", "history")
CLOCKS = ("live", "boundary")


def reduce_block(uid, source, role, packet, pin):
    """The independent source binds both masks, known predecessors and eligibility."""
    name, payload = packet
    require(role == name and sha256(payload).hexdigest() == pin)
    rows = {k: [] for k in CLOCKS}
    last = {}
    for i, (item, line) in enumerate(zip(source, BytesIO(payload), strict=True), 1):
        event, card, previous, sub, why = item
        require(type(event) is Event and (event.history, event.review) == (uid, i))
        require(type(card) is int and type(sub) is bool and last.get(card) == previous)
        last[card] = i
        *identity, live, boundary = json.loads(line)
        require(encode(identity) == encode([uid, i, card, previous, event.grade, sub, why]))
        require((live is not None) == event.instant and (boundary is not None) == (why == "paired"))
        if boundary is not None:
            require(event.benchmark and event.instant and previous is not None)
        for clock, triplet in zip(CLOCKS, (live, boundary)):
            if triplet is None:
                continue
            require(isinstance(triplet, list) and len(triplet) == 3 and
                    all(type(x) in (float, int) for x in triplet))
            again, raw, clipped = triplet
            key = uid, i, clock, event.grade
            checked, = recall_rows([key], [(*key, again, clipped)], clock)
            require(raw == checked[-2])
            if event.benchmark:
                rows[clock].append((*key, raw))
    require(all(rows.values()))
    return {clock: (len(values), ranks(values)) for clock, values in rows.items()}


def collect(roster, manifests, pins, streams):
    """Consume each roster position in order. Discard the whole result on any mismatch."""
    require(set(streams) == set(pins) == set(ARMS))
    result = {k: dict(included=[], excluded=[], counts={}, events=0) for k in CLOCKS}
    seen = set()
    for uid, source, left, right, a, b in zip(roster, manifests, pins["none"], pins["history"],
                                             streams["none"], streams["history"], strict=True):
        require(type(uid) is int and uid >= 0 and uid not in seen)
        seen.add(uid)
        reference = reduce_block(uid, source, "none", a, left)
        candidate = reduce_block(uid, source, "history", b, right)
        for clock, report in result.items():
            n, x = reference[clock]
            m, y = candidate[clock]
            require(n == m and (x is None) == (y is None))
            report["events"] += n
            report["counts"][uid] = (x, y)
            report["excluded" if x is None else "included"].append(uid)
        del source, a, b
    for report in result.values():
        require(report["included"])
        report["change"] = fmean(y["auc"] - x["auc"] for x, y in report["counts"].values()
                                 if x is not None)
    return result
