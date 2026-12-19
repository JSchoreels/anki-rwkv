"""Synthetic two-cell report. No scoring admission or protocol selection."""
import hashlib
import json
import math
from statistics import fmean

from check_session_auc import paired
from check_session_contrasts import paired_intervals
from check_session_evidence import require
from session_grade import compare
from session_order import bind
from session_recall import recall_rows

ARMS = ("none", "history")


def report(roster, manifests, pins, joined, signed, packets, counts, *, verdict=None):
    """Manifests pair each Event with independent card, previous, substitution and reason."""
    require(verdict is None and len(roster) == len(manifests) and set(pins) == set(joined) == set(ARMS))
    histories = [[item[0] for item in block] for block in manifests]
    grades = compare(histories, ARMS, signed, packets)
    endpoints = {k: {arm: [] for arm in ARMS} for k in ("live", "boundary")}
    for arm in ARMS:
        totals = dict(labels=0, passes=0, live=0, boundary=0, substituted_pairs=0)
        for uid, block, digest, payload in zip(roster, manifests, pins[arm], joined[arm], strict=True):
            require(hashlib.sha256(payload).hexdigest() == digest)
            for item, line in zip(block, payload.splitlines(), strict=True):
                event, card, previous, sub, reason = item
                user, ordinal, cid, prev, grade, flag, why, live, boundary = json.loads(line)
                require(user == uid == event.history and ordinal == event.review and grade == event.grade)
                require((cid, prev, flag, why) == (card, previous, sub, reason))
                require((live is not None) == event.instant and (boundary is not None) == (why == "paired"))
                require(boundary is None or (event.instant and event.benchmark and prev is not None))
                totals["labels"] += event.instant
                totals["passes"] += event.instant and grade > 1
                totals["substituted_pairs"] += flag and boundary is not None
                for clock, values in (("live", live), ("boundary", boundary)):
                    if values is None:
                        continue
                    again, raw, clipped = values
                    key = user, ordinal, clock, grade
                    row, = recall_rows([key], [(*key, again, clipped)], clock)
                    require(row[-2] == raw)
                    if event.benchmark:
                        endpoints[clock][arm].append((*key, raw, clipped))
                        totals[clock] += 1
        require(totals == counts)
    result = dict(counts=counts, grade_limits=grades, verdict=None)
    for clock, cells in endpoints.items():
        ids, raw = bind(roster, {k: [r[:-1] for r in rows] for k, rows in cells.items()})
        delta, used, skipped = paired(*(raw[k] for k in ARMS), clock)
        losses = {k: [(*r[:4], -math.log(r[-1] if r[3] > 1 else 1-r[-1])) for r in rows]
                  for k, rows in cells.items()}
        _, costs = bind(roster, losses)
        means = {k: fmean(fmean(r[-1] for r in rows if r[0] == i) for i in range(len(ids)))
                 for k, rows in costs.items()}
        result[clock] = dict(loss=means, raw_auc_change=delta, included=[ids[i] for i in sorted(used)],
                             excluded=[ids[i] for i in sorted(skipped)])
        if clock == "live":
            result[clock]["fixture_interval"] = paired_intervals(costs, ARMS, 2000, 41, {"history_pct": .975})
    return result
