"""Invented joint reader inputs, independent of scorer or study files."""
from copy import deepcopy
from hashlib import sha256
import math

from check_session_evidence import reject, require
from session_cost import BINARY, COUNT, GRADE, packet
from session_export import Event
from session_join import encode
from session_report import ARMS, report


def inputs():
    roster = [9, 3, 4]
    manifests = []
    pins, joined, signed, packets = ({a: [] for a in ARMS} for _ in range(4))
    for uid, tail in zip(roster, ([1, 3], [3, 1, 1], [4]), strict=True):
        events = [Event(uid, i, grade, i > 1, i > 2)
                  for i, grade in enumerate([2, 4, 3, *tail], 1)]
        block = [(events[0], 11, None, False, "new"),
                 (events[1], 11, 1, False, "outside benchmark"),
                 (events[2], 12, None, False, "new")]
        block.extend((e, 12, e.review-1, e.review == 4, "paired") for e in events[3:])
        manifests.append(block)
        for arm in ARMS:
            lines = []
            for e, card, previous, sub, why in block:
                hit = .625 if uid == 4 else .75
                p = .5 if arm == "none" else (1-hit if e.grade == 1 else hit)
                a = [1-p, p, p] if e.instant else None
                b = ([p, 1-p, 1-p] if why == "paired" else None)
                lines.append(encode([uid, e.review, card, previous, e.grade, sub, why, a, b]))
            payload = b"".join(lines)
            joined[arm].append(payload)
            pins[arm].append(sha256(payload).hexdigest())
            # Grade packets exercise independent pooled arithmetic with exact FP32 costs.
            pair = (1.5 if arm == "none" or uid != 3 else 1.25, .75)
            means = {GRADE: pair[0], BINARY: pair[1], COUNT: len(events)-1}
            costs = packet(events, [None] + [pair]*(len(events)-1), means)
            signed[arm].append((arm, uid, sha256(costs).hexdigest(), means))
            packets[arm].append((arm, costs))
    counts = dict(labels=12, passes=9, live=9, boundary=6, substituted_pairs=3)
    return dict(roster=roster, manifests=manifests, pins=pins, joined=joined,
                signed=signed, packets=packets, counts=counts)


def check():
    data = inputs()
    result = report(**data)
    require(result["verdict"] is None)
    for clock, p, change in (("live", .75, .5), ("boundary", .25, -.5)):
        r = result[clock]
        require(r["included"] == [9, 3] and r["excluded"] == [4] and r["raw_auc_change"] == change)
        other = .625 if clock == "live" else .375
        expected = -(2*math.log(p)+math.log(other))/3
        require(math.isclose(r["loss"]["none"], math.log(2)) and math.isclose(r["loss"]["history"], expected))
    point, limits = result["live"]["fixture_interval"]["history_pct"]
    expected = -(2*math.log(.75)+math.log(.625))/3
    require(all(math.isclose(v, 100*(loss/math.log(2)-1))
                for v, loss in zip([point, *limits], [expected, -math.log(.75), -math.log(.625)], strict=True)))
    for key, base in (("rating_ce4", 18), ("grade_given_pass", 9)):
        row = result["grade_limits"][key]
        require(row["reference"] == base and row["candidate"] == base-1.25)
    faults = []
    for key in (*data["counts"], "missing", "swap", "mask", "order", "cost", "verdict"):
        d = deepcopy(data)
        if key in data["counts"]:
            d["counts"][key] += 1
        elif key == "missing":
            d["joined"]["history"].pop()
        elif key == "swap":
            d["joined"]["none"] = d["joined"]["history"]
        elif key == "mask":
            d["manifests"][0][3] = (*d["manifests"][0][3][:-1], "overlap")
        elif key == "order":
            d["roster"].reverse()
        elif key == "cost":
            d["packets"]["none"] = d["packets"]["history"]
        else:
            d["verdict"] = "promote"
        reject(lambda: report(**d))
        faults.append(key)
    return dict(report=result, faults=faults)
