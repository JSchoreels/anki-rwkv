"""Compare synthetic paired grade packets to an isolated historical reduction."""
from dataclasses import replace
import hashlib

from check_session_evidence import reject, require
from check_session_loss import extract, sources
from session_cost import GRADE, BINARY, COUNT, packet
from session_export import Event
from session_grade import compare

ARMS = ("control", "candidate")


def build(histories, name, grade, conditional):
    pins, packets = [], []
    for i, events in enumerate(histories):
        # Split sums unevenly. The first history moves opposite to the pooled change.
        first = 40 if name == "control" else 39
        g = first if not i else grade-first
        c = 20 if not i else conditional-20
        n = sum(e.instant for e in events)
        means = {COUNT: n, GRADE: g/(16*n), BINARY: (g-c)/(16*n)}
        payload = packet(events, [(means[GRADE], means[BINARY]) if e.instant else None for e in events], means)
        packets.append((name, payload))
        pins.append((name, events[0].history, hashlib.sha256(payload).hexdigest(), means))
    return pins, packets


def check():
    import numpy as np
    report = sources()["report"]
    code = extract(report, (99, 105), (133, 138))
    histories = [[Event(u, i, 1 + i%4, i != 2, i%3 == 0) for i in range(1, n+2)]
                 for u, n in ((9, 2), (3, 8))]
    pins, packets = {}, {}
    pins["control"], packets["control"] = build(histories, "control", 200, 100)
    output = []
    # Exact limits, just below, just above, and opposite directions.
    step = 2**-13
    for g, c, expected in ((201, 101, (False, False)), (201-step, 101-step, (True, True)),
                           (201+step, 101+step, (False, False)), (199, 102, (True, False)),
                           (202, 99, (False, True))):
        pins["candidate"], packets["candidate"] = build(histories, "candidate", g, c)
        result = compare(histories, ARMS, pins, packets)
        rows = {name: {p[1]: p[3] for p in pins[name]} for name in ARMS}
        out = {}
        exec(code, dict(np=np, users=[9, 3], a_rows=rows["candidate"], c_rows=rows["control"], out=out))
        require(tuple(row["passes"] for row in result.values()) == expected)
        for key, original, changed in (("rating_ce4", 200, g), ("grade_given_pass", 100, c)):
            row = result[key]
            require((row["reference"], row["candidate"]) == (original/16, changed/16))
            require(round(row["pct"], 4) == out[key]["pct"])
        output.append(result)
    reject(compare, histories, ARMS, pins, dict(zip(ARMS, reversed(list(packets.values())))))
    reject(compare, histories, ARMS, pins, {**packets, "candidate": packets["candidate"][::-1]})
    reject(compare, histories, ARMS, pins, {**packets, "candidate": packets["candidate"][:-1]})
    reject(compare, histories, ("control", "control"), pins, packets)
    first, second = histories
    for changed in ([replace(first[0], grade=4), *first[1:]],
                    [replace(first[0], instant=False), replace(first[1], instant=True), first[2]]):
        reject(compare, [changed, second], ARMS, pins, packets)
    a, b = pins["candidate"]
    altered = [(*a[:3], {**a[3], GRADE: a[3][GRADE]+1}), b]
    reject(compare, histories, ARMS, {**pins, "candidate": altered}, packets)
    for grade, conditional in ((200, 0), (200, -1), (0, 0)):
        # Zero/negative reference sums using nonnegative individual losses.
        payloads = []
        refs = []
        for events in histories:
            n = sum(e.instant for e in events)
            values = {COUNT: n, GRADE: float(grade), BINARY: float(grade-conditional)}
            data = packet(events, [(values[GRADE], values[BINARY]) if e.instant else None for e in events], values)
            refs.append(("control", events[0].history, hashlib.sha256(data).hexdigest(), values))
            payloads.append(("control", data))
        reject(compare, histories, ARMS, {**pins, "control": refs}, {**packets, "control": payloads})
    return dict(cases=output, faults=10)
