"""Source-only coverage checks and synthetic fault tests for strict paired reports."""
from collections import Counter
from hashlib import sha256

from check_session_endpoints import Review, table
from check_session_evidence import reject, require
from session_export import Event
from session_join import encode
from session_rank_stream import ARMS, CLOCKS, reduce_block
from session_report_stream import summarize


def coverage(source):
    counts = dict(labels=0, passes=0, live=0, boundary=0, substituted_pairs=0)
    classes = {clock: [] for clock in CLOCKS}
    manifests = {}
    reasons = Counter()
    for uid, reviews, grades in source:
        require(uid not in manifests and reviews)
        rows = manifests[uid] = []
        outcomes = {clock: [] for clock in CLOCKS}
        for q, grade, record in zip(reviews, grades, table(reviews), strict=True):
            i, card, previous, sub, why = record
            e = Event(uid, i, grade, q.instant, q.benchmark)
            rows.append((e, card, previous, sub, why))
            reasons[why] += 1
            if e.instant:
                counts["labels"] += 1
                counts["passes"] += grade > 1
                if e.benchmark:
                    outcomes["live"].append(grade > 1)
            if why == "paired":
                require(e.instant and e.benchmark and previous is not None)
                counts["substituted_pairs"] += sub
                outcomes["boundary"].append(grade > 1)
        for clock, labels in outcomes.items():
            counts[clock] += len(labels)
            classes[clock].append(("empty", "single", "both")[len(set(labels))])
    return manifests, counts, classes, dict(reasons)


def clocks():
    for uid, grades in enumerate(((1, 3, 1, 3), (1, 3, 3, 4), (3, 3, 2, 4), (1, 3, 1, 3)), 1):
        # The first history has live outcomes, but no eligible boundary.
        durations = (None, 101) if uid == 1 else (100, 25)
        rows = [Review(7, 100, 1, instant=False), Review(7, 200, 1, benchmark=False),
                Review(7, 300, None), Review(7, 400, 101),
                Review(7, 500, durations[0], substituted=True), Review(7, 600, durations[1])]
        yield uid, rows, (3, 1, *grades)


def control(uid, source, arm):
    # Independently specify the masks and reasons, including equality at the boundary.
    end = ["unknown show", "overlap"] if uid == 1 else ["paired", "paired"]
    why = ["new", "outside benchmark", "unknown show", "overlap", *end]
    triplet = [.5, .5, .5] if arm == "none" else [.25, .75, .75]
    return [[uid, i, 7, i-1 or None, e.grade, i == 5, reason,
             None if i == 1 else triplet, triplet if reason == "paired" else None]
            for i, ((e, *_), reason) in enumerate(zip(source, why, strict=True), 1)]


def packet(arm, rows):
    blob = b"".join(map(encode, rows))
    return (arm, blob), sha256(blob).hexdigest()


def check():
    manifests, counts, classes, reasons = coverage(clocks())
    require(counts == dict(labels=20, passes=11, live=16, boundary=6, substituted_pairs=3))
    require(classes == dict(live=["both", "both", "single", "both"],
                            boundary=["empty", "single", "single", "both"]))
    require(reasons == {"new": 4, "outside benchmark": 4, "unknown show": 5,
                        "overlap": 5, "paired": 6})
    # Only now create the two hypothetical outputs. Re-pin every damaged packet
    # so a hash mismatch cannot substitute for detecting the semantic fault.
    packets, pins = {}, {}
    faults = 0
    for uid, source in manifests.items():
        packets[uid], pins[uid] = {}, {}
        for arm in ARMS:
            rows = control(uid, source, arm)
            block, pin = packet(arm, rows)
            packets[uid][arm], pins[uid][arm] = block, pin
            if uid == 1:
                reject(reduce_block, uid, source, arm, block, pin)
                continue
            actual = reduce_block(uid, source, arm, block, pin)
            for clock in CLOCKS:
                n, rank = actual[clock]
                require(n == (4 if clock == "live" else 2))
                require((rank is not None) == (classes[clock][uid-1] == "both"))
            for column, move_to in ((7, None), (8, None), (6, 3), (7, 0), (8, 2)):
                changed = [r[:] for r in rows]
                if column == 6:
                    changed[2][6], changed[3][6] = changed[3][6], changed[2][6]
                    require(Counter(r[6] for r in rows) == Counter(r[6] for r in changed))
                else:
                    if move_to is not None:
                        require(changed[move_to][column] is None)
                        changed[move_to][column] = changed[4][column]
                    changed[4][column] = None
                    if move_to is not None:
                        require(Counter(encode(r[column]) for r in rows) ==
                                Counter(encode(r[column]) for r in changed))
                damaged, new_pin = packet(arm, changed)
                require(new_pin != pin)
                reject(reduce_block, uid, source, arm, damaged, new_pin)
                faults += 1

    def report(ids, totals):
        roster = [(u, pins[u]) for u in ids]
        blocks = ((manifests[u], packets[u]) for u in ids)
        return summarize(roster, blocks, totals)

    reject(report, [1, 2, 3, 4], counts)
    # Separate prespecified fixtures, never a fallback that drops a history.
    reject(report, [2, 3], dict(labels=10, passes=7, live=8, boundary=4, substituted_pairs=2))
    valid = report([2, 3, 4], dict(labels=15, passes=9, live=12, boundary=6, substituted_pairs=3))
    require(valid["live"]["included"] == [2, 4] and valid["boundary"]["included"] == [4])
    require(valid["verdict"] is None and faults == 30)
    return dict(counts=counts, classes=classes, reasons=reasons, faults=faults,
                strict_stops=2, verdict=None)
