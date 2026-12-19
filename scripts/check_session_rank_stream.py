"""Invented joint packets with unequal histories, masked rows and raw-only rank differences."""
from hashlib import sha256
import json

from check_session_auc import auc, paired
from check_session_evidence import reject, require
from session_export import Event
from session_join import encode
from session_order import bind
from session_rank_stream import ARMS, CLOCKS, collect
from session_recall import f32

SMALL = [(9, [1, 3]), (3, [1, 1, 4, 3]), (4, [3, 2]), (5, [3, 4])]


def source(uid, grades):
    yield Event(uid, 1, 3, False, False), 8, None, False, "new"
    yield Event(uid, 2, 1, True, False), 8, 1, False, "outside benchmark"
    yield Event(uid, 3, 1 if uid == 5 else 3, True, True), 9, None, False, "new"
    for i, grade in enumerate(grades, 4):
        yield Event(uid, i, grade, True, True), 9, i-1, i == 4, "paired"


def raw(uid, role, clock, grade):
    if role == "none" or uid == 3:
        return .5
    # Distinct raw recalls that collapse to a tie under the reporting clamp.
    high = (grade != 1) == (clock == "live")
    return 1. if high else 1. - 2**-23


def packet(uid, grades, role):
    def values(clock, grade):
        p = raw(uid, role, clock, grade)
        return [1-p, p, f32(min(p, 1-1e-5))]
    return role, b"".join(encode([uid, e.review, card, prev, e.grade, sub, why,
                                  values("live", e.grade) if e.instant else None,
                                  values("boundary", e.grade) if why == "paired" else None])
                          for e, card, prev, sub, why in source(uid, grades))


def pin(block):
    return sha256(block[1]).hexdigest()


def prepare(spec):
    ids = [u for u, _ in spec]
    manifests = [list(source(*item)) for item in spec]
    cells = {r: [packet(*item, r) for item in spec] for r in ARMS}
    pins = {k: list(map(pin, v)) for k, v in cells.items()}
    return ids, manifests, pins, cells


def check():
    ids, manifests, pins, cells = prepare(SMALL)
    result = collect(iter(ids), iter(manifests), pins, {k: iter(v) for k, v in cells.items()})
    for clock in CLOCKS:
        ref = {r: [(e.history, e.review, clock, e.grade, raw(e.history, r, clock, e.grade))
                   for block in manifests for e, _, _, _, why in block
                   if e.instant and e.benchmark and (clock == "live" or why == "paired")]
               for r in ARMS}
        _, ordinal = bind(ids, ref)
        delta, used, skipped = paired(ordinal["none"], ordinal["history"], clock)
        report = result[clock]
        require(report["included"] == [ids[i] for i in sorted(used)])
        require(report["excluded"] == [ids[i] for i in sorted(skipped)])
        require(report["change"] == delta and report["events"] == len(ref["none"]))
        for uid in report["included"]:
            for arm, found in zip(ARMS, report["counts"][uid], strict=True):
                value, tied, n = auc([row for row in ref[arm] if row[0] == uid])
                require(found == dict(auc=value, ties=tied, pairs=n, correct=round(value*n-tied/2)))
    require(result["live"]["excluded"] == [4] and result["boundary"]["excluded"] == [4, 5])

    right = cells["history"]
    for bad in (right[:-1], right[::-1], right + right[:1], cells["none"],
                [("none", right[0][1]), *right[1:]], [("history", cells["none"][0][1]), *right[1:]]):
        reject(collect, ids, manifests, pins, {**cells, "history": bad})
    reject(collect, ids, manifests, {**pins, "none": pins["none"][:-1]}, cells)
    reject(collect, ids[::-1], manifests, pins, cells)
    reject(collect, *prepare(SMALL[2:3]))
    reject(collect, *prepare(SMALL[3:]))
    reject(collect, *prepare(SMALL[:1]*2))

    # Re-pin malformed packets to check validation beyond hash comparisons.
    for field, value in ((1, 3), (2, 42), (3, 1), (4, 4), (5, False), (6, "new"),
                         (7, None), (8, None), (7, [.25, .6, .75]), (8, [.5, .5, .4])):
        lines = right[0][1].splitlines(keepends=True)
        changed = json.loads(lines[3])
        changed[field] = value
        lines[3] = encode(changed)
        altered = [("history", b"".join(lines)), *right[1:]]
        reject(collect, ids, manifests, {**pins, "history": list(map(pin, altered))},
               {**cells, "history": altered})

    # The long history never reaches the exhaustive oracle.
    n = 32768
    wide = collect(*prepare([(17, [1, 3]*n)]))
    for clock, change in zip(CLOCKS, (.5, -.5)):
        control, candidate = wide[clock]["counts"][17]
        pairs = n*(n + (clock == "live"))
        require(control["pairs"] == control["ties"] == candidate["pairs"] == pairs)
        require(candidate["ties"] == 0 and wide[clock]["change"] == change)
    return dict(histories=len(ids), live=result["live"]["events"], boundary=result["boundary"]["events"],
                wide_pairs=wide["boundary"]["counts"][17][0]["pairs"], faults=21)
