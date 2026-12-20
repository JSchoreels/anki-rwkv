"""Bind synthetic history blocks to independent source pins before reading outputs."""
from dataclasses import astuple, replace
from hashlib import sha256
from io import BytesIO
from weakref import ref

from check_session_coverage import clocks, control, coverage, packet
from check_session_endpoints import Review, table
from check_session_evidence import reject, require
from session_export import Event
from session_join import encode, join
from session_report_stream import ARMS, summarize


def digest(rows):
    return sha256(b"".join(map(encode, rows))).hexdigest()


def project(uid, records):
    """Match the join's input digest and regenerate the endpoint identities."""
    require(records)
    source = []
    meta = [m for _, m in records]
    for (e, m), (i, card, previous, sub, why) in zip(records, table(meta), strict=True):
        require(type(e) is Event and type(m) is Review)
        require((e.history, e.review) == (uid, i))
        require((e.instant, e.benchmark) == (m.instant, m.benchmark))
        source.append((e, card, previous, sub, why))
    raw = digest((*astuple(e), *astuple(m)) for e, m in records)
    key = digest((*astuple(e), card, prev, sub, why) for e, card, prev, sub, why in source)
    return source, (raw, key)


def guarded(trust, inputs, counts):
    """Trust is ordered independently of the supplied history and packet loaders."""
    require(type(trust) is tuple and len({u for u, _, _ in trust}) == len(trust))

    def checked():
        for uid, witness, _ in trust:
            entry = next(inputs, None)
            require(entry is not None)
            key, records, load = entry
            require(key == uid)
            source, observed = project(uid, records)
            require(observed == witness)
            packets = load()
            yield source, packets
            del source, packets, records, load, entry
        end = object()
        require(next(inputs, end) is end)

    return summarize([(uid, pins) for uid, _, pins in trust], checked(), counts)


def example(uid, change=""):
    first = 27 if change == "rewrite" else 7
    swap = change == "swap"
    reviews = [Review(first, 100, 25, benchmark=not swap), Review(8, 200, 25, benchmark=swap),
               Review(first, 300, 100), Review(8, 400, 50, substituted=True)]
    return [(Event(uid, i, grade, m.instant, m.benchmark), m)
            for i, (grade, m) in enumerate(zip((3, 3, 1, 3), reviews, strict=True), 1)]


class Buffer(bytearray):
    pass


def output(uid, records, role):
    # Independent issuance uses the actual join and fixed expected coverage.
    live, boundary = [], []
    for e, _ in records:
        raw = (.25, .75, .25, .75)[e.review-1] if role == "history" else .5
        live.append((uid, e.review, "live", e.grade, 1-raw, raw))
        if e.review >= 3:
            boundary.append((uid, e.review, "boundary", e.grade, 1-raw, raw))
    raw_pin = digest((*astuple(e), *astuple(m)) for e, m in records)
    pins = dict(manifest=raw_pin, live=digest(live), boundary=digest(boundary))
    totals = dict(events=4, substituted=1, labels=4, passes=3, benchmark_labels=3,
                  new=2, paired=2, paired_original_metadata=1)
    target = BytesIO()
    result = join(records, live, boundary, dict(pins=pins, counts=totals), target)
    data = Buffer(target.getvalue())
    require(result == sha256(data).hexdigest())
    return role, data


def packets(uid, rows):
    return {a: output(uid, rows, a) for a in ARMS}


def signatures(block):
    return {a: sha256(block[a][1]).hexdigest() for a in ARMS}


def sparse(ids):
    specs = [item for item in clocks() if item[0] in ids]
    manifests, counts, _, _ = coverage(specs)
    trust, jobs = [], []
    for uid, reviews, grades in specs:
        source = manifests[uid]
        records = [(row[0], m) for row, m in zip(source, reviews, strict=True)]
        projected, witness = project(uid, records)
        require(source == projected)
        blocks = {a: packet(a, control(uid, source, a))[0] for a in ARMS}
        trust.append((uid, witness, signatures(blocks)))
        jobs.append((uid, records, lambda b=blocks: b))
    reject(guarded, tuple(trust), iter(jobs), counts)


def check():
    ids = (9, 3)
    counts = dict(labels=8, passes=6, live=6, boundary=4, substituted_pairs=2)
    # Freeze all source pins before constructing either arm.
    sources = {u: project(u, example(u))[1] for u in ids}
    trusted = tuple((u, sources[u], signatures(packets(u, example(u)))) for u in ids)
    roster = [(u, pins) for u, _, pins in trusted]

    def unguarded(change):
        def stream():
            for uid in ids:
                records = example(uid, change)
                yield project(uid, records)[0], packets(uid, records)
        return summarize(roster, stream(), counts)

    baseline = unguarded("")
    swapped = unguarded("swap")
    require(baseline["counts"] == swapped["counts"] == counts)
    require(baseline["boundary"] == swapped["boundary"])
    require(baseline["live"]["loss"]["history"] > swapped["live"]["loss"]["history"])
    released, reads = [], []

    def stream():
        for uid in ids:
            records = example(uid)
            refs = [ref(e) for e, _ in records]

            def load():
                reads.append(uid)
                block = packets(uid, records)
                refs.extend(ref(data) for _, data in block.values())
                return block

            yield uid, records, load
            del records, load
            require(len(refs) == 6 and all(r() is None for r in refs))
            released.append(uid)

    require(guarded(trusted, stream(), counts) == baseline and baseline["verdict"] is None)
    require(released == reads == list(ids))
    reads.clear()
    uid = ids[0]
    for change in ("swap", "rewrite"):
        altered = example(uid, change)
        rewritten = packets(uid, altered)
        require((signatures(rewritten) == trusted[0][2]) == (change == "swap"))
        require(project(uid, altered)[1] != sources[uid])
        if change == "rewrite":
            changed = [(u, signatures(packets(u, example(u, change)))) for u in ids]
            require(summarize(changed, iter((project(u, example(u, change))[0],
                                             packets(u, example(u, change))) for u in ids), counts) == baseline)

        def touched():
            reads.append(uid)
            return rewritten

        reject(guarded, trusted, iter([(uid, altered, touched)]), counts)
        require(not reads)
    reject(guarded, trusted, iter([(ids[1], example(ids[1]), touched)]), counts)
    require(not reads)
    sparse((1, 2, 3, 4))
    sparse((2, 3))
    return dict(blocks=len(released), counts=counts, changed_reference=True,
                rejected_before_read=3, strict_stops=2, verdict=None)
