"""Targeted reads from synthetic Tiny snapshots under a trusted committed root."""
from collections import Counter
from struct import pack, unpack_from

from check_t24_commit import alternating, root, volume
from check_t24_retention import digest, encode, histories, require
from check_t24_shared import references, restore, snapshot


def index(rows):
    manifest, records = snapshot(rows)
    table = pack("<I", len(rows)) + b"".join(
        pack("<q", owner) + key
        for owner, key in zip(sorted(rows), references(manifest), strict=True))
    return table, records


def query(committed, anchor, target, owners, fetch):
    # The caller supplies the current root identity and an absolute write number.
    require(digest(committed) == anchor and len(committed) >= 40)
    require(digest(committed[:-32]) == committed[-32:])
    gen, n = unpack_from("<II", committed)
    require(len(committed) == 40 + 64*n and 0 < n <= gen and gen-n <= target < gen)
    pos = 8 + 64*(target-(gen-n))
    name = committed[pos:pos+32]
    table = fetch(name)
    require(digest(table) == name and len(table) >= 4)
    count, = unpack_from("<I", table)
    require(len(table) == 4 + 40*count)
    ids = {}
    for i in range(4, len(table), 40):
        key, = unpack_from("<q", table, i)
        ids[key] = table[i+8:i+40]
    require(len(ids) == len(set(ids.values())) == count and list(ids) == sorted(ids))
    found = {}
    for owner in set(owners).intersection(ids):
        ref = ids[owner]
        data = fetch(ref)
        require(digest(data) == ref and len(data) >= 12)
        actual, size = unpack_from("<qI", data)
        require(actual == owner and len(data) == 12+size)
        found[owner] = data[12:]
    if len(found) == count:
        require(digest(encode(found)) == committed[pos+32:pos+64])
    return [found.get(owner) for owner in owners]


def faults(committed, previous, store, step, name):
    anchor = digest(committed)
    table = store[name]
    a, b = table[12:44], table[52:84]
    require(a != b and unpack_from("<q", table, 4)[0] == -8)
    # Swap two valid references, rebinding the manifest and root so that
    # only the signed owner embedded in the touched payload catches it.
    wrong = table[:12] + b + table[44:52] + a + table[84:]
    entries = [committed[i:i+64] for i in range(8, len(committed)-32, 64)]
    entries[-1] = digest(wrong) + entries[-1][32:]
    changed = root(step+1, entries)
    damaged = store[a][:-1] + bytes([store[a][-1] ^ 1])
    tests = [(previous, anchor, store, max(0, step-1)),
             (changed, digest(changed), {**store, digest(wrong): wrong}, step),
             (committed, anchor, {**store, a: damaged}, step),
             (committed, anchor, {**store, name: table[:-1]}, step)]
    for data, pin, objects, target in tests:
        try:
            query(data, pin, target, [-8], objects.__getitem__)
        except ValueError:
            continue
        raise AssertionError("Undetected lookup fault")
    # Out-of-scope corruption is invisible to a subset read but fails full recovery.
    bad = {**store, a: damaged}
    require(query(committed, anchor, step, [-7], bad.__getitem__) == [store[b][12:]])
    try:
        query(committed, anchor, step, range(-8, 16), bad.__getitem__)
    except ValueError:
        return len(tests)+1
    raise AssertionError("Full recovery missed corruption")


def compare(data, prior):
    keep = prior["keep"]
    committed = root(0, [])
    store, window, metrics = {}, [], {}
    peak = retained = rejected = evicted = reads = index_max = 0
    for step, rows in enumerate(data):
        table, records = index(rows)
        index_max = max(index_max, len(table))
        name = digest(table)
        store.update(records)
        store[name] = table
        window = (window + [(step, name, set(records))])[-keep:]
        planned = root(step+1, [key+digest(encode(data[t])) for t, key, _ in window])
        journal = digest(committed) + planned
        peak = max(peak, volume(committed, journal, store), volume(planned, journal, store))
        previous, committed = committed, planned
        live = set().union(*(keys | {key} for _, key, keys in window))
        store = {key: store[key] for key in live}
        retained = max(retained, volume(committed, b"", store))
        rejected += faults(committed, previous, store, step, name)
        anchor = digest(committed)
        if step >= keep:
            try:
                query(committed, anchor, step-keep, [0], store.__getitem__)
            except ValueError:
                evicted += 1
            else:
                raise AssertionError("Evicted point was readable")
        for t, key, _ in window:
            original = data[t]
            full = encode(original)
            shared, payloads = snapshot(original)
            require(restore(shared, payloads, digest(full)) == full)
            requests = {"single": [0, -1], "siblings": [0, -1, 1, -1, 0],
                        "scattered": [15, -8, 7, -4, 2, -2, 99, -99, 15],
                        "full": list(range(-8, 16))}
            for kind, requested in requests.items():
                touched = set(requested).intersection(original)
                expected = {digest(pack("<qI", k, len(original[k]))+original[k]) for k in touched}
                hits = []

                def fetch(ref):
                    hits.append(ref)
                    return store[ref]

                actual = query(committed, anchor, t, requested, fetch)
                require(actual == [original.get(k) for k in requested])
                require(hits[0] == key and Counter(hits[1:]) == Counter(expected))
                reads += 1
                # One committed root read per query. Object names and size
                # prefixes are included in storage, not transferred as payload.
                lookup = len(committed) + len(store[key])
                payload = sum(len(store[x]) for x in hits[1:])
                whole = len(committed) + len(full)
                indirect = len(committed) + len(shared) + sum(map(len, payloads.values()))
                if kind != "full" and prior["pattern"] == "sparse":
                    require(lookup+payload < min(whole, indirect))
                metrics.setdefault(kind, Counter()).update(
                    queries=1, lookup=lookup, payload=payload, indexed=lookup+payload,
                    full=whole, shared=indirect, indexed_requests=1+len(hits),
                    full_requests=2, shared_requests=2+len(payloads))
    require(evicted == len(data)-keep and rejected == len(data)*5)
    require(reads == 4*sum(min(i+1, keep) for i in range(len(data))))
    for field in ("root_bytes", "journal_bytes"):
        require(prior["full"][field] == prior["shared"][field])
    require(len(committed) == prior["full"]["root_bytes"] and len(journal) == prior["full"]["journal_bytes"])
    if prior["pattern"] == "sparse":
        require(peak < prior["full"]["peak"] and retained < prior["full"]["retained"])
    return dict(pattern=prior["pattern"], keep=keep, peak=peak, retained=retained,
                root_bytes=len(committed), journal_bytes=len(journal), index_max=index_max,
                reads=reads, rejected=rejected, evicted=evicted, metrics=metrics)


def check(prior):
    streams = dict(sparse=list(histories(False)), dense=list(histories(True)), alternating=list(alternating()))
    require({(p["pattern"], p["keep"]) for p in prior} == {(s, k) for s in streams for k in (4, 8)})
    for data in streams.values():
        require(len(data) == 25 and 15 not in data[6] and data[0][15] != data[11][15])
        require(len(data[0][-1]) < len(data[-1][-1]))
    cases = [compare(streams[p["pattern"]], p) for p in prior]
    return dict(cases=cases, **{k: sum(c[k] for c in cases) for k in ("reads", "rejected", "evicted")})
