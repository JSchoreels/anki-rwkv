"""Direct, independent Tiny recovery manifests over immutable synthetic records."""
from struct import pack, unpack_from

from check_t24_retention import digest, encode, histories, require


def snapshot(rows):
    # A record includes its owner. The ordered manifest contains only direct IDs.
    records = {}
    for key, payload in sorted(rows.items()):
        blob = pack("<qI", key, len(payload)) + payload
        name = digest(blob)
        require(name not in records)
        records[name] = blob
    return pack("<I", len(records)) + b"".join(records), records


def references(manifest):
    require(len(manifest) >= 4)
    count, = unpack_from("<I", manifest)
    require(count > 0 and len(manifest) == 4 + 32*count)
    ids = tuple(manifest[i:i+32] for i in range(4, len(manifest), 32))
    require(len(set(ids)) == count)
    return ids


def restore(manifest, store, expected):
    # No other manifest, older base or patch is accessible to this reader.
    rows = {}
    for name in references(manifest):
        blob = store.get(name)
        require(blob is not None and digest(blob) == name and len(blob) > 12)
        key, size = unpack_from("<qI", blob)
        require(len(blob) == 12+size and key not in rows)
        rows[key] = blob[12:]
    require(list(rows) == sorted(rows))
    data = encode(rows)
    require(digest(data) == expected)
    return data


def inject(manifest, store, expected, target):
    ids = references(manifest)
    a, b = ids[target % len(ids)], ids[(target+1) % len(ids)]
    require(a != b and store[a] != store[b])
    for kind in ("missing", "damaged", "exchanged"):
        bad = store.copy()
        if kind == "missing":
            del bad[a]
            require(len(bad) == len(store)-1 and a not in bad)
        elif kind == "damaged":
            bad[a] = bad[a][:-1] + bytes([bad[a][-1] ^ 1])
            require(bad[a] != store[a])
        else:
            bad[a], bad[b] = bad[b], bad[a]
            require(bad[a] != store[a] and bad[b] != store[b])
        try:
            restore(manifest, bad, expected)
        except ValueError:
            continue
        raise AssertionError(f"Undetected {kind} record")
    return 3


def size(objects):
    return sum(map(len, objects.values()))


def compare(history, dense, keep, prior):
    controls = {x["period"]: x for x in prior if x["dense"] == dense and x["keep"] == keep}
    require(set(controls) == {1, 4, 8})
    originals = [encode(rows) for rows in history]
    lengths = list(map(len, originals))
    full = controls[1]
    require(full["max_retained"] == max(sum(lengths[i:i+keep]) for i in range(25)))
    require(full["peak_replace"] == max(sum(lengths[i:i+keep+1]) for i in range(25)))
    store, manifests = {}, {}
    peak = retained = checks = rejected = writes = roots = 0
    record_peak = manifest_peak = pruned = 0
    for step, rows in enumerate(history):
        manifest, records = snapshot(rows)
        old = size(store) + size(manifests)
        fresh = {k: v for k, v in records.items() if k not in store}
        require(all(store.get(k, v) == v for k, v in records.items()))
        store.update(fresh)
        manifests[step] = manifest
        writes += size(fresh)
        roots += len(manifest)
        replacement = size(store) + size(manifests)
        require(replacement == old + size(fresh) + len(manifest))
        peak = max(peak, replacement)

        if step >= keep:
            del manifests[step-keep]
        first = max(0, step+1-keep)
        require(list(manifests) == list(range(first, step+1)))
        live = {k for m in manifests.values() for k in references(m)}
        for key in store.keys() - live:
            del store[key]
            pruned += 1
        require(set(store) == live)
        # Independent accounting by unique (owner, bytes), without record IDs.
        unique = set().union(*(h.items() for h in history[first:step+1]))
        require(size(store) == sum(12+len(v) for _, v in unique))
        require(size(manifests) == sum(4+32*len(h) for h in history[first:step+1]))
        record_peak = max(record_peak, size(store))
        manifest_peak = max(manifest_peak, size(manifests))
        retained = max(retained, size(store)+size(manifests))
        for target, root in manifests.items():
            expected = digest(originals[target])
            require(restore(root, store, expected) == originals[target])
            checks += 1
            rejected += inject(root, store, expected, target)
    require(pruned > 0 and checks == full["verified"] and rejected == 3*checks)
    return dict(dense=dense, keep=keep, verified=checks, rejected=rejected, depth=0,
                max_retained=retained, peak_replace=peak, max_records_bytes=record_peak,
                max_manifest_bytes=manifest_peak, record_writes=writes, manifest_writes=roots,
                written=writes+roots, full_written=sum(lengths), pruned=pruned,
                controls={str(k): [x["max_retained"], x["peak_replace"], x["depth"]]
                          for k, x in controls.items()},
                smaller=retained < full["max_retained"] and peak < full["peak_replace"])


def check(prior):
    require(len(prior) == 18)
    cases = []
    for dense in (False, True):
        data = list(histories(dense))
        require(len(data) == 25 and 15 not in data[6] and 15 in data[11])
        for keep in (4, 8):
            cases.append(compare(data, dense, keep, prior))
    require(sum(c["verified"] for c in cases) == 532)
    require(sum(c["rejected"] for c in cases) == 1596)
    return dict(cases=cases, park=not any(c["smaller"] and not c["dense"] for c in cases))
