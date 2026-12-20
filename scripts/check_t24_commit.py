"""Interrupt Tiny snapshot replacement in an in-memory object store.

The only publication primitive is atomic replacement of one root. The journal
is staging space, never evidence of a commit. No filesystem durability claim.
"""
from struct import pack, unpack_from

from check_t24_retention import digest, encode, histories, require
from check_t24_shared import references, restore, snapshot


def alternating():
    # Apply only the changes of each step, alternating sparse and dense inputs.
    sparse, dense = (list(histories(flag)) for flag in (False, True))
    current = sparse[0].copy()
    yield current.copy()
    for i in range(1, 25):
        history = sparse if i % 2 else dense
        for key in history[i-1].keys() - history[i].keys():
            current.pop(key)
        for key, value in history[i].items():
            if history[i-1].get(key) != value:
                current[key] = value
        yield current.copy()


def root(generation, entries):
    data = pack("<II", generation, len(entries)) + b"".join(entries)
    return data + digest(data)


def recover(committed, objects, shared):
    """No journal, generation oracle or previous root available to this reader."""
    require(len(committed) >= 40 and digest(committed[:-32]) == committed[-32:])
    gen, n = unpack_from("<II", committed)
    require(n <= gen and len(committed) == 40 + 64*n)
    live, result = {}, []
    for pos in range(8, 8 + n*64, 64):
        key, expected = committed[pos:pos+32], committed[pos+32:pos+64]
        require(key in objects and digest(objects[key]) == key)
        blob = live[key] = objects[key]
        if shared:
            for k in references(blob):
                require(k in objects)
                live[k] = objects[k]
            result.append(restore(blob, live, expected))
        else:
            require(digest(blob) == expected)
            result.append(blob)
    return gen, result, live


def volume(committed, journal, objects):
    # Both policies include object names (32 bytes), lengths and payloads.
    return len(committed) + len(journal) + sum(36 + len(v) for v in objects.values())


def simulate(data, keep, shared):
    originals = [encode(rows) for rows in data]
    store, entries = {}, []
    committed, journal = root(0, []), b""
    peak = retained = rejected = journal_max = root_max = 0
    stops = dict(begin=0, torn=0, record=0, manifest=0, journal=0,
                 switched=0, reclaimed=0, cleared=0)

    def interrupt(stage, expected):
        nonlocal peak, journal_max, root_max
        peak = max(peak, volume(committed, journal, store))
        root_max = max(root_max, len(committed))
        journal_max = max(journal_max, len(journal))
        generation, window, clean = recover(committed, store, shared)
        require(generation == expected and window == originals[max(0, expected-keep):expected])
        require(recover(committed, clean, shared) == (generation, window, clean))
        stops[stage] += 1
        return clean

    for i, rows in enumerate(data):
        interrupt("begin", i)
        blob, records = snapshot(rows) if shared else (originals[i], {})
        name = digest(blob)
        require(name not in records)
        for key, value in [*records.items(), (name, blob)]:
            if key in store:
                require(store[key] == value)
                continue
            store[key] = value[:len(value)//2]
            require(0 < len(store[key]) < len(value))
            interrupt("torn", i)
            store[key] = value
            interrupt("manifest" if key == name else "record", i)

        entries = (entries + [name + digest(originals[i])])[-keep:]
        planned = root(i+1, entries)
        journal = digest(committed) + planned[:len(planned)//2]
        interrupt("torn", i)
        journal = digest(committed) + planned
        interrupt("journal", i)
        require(journal[:32] == digest(committed))
        committed = journal[32:]  # one atomic publication in this simulation
        live = interrupt("switched", i+1)
        for key in sorted(store.keys() - live.keys()):
            del store[key]
            interrupt("reclaimed", i+1)
        journal = b""
        require(interrupt("cleared", i+1) == store)
        retained = max(retained, volume(committed, journal, store))

        # Staged writes may tear, committed records may never go missing.
        victim = references(blob)[0] if shared else name
        require(victim in store)
        missing = dict(store)
        del missing[victim]
        require(len(missing) + 1 == len(store))
        for bad_root, bad_objects in ((committed[:-1], store), (committed, missing)):
            try:
                recover(bad_root, bad_objects, shared)
            except ValueError:
                rejected += 1
            else:
                raise AssertionError("Undetected committed damage")

    require(all(stops[k] == 25 for k in ("begin", "manifest", "journal", "switched", "cleared")))
    require(stops["torn"] == 50 + stops["record"] and stops["reclaimed"] >= 25-keep)
    require((stops["record"] > 0) == shared and rejected == 50)
    require(root_max == 40 + 64*keep and journal_max == root_max + 32)
    return dict(stops=stops, rejected=rejected, retained=retained, peak=peak,
                root_bytes=root_max, journal_bytes=journal_max)


def check():
    cases = []
    for pattern, stream in (("sparse", histories(False)), ("dense", histories(True)),
                            ("alternating", alternating())):
        rows = list(stream)
        require(len(rows) == 25 and 15 not in rows[6] and 15 in rows[11])
        for keep in (4, 8):
            full = simulate(rows, keep, False)
            shared = simulate(rows, keep, True)
            smaller = all(shared[k] < full[k] for k in ("retained", "peak"))
            cases.append(dict(pattern=pattern, keep=keep, full=full, shared=shared, smaller=smaller))
    both = [c[policy] for c in cases for policy in ("full", "shared")]
    return dict(cases=cases, interruptions=sum(sum(c["stops"].values()) for c in both),
                rejected=sum(c["rejected"] for c in both),
                park=not all(c["smaller"] for c in cases if c["pattern"] == "sparse"))
