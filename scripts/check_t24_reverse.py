"""Synthetic newest-first snapshots. Count serialized payloads and transaction writes."""
from check_t24_retention import delta, digest, encode, histories, restore, value


def alternating():
    counts = dict.fromkeys(range(-8, 16), 14)
    rows = {k: value(k, n, 0) for k, n in counts.items()}
    yield rows.copy()
    for step in range(1, 25):
        if step == 6:
            del rows[15], counts[15]
        if step == 11:
            counts[15] = 0
        cards = {k for k in counts if k >= 0} if step % 2 == 0 else {(step - 1) % 8}
        if step == 11:
            cards.add(15)
        for card in sorted(cards):
            for k in (card, -1 - card // 2):
                counts[k] += 1
                rows[k] = value(k, counts[k], step)
        yield rows.copy()


def faults(store, pins, key):
    # A missing dependency and a damaged payload must each fail recovery.
    for missing in (True, False):
        broken = store.copy()
        full, payload = broken.pop(key)
        if not missing:
            broken[key] = full, payload[:-1] + bytes([payload[-1] ^ 1])
        try:
            restore(broken, pins, key)
        except ValueError:
            continue
        raise AssertionError("corrupt recovery accepted")
    return 2


def inventory(history, keep, period, prior):
    # Negating time lets the existing replay reader walk from newest to oldest.
    reverse = period == 0
    direction = -1 if reverse else 1
    originals = [encode(rows) for rows in history]
    pins = {direction * i: digest(blob) for i, blob in enumerate(originals)}
    store = {}
    peak = retained = writes = latest_depth = max_depth = verified = rejected = 0
    patches = expired = 0
    for i, blob in enumerate(originals):
        oldest = max(0, i + 1 - keep)
        staged = {direction * i: (True, blob)}
        if reverse and i:
            change = delta(history[i], history[i-1])
            previous = 1 - i
            assert store[previous] == (True, originals[i-1])
            if len(change) < len(originals[i-1]):
                staged[previous] = False, change
                patches += 1
            # Otherwise reuse the existing full previous point with no rewrite.
        elif not reverse and i % period:
            change = delta(history[i-1], history[i])
            if len(change) < len(blob):
                staged[i] = False, change
                patches += 1
        # Both the old window and all newly written objects coexist until commit.
        added = sum(len(data) for _, data in staged.values())
        peak = max(peak, sum(len(data) for _, data in store.values()) + added)
        writes += added
        store.update(staged)
        start = oldest if reverse else max(k for k, (base, _) in store.items() if base and k <= oldest)
        store = {k: v for k, v in store.items() if k * direction >= start}
        assert set(store) == {direction * j for j in range(start, i+1)}
        expired = max(expired, oldest - start)
        retained = max(retained, sum(len(data) for _, data in store.values()))
        if prior is None:
            for j in range(oldest, i+1):
                key = direction * j
                output, base = restore(store, pins, key)
                assert output == originals[j]
                verified += 1
                max_depth = max(max_depth, key - base)
                if j == i:
                    latest_depth = max(latest_depth, key - base)
            if reverse:
                for key in store:
                    rejected += faults(store, pins, key)
                if not store[-oldest][0]:
                    # Time runs backward in this map. Remove the actual next point.
                    damaged = store.copy()
                    dependency = -(oldest + 1)
                    assert dependency in damaged
                    del damaged[dependency]
                    assert len(damaged) == len(store) - 1
                    try:
                        restore(damaged, pins, -oldest)
                    except ValueError:
                        rejected += 1
                    else:
                        raise AssertionError("orphaned patch accepted")
        else:
            # Closed forward controls supply recovery evidence. Count writes only.
            base = max(k for k, (full, _) in store.items() if full)
            latest_depth = max(latest_depth, i - base)
            max_depth = max(max_depth, i - base)
    if prior is not None:
        assert (retained, peak, max_depth) == tuple(prior[k] for k in ("max_retained", "peak_replace", "depth"))
    if reverse:
        assert latest_depth == expired == 0 and max_depth < keep
        assert writes == sum(map(len, originals)) + sum(
            len(p) for j in range(1, len(history))
            if len(p := delta(history[j], history[j-1])) < len(originals[j-1]))
    elif period == 1:
        assert writes == sum(map(len, originals))
    return dict(period=period, keep=keep, max_retained=retained, peak_replace=peak,
                writes=writes, latest_depth=latest_depth, depth=max_depth, patches=patches,
                expired=expired, verified=verified, rejected=rejected)


def check(prior):
    if not __debug__:
        raise RuntimeError("Assertions required")
    controls = {(r["dense"], r["keep"], r["period"]): r for r in prior}
    assert len(controls) == 18
    cases = []
    for mode in ("sparse", "dense", "alternating"):
        history = list(alternating() if mode == "alternating" else histories(mode == "dense"))
        assert len(history) == 25 and 15 not in history[6] and 15 in history[11]
        assert len(history[0][-1]) < len(history[2][-1])
        for keep in (4, 8):
            group = {}
            for period in (1, 4, 8, 0):
                saved = None if period == 0 or mode == "alternating" else controls[mode == "dense", keep, period]
                item = inventory(history, keep, period, saved)
                group[period] = item
                cases.append(dict(mode=mode, **item))
            if mode == "dense":
                assert group[0]["patches"] == 0
                for field in ("max_retained", "peak_replace", "writes", "depth"):
                    assert group[0][field] == group[1][field]
            else:
                assert group[0]["patches"] > 0 and group[0]["writes"] > group[1]["writes"]
    assert sum(c["verified"] for c in cases) == 1596
    assert sum(c["rejected"] for c in cases) > 1596
    return cases
