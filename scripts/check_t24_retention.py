"""Retention of synthetic Tiny maps. Count serialized payloads, excluding indexes."""
from hashlib import sha256
from struct import pack, unpack_from


def digest(blob):
    return sha256(blob).digest()


def value(key, count, step):
    # Opaque stand-in for a pair of equal-rank eight-bit states.
    rank = min(count, 2 if count < 16 else 4)
    size = 19 + 2 * (165 + 8 * rank * 18)
    return (digest(pack("<qII", key, count, step)) * (size // 32 + 1))[:size]


def encode(rows):
    return pack("<I", len(rows)) + b"".join(
        pack("<qI", k, len(v)) + v for k, v in sorted(rows.items()))


def delta(before, after):
    changes = {k: after.get(k, b"") for k in before.keys() | after.keys()
               if before.get(k) != after.get(k)}
    return digest(encode(before)) + digest(encode(after)) + encode(changes)


def histories(dense):
    # Negative keys stand for shared notes, one per pair of cards.
    counts = {key: 14 for key in range(-8, 16)}
    rows = {k: value(k, count, 0) for k, count in counts.items()}
    yield rows.copy()
    for step in range(1, 25):
        if step == 6:
            del rows[15]
            del counts[15]
        if step == 11:
            counts[15] = 0
        cards = set(k for k in counts if k >= 0) if dense else {(step - 1) % 8}
        if step == 11:
            cards.add(15)
        for card in sorted(cards):
            for key in (card, -1 - card // 2):
                counts[key] += 1
                rows[key] = value(key, counts[key], step)
        yield rows.copy()


def require(condition):
    if not condition:
        raise ValueError("Missing or corrupt dependency")


def restore(store, index, target):
    rows = {}
    base = target
    while True:
        require(base in store)
        if store[base][0]:
            break
        base -= 1
    for step in range(base, target + 1):
        full, payload = store[step]
        if not full:
            require(payload[:32] == digest(encode(rows)) and payload[32:64] == index[step])
            payload = payload[64:]
        count, = unpack_from("<I", payload)
        pos = 4
        for _ in range(count):
            k, length = unpack_from("<qI", payload, pos)
            pos += 12
            if length:
                rows[k] = payload[pos:pos + length]
                pos += length
            else:
                require(not full and k in rows)
                del rows[k]
        require(pos == len(payload) and digest(encode(rows)) == index[step])
    return encode(rows), base


def compare(history, keep, period):
    store = {}
    originals = [encode(rows) for rows in history]
    index = [digest(blob) for blob in originals]
    peak = retained = depth = checks = rejected = fallbacks = 0
    totals = []
    for step, latest in enumerate(originals):
        patch = delta(history[step - 1], history[step]) if step % period else None
        full = patch is None or len(patch) >= len(latest)
        fallbacks += int(full and patch is not None)
        store[step] = full, latest if full else patch
        # Commit new bytes before reclaiming anything from the old window.
        peak = max(peak, sum(len(blob) for _, blob in store.values()))
        oldest = max(0, step + 1 - keep)
        anchor = max(i for i, (is_base, _) in store.items() if is_base and i <= oldest)
        store = {i: rec for i, rec in store.items() if i >= anchor}
        total = sum(len(blob) for _, blob in store.values())
        retained = max(retained, total)
        totals.append(total)
        for target in range(oldest, step + 1):
            restored, base = restore(store, index, target)
            assert restored == originals[target]
            checks += 1
            depth = max(depth, target - base)
        if step > anchor and not full:
            for victim in {anchor, step}:
                for remove in (True, False):
                    damaged = store.copy()
                    kind, blob = damaged.pop(victim)
                    if not remove:
                        damaged[victim] = kind, blob[:-1] + bytes([blob[-1] ^ 1])
                    try:
                        restore(damaged, index, step if victim == step else oldest)
                    except ValueError:
                        rejected += 1
                    else:
                        raise AssertionError("Broken chain accepted")
        if period == 1:
            assert total == sum(map(len, originals[oldest:step + 1]))
            assert peak == max(sum(map(len, originals[max(0, j - keep):j + 1]))
                               for j in range(step + 1))
    return dict(keep=keep, period=period, max_retained=retained, peak_replace=peak,
                final=totals[-1], depth=depth, verified=checks, rejected=rejected,
                fallbacks=fallbacks, totals=totals)


def check():
    if not __debug__:
        raise RuntimeError("Assertions required")
    sizes = [len(encode({k: value(k, n, 0) for k in range(64)})) for n in (1, 2, 16)]
    assert sizes == [41540, 59972, 96836]
    cases = []
    for dense in (False, True):
        history = list(histories(dense))
        assert len(history) == 25 and 15 not in history[6] and 15 in history[11]
        assert len(history[2][-1]) > len(history[0][-1])
        for keep in (1, 4, 8):
            control = compare(history, keep, 1)
            for period in (1, 4, 8):
                r = control.copy() if period == 1 else compare(history, keep, period)
                assert r["verified"] == sum(min(i + 1, keep) for i in range(25))
                assert r["depth"] < period
                if dense:
                    assert r["totals"] == control["totals"] and r["depth"] == 0
                elif period > 1:
                    assert r["depth"] == period - 1 and r["rejected"] > 0
                r["smaller_steps"] = sum(x < y for x, y in zip(r.pop("totals"), control["totals"]))
                cases.append(dict(dense=dense, **r))
    return dict(sizes=sizes, cases=cases)


if __name__ == "__main__":
    print(check())
