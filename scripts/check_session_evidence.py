"""CPU-only reference checks for session studies. No weights or review files read."""
import hashlib
import json
import math
import sys
from itertools import groupby


def require(value):
    if not value:
        raise ValueError("Incompatible evidence")


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":"), sort_keys=True,
                                     allow_nan=False).encode()).hexdigest()


def reject(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError("Corruption accepted")


def bind_checkpoint(expected, observed, weights, source):
    """Compare a trusted independent pin, a reload receipt and actual bytes."""
    for key, blob in (("weights", weights), ("source", source)):
        require(blob and expected.get(key) == hashlib.sha256(blob).hexdigest())
    require(digest(expected) == digest(observed))
    require(22 in observed["mask"] and observed["pass"] in (1, 2))
    return digest(observed)


def reload_checks():
    from factory_live_train import SESSION_KEEP, session_architecture, check_architecture
    masks = {"NONE": [22,24,25,26,27,28,29], "HISTORY": [22,24,25,26,27],
             "GAP": [22,25,26,27,28,29], "BOTH": [22,25,26,27]}
    accepted = set()
    for arm in SESSION_KEEP:
        size, role = arm.split("-")
        base, count = ("w64", 332279) if size == "SM238" else ("w64-c1-d2p1u1", 185825)
        mask = masks[role]
        arch = session_architecture(arm)
        require(arch == dict(base=base, zero_features=mask))
        name = base + "+zero_features=" + str(tuple(mask))
        check_architecture(arch, dict(name=name, parameters=count))
        reject(check_architecture, arch, dict(name=name, parameters=count + 1))
        reject(check_architecture, arch, dict(name=base, parameters=count))
        for n in (1, 2):
            weights = (arm + str(n)).encode()
            source = b"synthetic-trainer"
            pin = {"arm": arm, "pass": n, "base": base, "mask": mask,
                   "weights": hashlib.sha256(weights).hexdigest(),
                   "source": hashlib.sha256(source).hexdigest()}
            accepted.add(bind_checkpoint(pin, dict(pin), weights, source))
            for key, change in (("base", "w64" if base != "w64" else "w64-c1-d2p1u1"),
                                ("pass", 3-n), ("arm", "other"), ("mask", mask[1:]),
                                ("mask", mask[::-1]), ("weights", "0"*64), ("source", "0"*64)):
                reject(bind_checkpoint, pin, {**pin, key: change}, weights, source)
            for missing in ("weights", "source"):
                reject(bind_checkpoint, pin, {k:v for k,v in pin.items() if k != missing}, weights, source)
            reject(bind_checkpoint, pin, pin, weights+b"x", source)
            reject(bind_checkpoint, pin, pin, weights, source+b"x")
    require(len(accepted) == 12)
    return "12 independent checkpoint bindings passed, 144 invalid variants rejected"


def reference(rows):
    """Rows are (history, event number, elapsed gap in seconds, grade, eligible)."""
    out = []
    seen = set()
    for history, events in groupby(rows, key=lambda x:x[0]):
        require(history not in seen)
        seen.add(history)
        session = -1
        for index, (_, number, gap, grade, keep) in enumerate(events):
            require(number == index and grade in (1, 2, 3, 4) and type(keep) is bool)
            require(math.isfinite(gap) and gap >= 0)
            if not index or gap >= 1800:
                session += 1
                position = 0
            out.append((history, number, session, position, grade, keep))
            position += 1
    return out


def join(rows, candidate, trusted):
    expected = reference(rows)
    require(expected and len(candidate) == len(expected))
    require(digest(candidate) == digest(expected) == trusted["ordered"])
    require(digest([r[-1] for r in candidate]) == trusted["mask"])
    return [(r[:2], r[4]) for r in expected if r[5]]


def label_checks():
    rows = [(0,0,0,1,False), (0,1,1799,2,True), (0,2,1800,3,True),
            (0,3,1801,4,False), (1,0,0,4,True), (1,1,12,1,True)]
    saved = [(0,0,0,0,1,False), (0,1,0,1,2,True), (0,2,1,0,3,True),
             (0,3,2,0,4,False), (1,0,0,0,4,True), (1,1,0,1,1,True)]
    trusted = dict(ordered=digest(saved), mask=digest([False,True,True,False,True,True]))
    require([g for _,g in join(rows, saved, trusted)] == [2,3,4,1])
    for j, a, b in ((4,1,2), (5,0,1), (2,1,2), (3,0,1), (0,0,4), (1,1,2)):
        changed = list(map(list, saved))
        changed[a][j], changed[b][j] = changed[b][j], changed[a][j]
        reject(join, rows, changed, trusted)
    for bad in [saved[:-1], saved[::-1], [saved[0]]+saved[:-1]]:
        reject(join, rows, bad, trusted)
    reject(join, rows, saved, dict(trusted, mask=""))
    reject(join, rows, saved, dict(trusted, ordered=""))
    return "Ordered four-grade join passed, 11 corruptions rejected"


def calibration(records, endpoint):
    require(records and endpoint in ("live", "boundary"))
    seen, errs = set(), [[] for _ in range(10)]
    for key, clock, y, p in records:
        require(clock == endpoint and key not in seen and y in (0,1) and 0 <= p <= 1)
        seen.add(key)
        errs[min(9, int(p*10))].append(p-y)
    return (abs(math.fsum(map(math.fsum, errs))) / len(records),
            math.fsum(abs(math.fsum(e)) for e in errs) / len(records))


def compare(control, candidate, endpoint):
    require([r[:3] for r in control] == [r[:3] for r in candidate])
    a,b = (calibration(data, endpoint) for data in (control, candidate))
    return tuple(y-x for x,y in zip(a,b))


def calibration_checks():
    # Unequal histories. Equal event weights here, never a mean of history averages.
    for endpoint in ("live", "boundary"):
        a = [((0,0),endpoint,0,0.), ((1,0),endpoint,1,1.), ((1,1),endpoint,1,1.)]
        b = [(*r[:3],p) for r,p in zip(a,[0.25,0.75,1.])]
        bias,ece = compare(a,b,endpoint)
        require(bias == 0 and math.isclose(ece,1/6))
        for bad in (b[::-1], b[:-1], [*b[:2],b[1]], [(*b[0][:3],float("nan")),*b[1:]],
                    [(b[0][0],endpoint,1,0.25),*b[1:]]):
            reject(compare,a,bad,endpoint)
        reject(compare,a,b,"live" if endpoint == "boundary" else "boundary")
        reject(compare,[],[],endpoint)
    return "Both endpoints passed synthetic checks, 14 invalid comparisons rejected. No live tolerance inferred."


def precision_checks():
    from factory_live_train import SESSION_KEEP, session_architecture
    require(len(SESSION_KEEP) == 6)
    for arm in SESSION_KEEP:
        arch = session_architecture(arm)
        formats = ["w8+s8hx8", "w8+lr2.16.4q6x8" if arm.startswith("SM238") else "w8+lr2.16.4q8x8"]
        for fmt, other in (formats, formats[::-1]):
            pin = dict(arm=arm, architecture=arch, state=fmt, endpoint="live", inputs="e2s-query")

            def validate(receipt):
                require(digest(pin) == digest(receipt))

            validate(json.loads(json.dumps(pin)))
            for key, wrong in (("architecture", arch["base"]),
                               ("architecture", dict(base=arch["base"])),
                               ("architecture", dict(arch, zero_features=[22])),
                               ("architecture", dict(arch, base="iter36")),
                               ("state", other), ("endpoint", "boundary"), ("inputs", "e2s")):
                reject(validate, {**pin, key: wrong})
    return "12 synthetic format bindings, 84 corruptions rejected. No format selected."


def rank_change(old, new, threshold, elapsed_ms):
    """Same synthetic prefix pool. No timers, learning guards or further answers."""
    require(old and old.keys() == new.keys() and elapsed_ms >= 0)
    require(all(0 <= p <= 1 for row in (old, new) for p in row.values()))

    def order(row):
        return sorted((c for c in row if row[c] <= threshold), key=lambda c: (row[c], c))

    def compare_rank(a, b):
        if not a or not b:
            return None, None
        overlap = len(set(a[:10]) & set(b[:10])) if min(len(a), len(b)) >= 10 else None
        return a[0] != b[0], overlap

    a, b = order(old), order(new)
    common = set(a) & set(b)
    x, y = [[c for c in row if c in common] for row in (a, b)]
    return dict(count_change=len(b)-len(a), added=set(b)-set(a), removed=set(a)-set(b),
                reopened=not a and bool(b), eligible=compare_rank(a, b), common=compare_rank(x, y),
                reset=elapsed_ms >= 1_800_000)


def rank_checks():
    for t in (.80, .82, .85):
        # Reverse insertion order to test the ID tie-break, with equality eligible.
        original = {i: t for i in reversed(range(12))}
        original[12] = 1.
        swap = {**original, 0: 1., 12: 0.}
        before = rank_change(original, swap, t, 1_799_999)
        require(before == dict(count_change=0, added={12}, removed={0}, reopened=False,
                               eligible=(True, 9), common=(False, 10), reset=False))
        reorder = {**original, 11: 0.}
        for ms in (1_800_000, 1_800_001):
            change = rank_change(original, reorder, t, ms)
            require(change["reset"] and not change["added"] and not change["removed"])
            require(change["eligible"] == change["common"] == (True, 9))
        empty = dict.fromkeys(original, 1.)
        reopened = rank_change(empty, original, t, 5_000)
        require(reopened["reopened"] and reopened["count_change"] == 12)
        require(reopened["common"] == reopened["eligible"] == (None, None))
        require(rank_change(original, empty, t, 5_000)["count_change"] == -12)
        require(rank_change({1:t}, {1:t}, t, 0)["common"] == (False, None))
        reject(rank_change, original, {**swap, 13: 0.}, t, 0)
        reject(rank_change, original, {**swap, 0:float("nan")}, t, 0)
    return "Three targets passed swaps, reordering, reset labels and empty-pool transitions."


if __name__ == "__main__":
    print({"SESSION-RELOAD":reload_checks, "LABEL-BIND":label_checks,
           "SESSION-CAL":calibration_checks, "SESSION-PRECISION":precision_checks,
           "SESSION-RANK":rank_checks}[sys.argv[1]]())
