"""Invented source manifest for cross-export clock identity. No export readers."""
from dataclasses import dataclass, replace
from itertools import permutations

LIMIT = 2**63 - 1
REVISIONS = ("original-v1", "clock-v2")


@dataclass(frozen=True)
class Event:
    user: int
    answer: int
    original_key: int
    clock_key: int
    retained: bool


@dataclass(frozen=True)
class Row:
    user: int
    key: int
    card: int
    grade: int
    duration: int
    show: int | None = None


# A separately authored, fixed witness predating both synthetic views.
# Neither a claimed source label nor a digest of a proposed join establishes provenance.
WITNESS = (
    Event(1, 10000, 2, 91, True),
    Event(1, 12000, 9, 47, True),
    Event(1, 14500, 31, 83, False),
    Event(1, 16000, 98, 3, True),
    Event(2, 10000, 2, 91, True),
)
CARDS = {(1, 17): 55, (1, 29): 56, (2, 17): 88}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def number(n):
    return type(n) is int and 0 <= n <= LIMIT


def align(original, clocks, revisions, witness, cards):
    """Return display times in original order only after full, independent validation."""
    require(revisions == REVISIONS, "revision")
    require(witness == WITNESS and cards == CARDS, "untrusted map")
    expected = {(e.user, e.original_key): e for e in WITNESS if e.retained}
    timed = {}
    for row in clocks:
        require(all(map(number, (row.user, row.key, row.card, row.grade, row.duration, row.show))),
                "clock field")
        require(row.duration <= LIMIT - row.show, "overflow")
        key = row.user, row.key
        require(key not in timed, "duplicate clock")
        timed[key] = row
    require(set(timed) == {(e.user, e.clock_key) for e in expected.values()}, "clock membership")

    result = []
    for row in original:
        require(all(map(number, (row.user, row.key, row.card, row.grade, row.duration)))
                and row.show is None, "original field")
        event = expected.pop((row.user, row.key), None)
        require(event is not None, "original membership")
        other = timed[row.user, event.clock_key]
        require(CARDS.get((row.user, row.card)) == other.card, "card")
        require(row.duration == other.duration and 1 <= row.grade == other.grade <= 4, "values")
        require(other.show + other.duration == event.answer, "source event")
        result.append(other.show)
    require(not expected, "missing original")
    return result


def check():
    base = [Row(1, 2, 17, 3, 900), Row(1, 9, 17, 3, 900),
            Row(1, 98, 29, 3, 900), Row(2, 2, 17, 3, 900)]
    times = [Row(1, 91, 55, 3, 900, 9100), Row(1, 47, 55, 3, 900, 11100),
             Row(1, 3, 56, 3, 900, 15100), Row(2, 91, 88, 3, 900, 9100)]
    truth = [9100, 11100, 15100, 9100]
    accepted = 0
    for order in permutations(range(4)):
        for other in permutations(times):
            result = align([base[i] for i in order], other, REVISIONS, WITNESS, CARDS)
            require(result == [truth[i] for i in order], "order")
            accepted += 1

    def change(**fields):
        return [replace(times[0], **fields), *times[1:]]

    # Require the intended rejection for each fault.
    faults = [
        ("revision", dict(revisions=REVISIONS[::-1])),
        ("untrusted map", dict(witness=None)),
        ("untrusted map", dict(witness=tuple(replace(e, clock_key=e.original_key) for e in WITNESS))),
        ("untrusted map", dict(witness=tuple(replace(e, retained=True) for e in WITNESS))),
        ("untrusted map", dict(cards={})),
        ("clock field", dict(clocks=change(show=9100.0))),
        ("clock field", dict(clocks=change(duration=-1))),
        ("overflow", dict(clocks=change(show=LIMIT-899))),
        ("duplicate clock", dict(clocks=times+[times[0]])),
        ("clock membership", dict(clocks=times[:-1])),
        ("clock membership", dict(clocks=times+[Row(1, 83, 55, 3, 900, 13600)])),
        ("original membership", dict(original=base+[Row(1, 31, 17, 3, 900)])),
        ("original membership", dict(original=base+[base[0]])),
        ("missing original", dict(original=base[:-1])),
        ("original field", dict(original=[replace(base[0], user=True), *base[1:]])),
        ("card", dict(clocks=change(card=88))),
        ("values", dict(clocks=change(grade=1))),
        ("values", dict(clocks=change(duration=901))),
        ("source event", dict(clocks=[replace(times[0], show=11100),
                                       replace(times[1], show=9100), *times[2:]])),
    ]
    for reason, changes in faults:
        args = dict(original=base, clocks=times, revisions=REVISIONS, witness=WITNESS, cards=CARDS)
        args.update(changes)
        try:
            align(**args)
        except ValueError as exc:
            require(str(exc) == reason, "unexpected rejection")
        else:
            raise AssertionError(reason)
    return dict(orders=accepted, events=accepted*4, rejected=len(faults))


if __name__ == "__main__":
    print(check())
