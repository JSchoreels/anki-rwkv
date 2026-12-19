"""Synthetic decision table for learning repeat guards, build 126. No native calls.

Source 98489228fd3bc12e052bf2cd81dd32ab5f8cdb97, rslib/src/scheduler:
rwkv.rs:1009 (spacing), queue/rwkv.rs:18-115 (refresh, relaxation and shown top),
queue/learning.rs:31-46 and queue/mod.rs:321 (selection). Inputs describe
already-built queue entries. Ordinary reviews are preselected, with fixed scores.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Entry:
    card: int
    kind: str
    last: int | None
    intervening: int | None
    due: int = 0


def selection(entries, now, shown=None, ahead=0):
    """Return selectable IDs, final visible IDs and whether the count rule relaxed."""
    candidates = {e.card for e in entries if e.kind != 'intra' or e.due <= now+ahead}

    def blocked(min_count):
        return {e.card for e in entries if e.kind in ('intra', 'inter') and
                ((e.last is not None and max(0, now-e.last) < 90) or
                 (e.intervening is not None and e.intervening < min_count))}

    denied = blocked(3)
    visible = candidates - (denied - {shown})
    relax = bool(denied) and all(c == shown and c in denied for c in visible)
    if relax:
        denied = blocked(0)
    return candidates-denied, candidates-(denied-{shown}), relax


def check():
    intra = Entry(1, 'intra', 0, 2)
    inter = Entry(2, 'inter', 0, 3)
    review = Entry(3, 'review', 85, 0)
    later = Entry(4, 'intra', None, None, 100)
    empty = set()
    # In each row, scores are constant. The last three fields are expected results.
    cases = [
        ([intra], 89, None, 0, empty, empty, True),
        ([intra], 90, None, 0, {1}, {1}, True),
        ([intra], 91, None, 0, {1}, {1}, True),
        ([intra, inter], 89, 1, 0, empty, {1}, True),
        ([intra, inter], 90, 1, 0, {2}, {1, 2}, False),
        ([intra, inter], 91, None, 0, {2}, {2}, False),
        ([intra, review], 90, None, 0, {3}, {3}, False),
        ([intra, later], 90, None, 9, {1}, {1}, True),
        ([intra, later], 90, None, 10, {4}, {4}, False),
        ([inter], 89, None, 0, empty, empty, True),
        ([inter], 90, None, 0, {2}, {2}, False),
        ([inter], 91, None, 0, {2}, {2}, False),
        ([later], 99, None, 0, empty, empty, False),
        ([later], 100, None, 0, {4}, {4}, False),
    ]
    for entries, now, shown, ahead, eligible, visible, relax in cases:
        actual = selection(entries, now, shown, ahead)
        if actual != (eligible, visible, relax):
            raise AssertionError((entries, now, actual))
    print(f"{len(cases)} synthetic guard cases passed at fixed scores. No native verification.")


if __name__ == '__main__':
    check()
