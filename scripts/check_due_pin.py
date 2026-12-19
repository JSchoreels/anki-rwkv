"""Invented build 126 shown-card rebuilds. No native execution."""
from itertools import product

# Card 1 is the previously displayed card. None denotes a new card.
SHOWN = (("new", None),) + tuple(product(("review", "exempt"), (70, 78, 87)))


def gather(shown, others, limit, siblings, preserve):
    kind, score = shown
    scores = dict(enumerate(others, 2))
    if kind != "new":
        scores[1] = score
    free = limit
    seen = set()
    reviews, new = [], []

    def insert(card):
        nonlocal free
        exempt = card == 1 and kind == "exempt"
        if not exempt and not free:
            return
        note = 1 if card == 2 and siblings else card
        if note in seen:
            return
        seen.add(note)
        if not exempt:
            free -= 1
        (reviews if card in scores else new).append(card)

    if preserve:
        insert(1)
    for card in sorted(scores, key=lambda x: (scores[x], x)):
        if scores[card] <= 82 and not (preserve and card == 1):
            insert(card)
    if kind == "new" and not preserve:
        insert(1)
    reviews.sort(key=lambda x: (scores[x], x))
    queue = reviews + new
    if preserve:
        queue.remove(1)
        queue.insert(0, 1)
    return tuple(queue), (len(new), len(reviews)), limit - free


def reference(shown, others, limit, siblings, preserve):
    # Eligible ordinary reviews in two score bands. The shown review wins ties.
    kind, score = shown
    ordered = [i for band in (74, 78) for i, value in enumerate(others, 2) if value == band]
    if preserve:
        reserved = int(kind != "exempt")
        tail = [i for i in ordered if not (siblings and i == 2)][:limit - reserved]
        ids = (1, *tail)
        return ids, (int(kind == "new"), len(tail) + int(kind != "new")), len(tail) + reserved

    if kind == "new":
        tail = ordered[:limit]
        allowed = int(len(tail) < limit and not (siblings and 2 in tail))
        return tuple(tail) + (1,) * allowed, (allowed, len(tail)), len(tail) + allowed

    # Earlier eligible card 2 suppresses card 1 if it wins strictly on rank.
    admitted = score <= 82 and not (siblings and others[0] < score)
    if admitted:
        if siblings:
            ordered = [i for i in ordered if i != 2]
        before = sum(others[i - 2] < score for i in ordered)
        if kind == "exempt":
            ordered = ordered[:limit]
            ordered.insert(min(before, limit), 1)
            return tuple(ordered), (0, len(ordered)), len(ordered) - 1
        ordered.insert(before, 1)
    ids = tuple(ordered[:limit])
    return ids, (0, len(ids)), len(ids)


def check():
    if not __debug__:
        raise RuntimeError("Shown-card checks require assertions")
    full = (74, 78, 86, 86, 86)
    examples = 0
    for shown, expected in (
        (("review", 87), ((1, 2), (0, 2), 2)),
        (("exempt", 87), ((1, 2, 3), (0, 3), 2)),
        (("new", None), ((1, 2), (1, 1), 2)),
    ):
        assert gather(shown, full, 2, False, False) == ((2, 3), (0, 2), 2)
        assert gather(shown, full, 2, False, True) == expected
        examples += 2
    assert gather(("review", 87), full, 2, True, True) == ((1, 3), (0, 2), 2)
    examples += 1
    pairs = 0
    for args in product(SHOWN, product((74, 78, 86), repeat=5), range(1, 6), (False, True)):
        for preserve in (False, True):
            result = gather(*args, preserve)
            ids, counts, charged = result
            assert result == reference(*args, preserve), (args, preserve, result)
            assert len(ids) == len(set(ids)) == sum(counts) and charged <= args[2]
            if preserve:
                assert ids[0] == 1
        pairs += 1
    return dict(pairs=pairs, queues=2 * pairs, examples=examples)


if __name__ == "__main__":
    print(check())
