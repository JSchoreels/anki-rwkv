"""Source-derived build 126 minimum pulls. Invented scores only, no app or model."""
from itertools import combinations, product

from check_due_capacity import Scope, project


# Integer percentages. A and B have indices 0 and 1, the selected root has 2.
SCORE = {1: 77, 2: 82, 3: 83, 4: 85, 5: 85, 6: 90, 7: 84}
LEAF = {1: 1, 2: 0, 3: 0, 4: 1, 5: 0, 6: 1, 7: 1}
EXEMPT = {1, 7}
ROOT = 2


def order(card):
    return SCORE[card], card


def gather(cards, limits, minima, spaced, new_first):
    slots, remaining = list(limits), list(minima)
    selected, pulled = [], []

    def reserve(card):
        leaf = LEAF[card]
        if card not in EXEMPT:
            if not slots[ROOT] or not slots[leaf]:
                return False
            for index in (leaf, ROOT):
                slots[index] -= 1
                remaining[index] = max(0, remaining[index] - 1)
        selected.append(card)
        return True

    ranked = sorted(cards, key=order)
    for card in ranked:
        if SCORE[card] <= 82:
            reserve(card)
    new = int(new_first and slots[ROOT] > 0)
    slots[ROOT] -= new
    attempted = set()
    for children in (True, False):
        for card in ranked:
            index = LEAF[card] if children else ROOT
            if not slots[ROOT]:
                break
            if not remaining[index] or card in attempted or card in EXEMPT:
                continue
            if SCORE[card] <= 82 or (card == 3 and not spaced):
                continue
            attempted.add(card)
            if reserve(card):
                pulled.append(card)
    if not new_first:
        new = int(slots[ROOT] > 0)
    return tuple(sorted(selected, key=order)), tuple(pulled), new


def display(reviews, pulls, new, new_first):
    """AfterReviews merge, with minimum pulls partitioned out under priority."""
    tail = set(pulls) if new_first else set()
    before = tuple(card for card in reviews if card not in tail)
    after = tuple(card for card in reviews if card in tail)
    return before + (8,) * new + after


def best(pool, count, caps):
    # Exhaustively maximize cardinality, then choose the lowest ordered score vector.
    for size in range(min(count, len(pool)), -1, -1):
        possible = [group for group in combinations(sorted(pool, key=order), size)
                    if all(sum(LEAF[c] == i for c in group) <= cap
                           for i, cap in enumerate(caps))]
        if possible:
            return min(possible, key=lambda group: tuple(map(order, group)))
    raise AssertionError("invalid capacity")


def reference(due, capacity, floors, spaced, new_first):
    left, right, total = capacity  # after the ordinary reviews
    pool = {4, 5, 6}
    if spaced:
        pool.add(3)
    free = max(0, total - int(new_first))
    children = best(pool, free, (min(left, floors[0]), min(right, floors[1])))
    caps = (left - len(set(children) & {3, 5}), right - len(set(children) & {4, 6}))
    parents = best(pool.difference(children), max(0, min(free, floors[2]) - len(children)), caps)
    pulls = children + parents
    # One new card at the selected root, displayed after ordinary reviews.
    new = int(total > (0 if new_first else len(pulls)))
    return tuple(sorted(due + pulls, key=order)), pulls, new


def check():
    if not __debug__:
        raise RuntimeError("Identity checks require assertions")
    base = (7, 6, 5, 4, 3)
    # B's minimum gets 4 before the parent picks 3. Display order is reversed.
    assert gather(base, (2, 2, 2), (0, 1, 2), True, False) == ((3, 4), (4, 3), 0)
    priority_case = gather(base, (2, 2, 2), (0, 1, 2), True, True)
    assert priority_case == ((4,), (4,), 1) and display(*priority_case, True) == (8, 4)
    assert gather(base, (1, 1, 1), (1, 1, 1), False, False) == ((4,), (4,), 0)
    cases = 0
    for due, spaced, priority, reverse in product(
            ((), (1,), (2,), (1, 2)), (False, True), (False, True), (False, True)):
        charged = int(2 in due)
        cards = base + due
        if reverse:
            cards = cards[::-1]
        for left, right, total in product(range(3), range(3), range(1, 5)):
            limits = (left + charged, right, total + charged)
            scope = Scope("root", (2, 3, 4, 5, 6) if charged else (3, 4, 5, 6),
                          limits[2], exempt=(1,) if 1 in due else (), fresh=(8,), new_first=priority)
            for a, b, root in product(range(3), repeat=3):
                actual = gather(cards, limits, (a + charged, b, root + charged), spaced, priority)
                expected = reference(due, (left, right, total), (a, b, root), spaced, priority)
                assert actual == expected, (cards, limits, a, b, root, spaced, priority, actual, expected)
                reviews, pulls, new = actual
                available, _, fresh, *_ = project(scope, "root", (2,) if charged else (), pulls)
                assert (available, fresh) == (len(reviews), new)
                queue = display(*actual, priority)
                extra = tuple(sorted(expected[1], key=order))
                fresh_ids = (8,) * expected[2]
                target = due + (fresh_ids + extra if priority else extra + fresh_ids)
                assert queue and queue[0] == target[0] and queue == target
                cases += 1
    assert cases == 31104
    return dict(cases=cases, examples=3)


if __name__ == "__main__":
    print(check())
