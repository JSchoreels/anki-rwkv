"""Source-derived sibling suppression on invented build 126 queues, no app calls."""
from itertools import product

REVIEW = 1
NEW = 2


def gather(flags, scores, day, cap, day_first, new_first):
    """One selected root. One interday card at most. No minimum pulls."""
    modes = {}
    reviews, learning, fresh = [], [], []
    left = cap

    def attempt(card, note, mask, deny, destination):
        nonlocal left
        if not left:
            return
        previous = modes.get(note, 0)
        modes[note] = previous | mask
        if not previous & deny:
            destination.append(card)
            left -= 1

    # Interday learning is gathered before reviews even if displayed later.
    if day:
        attempt(1, day, flags[0], 0, learning)
    recall = {2: scores[0], 3: scores[1], 4: 76}
    for card in sorted(recall, key=lambda c: (recall[c], c)):
        if recall[card] <= 82:
            if card == 4:
                attempt(card, 3, 0, REVIEW, reviews)
            else:
                attempt(card, 1, flags[card - 1], REVIEW, reviews)
    attempt(5, 1, 0, NEW, fresh)
    queue = learning + reviews if day_first else reviews + learning
    queue = fresh + queue if new_first else queue + fresh
    return tuple(queue), (len(fresh), len(learning), len(reviews))


def reference(flags, scores, day, cap, day_first, new_first):
    # Determine blockers directly from the earlier eligible siblings. A denied
    # sibling contributes its own flags. A score above target contributes none.
    # No later card fits once the shared limit binds, so cap the filtered prefix.
    day_mode = flags[0] if day == 1 else 0
    a, b = scores
    keep_a = a <= 82 and not (day_mode & REVIEW or (b < a and flags[2] & REVIEW))
    keep_b = b <= 82 and not (day_mode & REVIEW or (a <= b and flags[1] & REVIEW))
    keep_new = not (day_mode & NEW or (a <= 82 and flags[1] & NEW)
                    or (b <= 82 and flags[2] & NEW))
    candidates = [(76, 4)]
    if keep_a:
        candidates.append((a, 2))
    if keep_b:
        candidates.append((b, 3))
    prefix = ([1] if day else []) + [card for _, card in sorted(candidates)]
    if keep_new:
        prefix.append(5)
    prefix = prefix[:cap]
    # Display priority is independent of the order in which the limit was charged.
    priority = {1: -1 if day_first else 1, 5: -2 if new_first else 2}
    visible = tuple(sorted(prefix, key=lambda card: priority.get(card, 0)))
    counts = (int(5 in prefix), int(1 in prefix), sum(c in (2, 3, 4) for c in prefix))
    return visible, counts


def check():
    if not __debug__:
        raise RuntimeError("Sibling comparisons require assertions")
    # The first sibling denies the second. Its suppressed sibling still denies new.
    assert gather((0, REVIEW, NEW), (70, 75), 0, 5, False, False) == ((2, 4), (0, 0, 2))
    assert gather((0, REVIEW, NEW), (75, 70), 0, 5, False, False) == ((3, 2, 4), (0, 0, 3))
    # Hand-worked shared versus unrelated day-learning note and binding cap.
    assert gather((REVIEW, 0, 0), (70, 75), 1, 3, False, True) == ((5, 4, 1), (1, 1, 1))
    assert gather((REVIEW, 0, 0), (70, 75), 2, 3, False, True) == ((2, 3, 1), (0, 1, 2))
    # An above-target sibling cannot suppress new. Equal recalls break on card ID.
    assert gather((0, NEW, 0), (83, 75), 0, 5, False, True) == ((5, 3, 4), (1, 0, 2))
    assert gather((0, REVIEW, 0), (75, 75), 0, 5, False, False) == ((2, 4, 5), (1, 0, 2))
    cases = 0
    for args in product(product(range(4), repeat=3), product((70, 75, 80, 83), repeat=2),
                        range(3), range(1, 6), (False, True), (False, True)):
        queue, counts = gather(*args)
        truth, expected = reference(*args)
        assert queue and queue[0] == truth[0] and queue == truth, args
        assert counts == expected and sum(counts) == len(queue) <= args[3], args
        cases += 1
    return dict(cases=cases, examples=6)


if __name__ == "__main__":
    print(check())
