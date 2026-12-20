"""Synthetic identity contract for a four-card refresh after all spacing deadlines."""
from itertools import permutations

from check_due_publication import Anchor, Refresh


ANCHOR = Anchor(71, 3, 5, 4000)
ORIGINAL = (91, 23, 42, 17)
REPLACED = (91, 23, 65, 17)
SCORES = {91: 83, 23: 82, 42: 70, 17: 82, 65: 82}
FIXED = {card: 82 for card in SCORES}
VARIABLE = {91: 83, 23: 81, 42: 82, 17: 82, 65: 82}


def rebuild(cards, targets):
    ordered = sorted((SCORES[c], c) for c in cards if SCORES[c] <= targets[c])
    return tuple(c for _, c in ordered)


def identity(cards):
    if len(cards) != 4 or any(type(c) is not int for c in cards) or len(set(cards)) != 4:
        raise ValueError("invalid candidate set")
    return tuple(sorted(cards))


class Merge:
    """Bind each score and target batch to a trusted full roster before staging."""

    def __init__(self, cards):
        self.ids = identity(cards)
        self.pipe = Refresh(ANCHOR)

    def offer(self, owner, roster, field, rows):
        if identity(roster) != self.ids or field not in ("score", "target"):
            return False
        offset = 0 if field == "score" else 4
        stage = {}
        for card, value in rows:
            if type(card) is not int or card not in self.ids:
                return False
            key = offset + self.ids.index(card)
            if key in stage or key in self.pipe.stage:
                return False
            stage[key] = value
        return bool(stage) and self.pipe.accept(owner, 4000, 4000, stage.items())

    def read(self):
        order = self.pipe.read(5000)
        return None if order is None else tuple(self.ids[k-1] for k in order)


def fragments(cards, field, values):
    rows = tuple((c, values[c]) for c in cards)
    return [(ANCHOR, cards, field, rows[:2]), (ANCHOR, cards, field, rows[2:])]


def valid(cards, targets):
    expected = rebuild(cards, targets)
    cases = 0
    for a in permutations(cards):
        for b in permutations(cards):
            batches = fragments(a, "score", SCORES) + fragments(b, "target", targets)
            for order in permutations(batches):
                pipe = Merge(cards)
                for batch in order:
                    assert pipe.read() is None
                    assert pipe.offer(*batch)
                assert pipe.read() == expected
                assert pipe.pipe.snapshot == tuple(m[c] for m in (SCORES, targets) for c in sorted(cards))
                cases += 1
    return cases


def invalid(cards, other, targets):
    bad = missing = 0
    batches = fragments(cards, "score", SCORES) + fragments(cards, "target", targets)
    for i, (_, _, field, rows) in enumerate(batches):
        pipe = Merge(cards)
        for j, batch in enumerate(batches):
            if j != i:
                assert pipe.offer(*batch)
        assert pipe.read() is None
        missing += 1
        staged = pipe.pipe.stage.copy()
        # Even if the two delayed IDs are shared, their source roster is stale.
        values = SCORES if field == "score" else targets
        old = fragments(other, field, values)[i % 2]
        sibling = batches[i ^ 1]
        corrupt = [
            old,
            (ANCHOR, other, field, rows[::-1]),
            (ANCHOR, cards, field, (rows[0], rows[0])),
            (ANCHOR, cards, field, (rows[0], sibling[-1][0])),
            (ANCHOR, cards, field, (rows[0], (other[2], rows[1][1]))),
        ]
        assert len(set(corrupt)) == len(corrupt)
        for batch in corrupt:
            assert batch != batches[i] and not pipe.offer(*batch)
            assert pipe.read() is None and pipe.pipe.stage == staged
            bad += 1
        assert pipe.offer(*batches[i]) and pipe.read() == rebuild(cards, targets)
        assert not pipe.offer(*old) and pipe.read() == rebuild(cards, targets)
        bad += 1
    return missing, bad


def check():
    if not __debug__:
        raise RuntimeError("Assertions required")
    before, after = (rebuild(r, FIXED) for r in (ORIGINAL, REPLACED))
    assert before == (42, 17, 23) and after == (17, 23, 65)
    assert rebuild(ORIGINAL, VARIABLE) == (42, 17, 91)
    assert rebuild(REPLACED, VARIABLE) == (17, 65, 91)
    # Positional publication would silently attach the old scores to new IDs.
    stale = dict(zip(REPLACED, (SCORES[c] for c in ORIGINAL), strict=True))
    wrong = tuple(sorted((c for c in REPLACED if stale[c] <= FIXED[c]), key=lambda c: (stale[c], c)))
    assert len(wrong) == len(after) and wrong[0] == 65 and wrong[0] != after[0]
    # Two distinct card IDs cannot be replaced by a repeated one.
    duplicate = (*ORIGINAL[:-1], ORIGINAL[0])
    try:
        Merge(duplicate)
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate identity accepted")
    cases = missing = bad = 0
    for cards, other in ((ORIGINAL, REPLACED), (REPLACED, ORIGINAL)):
        for targets in (FIXED, VARIABLE):
            cases += valid(cards, targets)
            absent, rejected = invalid(cards, other, targets)
            missing += absent
            bad += rejected
    assert (cases, missing, bad) == (55296, 16, 96)
    return dict(cases=cases, withheld=missing, rejected=bad, duplicate_rosters=1,
                before=before, after=after)
