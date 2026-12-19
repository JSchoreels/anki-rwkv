"""Synthetic scheduling contract. No predictions, client or device access."""
from dataclasses import dataclass, replace
from itertools import permutations


@dataclass(frozen=True)
class Anchor:
    answer: int
    generation: int
    deck: int
    answered_ms: int


# Order deliberately disagrees with ID order. Card 1 has a real spacing
# deadline. Card 3 is just above its own target. Cards 2 and 4 tie.
CURRENT = (65, 81, 83, 81, 82, 81, 82, 85)
OLD = (93, 79, 74, 84, 60, 80, 90, 78)


def rank(values, clock):
    eligible = [card for card in range(1, 5)
                if values[card - 1] <= values[card + 3] and (card != 1 or clock >= 5000)]
    return tuple(sorted(eligible, key=lambda card: (values[card - 1], card)))


class Refresh:
    """Collect single-owner fields. Readers see a complete tuple or no decision."""

    def __init__(self, anchor):
        if anchor is None or anchor.answered_ms is None:
            raise ValueError("answer clock required")
        self.anchor = anchor
        self.stage = {}
        self.snapshot = None

    def accept(self, owner, elapsed_origin_ms, show_ms, fields):
        if (owner != self.anchor or elapsed_origin_ms != self.anchor.answered_ms
                or show_ms != self.anchor.answered_ms):
            return False
        updated = self.stage.copy()
        for key, value in fields:
            if key not in range(8) or updated.get(key, value) != value:
                raise ValueError("invalid or conflicting field")
            updated[key] = value
        self.stage = updated
        if len(self.stage) == 8:
            self.snapshot = tuple(self.stage[k] for k in range(8))
        return True

    def read(self, clock):
        if self.snapshot is None:
            return None
        return rank(self.snapshot, clock)


def check():
    if not __debug__:
        raise RuntimeError("Publication checks require assertions")
    anchor = Anchor(71, 3, 5, 4000)
    # Same-ms alternate answer, rollback to the same answer, scope switch,
    # earlier answer timestamp, and drift in each query clock separately.
    stale = (
        (replace(anchor, answer=72), 4000, 4000),
        (replace(anchor, generation=2), 4000, 4000),
        (replace(anchor, deck=6), 4000, 4000),
        (replace(anchor, answered_ms=3000), 3000, 3000),
        (anchor, 5000, 4000),
        (anchor, 4000, 5000),
    )
    for missing in (None, replace(anchor, answered_ms=None)):
        try:
            Refresh(missing)
        except ValueError:
            continue
        raise AssertionError("missing anchor allowed")

    expected = ((4999, (2, 4)), (5000, (1, 2, 4)), (5500, (1, 2, 4)))
    for fields in ([(0, 65), (0, 77)], [(0, 65), (8, 77)]):
        test = Refresh(anchor)
        try:
            test.accept(anchor, 4000, 4000, fields)
        except ValueError:
            assert not test.stage
            continue
        raise AssertionError("invalid packet accepted")
    # Omitting either half of the ownership check can change the first choice.
    assert rank(OLD[:4] + CURRENT[4:], 5000)[0] == 3
    assert rank(CURRENT[:4] + OLD[4:], 5000)[0] == 3
    cases = reads = rejected = 0
    full = 255
    for wrong in stale:
        for mask in range(256):
            actions = (
                ((anchor, 4000, 4000), mask, CURRENT),
                ((anchor, 4000, 4000), full ^ mask, CURRENT),
                (wrong, 15, OLD),
                (wrong, 240, OLD),
            )
            for order in permutations(range(4)):
                cases += 1
                pipe = Refresh(anchor)
                seen = 0
                for event in (None,) + order:
                    if event is not None:
                        owner, bits, values = actions[event]
                        fields = [(k, v) for k, v in enumerate(values) if bits & (1 << k)]
                        accepted = pipe.accept(*owner, fields)
                        assert accepted == (event < 2)
                        if accepted:
                            seen |= bits
                        else:
                            rejected += 1
                    assert pipe.snapshot == (CURRENT if seen == full else None)
                    for clock, queue in expected:
                        assert pipe.read(clock) == (queue if seen == full else None)
                        reads += 1
                assert seen == full
    return dict(cases=cases, reads=reads, rejected=rejected)


if __name__ == "__main__":
    print(check())
