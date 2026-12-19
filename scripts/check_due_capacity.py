"""Small source-derived examples of build 126 slot accounting. No app, data or model."""
from dataclasses import dataclass, replace
from itertools import chain


@dataclass(frozen=True)
class Scope:
    name: str
    reviews: tuple
    limit: int
    minimum: int = 0
    parent_remaining: int | None = None
    interday: tuple = ()
    exempt: tuple = ()
    fresh: tuple = ()
    pinned: tuple = ()
    new_first: bool = False


def project(scope, selected, eligible, pulls=()):
    """One selected scope. Remaining slots precede new reservations.

    Reviews arrive in caller order. Exempt repeats are separate. Pulls are
    supplied by the scope's minimum selector, before final display capping.
    All new cards in these cases count toward the review limit.
    """
    if not selected or selected != scope.name:
        raise ValueError("unresolved scope")
    slots = scope.limit
    if scope.parent_remaining is not None:
        slots = min(slots, scope.parent_remaining)
    ids = list(chain(scope.reviews, scope.exempt, scope.interday, scope.fresh))
    if (len(ids) != len(set(ids)) or min(slots, scope.minimum) < 0
            or len(set(scope.pinned)) != len(scope.pinned)
            or not set(scope.pinned) <= set(scope.fresh)):
        raise ValueError("ambiguous slot ownership")
    if (not set(eligible) <= set(scope.reviews) or len(eligible) != len(set(eligible))
            or len(set(pulls)) != len(pulls) or not set(pulls) <= set(scope.reviews) - set(eligible)):
        raise ValueError("invalid review selection")
    uncapped = len(eligible) + len(pulls) + len(scope.exempt)
    learning = min(slots, len(scope.interday))
    slots -= learning
    due = min(slots, len(eligible))
    slots -= due
    if scope.new_first:
        new = min(slots, len(scope.fresh))
        extra = min(slots - new, len(pulls))
    else:
        extra = min(slots, len(pulls))
        new = min(slots - extra, len(scope.fresh))
    if len(scope.pinned) > new:
        raise ValueError("inconsistent reservation")
    available = due + extra + len(scope.exempt)
    reserved = new if scope.new_first else len(scope.pinned)
    remaining = slots - extra - reserved
    unlimited = scope.limit >= 9999 and (scope.parent_remaining is None or scope.parent_remaining >= 9999)
    headroom = None if unlimited else remaining - (new - reserved)
    return available, uncapped, new, learning, headroom, available + headroom if headroom else None


def select(scope, eligible):
    """Fixed order, one configured minimum, no spacing or blocked candidates."""
    extra = max(0, scope.minimum - len(eligible))
    return tuple(i for i in scope.reviews if i not in eligible)[:extra]


def check():
    if not __debug__:
        raise RuntimeError("Capacity comparisons require assertions")
    base = Scope("deck", (1, 2, 3), 3, minimum=2, fresh=(4, 5))
    for priority in (False, True):
        s = replace(base, new_first=priority)
        pulls = select(s, (1,))
        assert project(s, "deck", (1,), pulls) == ((1, 2, 2, 0, 0, None) if priority
                                                  else (2, 2, 1, 0, 0, None))
        for pinned in ((), (4,)):
            wide = replace(s, limit=10, pinned=pinned)
            assert project(wide, "deck", (1,), pulls) == (2, 2, 2, 0, 6, 8)
    # Scope minimums apply independently. Each child pulls one when selected.
    parent = Scope("parent", (1, 2), 3, minimum=1)
    child_pulls = []
    for i in parent.reviews:
        child = Scope(str(i), (i,), 3, minimum=1)
        chosen = select(child, ())
        assert project(child, str(i), (), chosen)[:2] == (1, 1)
        child_pulls.extend(chosen)
    assert project(parent, "parent", (), select(parent, ()))[0] == 1
    assert project(parent, "parent", (), child_pulls)[0] == 2
    for remaining, expected in ((17, 3), (None, 3), (0, 0)):
        s = Scope("child", tuple(range(22)), 9999, minimum=3, parent_remaining=remaining)
        result = project(s, "child", (), select(s, ()))
        assert result[:2] == (expected, 3)
        if remaining is None:
            assert result[4:] == (None, None)
    # One interday learning slot, one charged review and one exempt repeat.
    fixed = Scope("fixed", (1, 2, 3), 2, interday=(4,), exempt=(5,))
    trace = [project(fixed, "fixed", active) for active in ((1,), (2,), (1, 2, 3))]
    assert trace == [(2, 2, 0, 1, 0, None)] * 2 + [(2, 4, 0, 1, 0, None)]
    bad = [(fixed, "other", ()), (replace(fixed, exempt=(1,)), "fixed", ()),
           (fixed, "fixed", (1, 1)), (fixed, "fixed", (1,), (1,)),
           (replace(base, pinned=(4, 4)), "deck", (1,)),
           (replace(base, pinned=(5,)), "deck", (1, 2, 3))]
    for args in bad:
        try:
            project(*args)
        except ValueError:
            continue
        raise AssertionError("invalid scope accepted")
    return trace, len(bad)


if __name__ == "__main__":
    print(check())
