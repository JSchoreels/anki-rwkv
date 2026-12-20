"""Synthetic evidence needed to report a preserved queue in build 126.

A proposed reporting rule. No callbacks run here. In particular a head witness
is an independent read, never the empty card list in the counts response.
"""
from dataclasses import dataclass, replace
from itertools import product


@dataclass(frozen=True)
class Evidence:
    stamp: tuple[int, int, str]
    requested: int
    installed: bool
    route: str
    counts: tuple[tuple, int] | None
    front: tuple[tuple, int] | None


CURRENT = (9, 201, "active")
OLD = (8, 201, "active")
CARD = 17


def report(evidence, current, shown):
    """Report only independently supported fields for this preserved card."""
    if not evidence.installed or evidence.stamp != current:
        return "refresh", None, None
    if evidence.requested != shown or evidence.route != "preserved":
        return "rebuild", None, None
    count = head = None
    if evidence.counts and evidence.counts[0] == current:
        count = evidence.counts[1]
    if evidence.front == (current, shown):
        head = shown
    if evidence.front and evidence.front[0] == current and head is None:
        # A conflicting current observation invalidates the preservation claim.
        return "rebuild", None, None
    return ("complete" if None not in (count, head) else "verify"), count, head


def reservation(card, caller):
    # One deck. A suspended card can enter as new only with the opt-in
    # learnable pool. Assume sufficient slots and independent notes.
    if card == "moved":
        return "ignored"
    if card in {"deleted", "buried", "suspended"}:
        return "ordinary" if caller == "lazy" else "failed"
    assert card in {"review", "suspended_as_new"}
    return "preserved"


def check():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    stamps = [CURRENT, OLD, (9, 200, "active"), (9, 201, "other")]
    cards = ["review", "suspended_as_new", "moved", "deleted", "buried", "suspended"]
    routes = {
        "refresh": ["preserved"] * 2 + ["ignored"] + ["failed"] * 3,
        "undo": ["preserved"] * 2 + ["ignored"] + ["failed"] * 3,
        "lazy": ["preserved"] * 2 + ["ignored"] + ["ordinary"] * 3,
    }
    counts = [None, (OLD, 3), (CURRENT, 3)]
    fronts = [None, (OLD, CARD), (CURRENT, CARD + 1), (CURRENT, CARD)]
    cases = complete = count_only = head_only = conflicts = 0
    for caller, i, j, shown, c, h in product(
        routes, range(len(cards)), range(4), [CARD, CARD + 1], range(3), range(4)
    ):
        route = reservation(cards[i], caller)
        assert route == routes[caller][i]
        # Include misleading receipts even when the reservation failed.
        event = Evidence(stamps[j], CARD, True, route, counts[c], fronts[h])
        result = report(event, CURRENT, shown)
        # Oracle over fixture indices, independent of receipt decoding.
        if j:
            expected = ("refresh", None, None)
        elif i >= 2 or shown != CARD or h == 2:
            expected = ("rebuild", None, None)
        else:
            expected = ("complete" if c == 2 and h == 3 else "verify",
                        3 if c == 2 else None, CARD if h == 3 else None)
        assert result == expected, (caller, cards[i], event, result, expected)
        assert report(replace(event, installed=False), CURRENT, shown) == (
            "refresh", None, None
        )
        cases += 1
        complete += result[0] == "complete"
        count_only += result[1] is not None and result[2] is None
        head_only += result[2] is not None and result[1] is None
        conflicts += j == 0 and i < 2 and shown == CARD and h == 2
    return dict(cases=cases, failed_installs=cases, complete=complete,
                count_only=count_only, head_only=head_only, conflicts=conflicts)


if __name__ == "__main__":
    print(check())
