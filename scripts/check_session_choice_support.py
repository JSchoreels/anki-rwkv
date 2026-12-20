"""What can one recorded next answer identify about two frozen next-card choices?"""
from collections import Counter
from itertools import product

from check_session_evidence import digest, require


def freeze(decisions):
    """Bind the complete ordered roster before joining any answer."""
    require(isinstance(decisions, tuple) and decisions)
    seen = set()
    for user, prefix, pool, control, history in decisions:
        require(all(type(v) is int and v > 0 for v in (user, prefix)))
        require((user, prefix) not in seen)
        seen.add((user, prefix))
        require(isinstance(pool, tuple) and all(type(i) is int and i > 0 for i in pool))
        require(len(set(pool)) == len(pool))
        for choice in (control, history):
            require(choice is None or (type(choice) is int and choice in pool))
    return digest(decisions)


def bounds(decisions, frozen, observations):
    """History minus control forgotten indicators. Each shared choice cancels."""
    require(freeze(decisions) == frozen)
    counts = Counter()
    low = high = n = 0
    for decision, outcome in zip(decisions, observations, strict=True):
        user, prefix, pool, a, b = decision
        owner, position, card, grade = outcome
        require(all(type(v) is int for v in outcome))
        require((owner, position) == (user, prefix + 1))
        require(card in pool and grade in range(1, 5))
        if a is None or b is None:
            counts["both_skip" if a == b else "control_skip" if a is None else "history_skip"] += 1
            continue
        n += 1
        if a == b:
            counts["same_seen" if card == a else "same_unseen"] += 1
            continue
        forgotten = int(grade == 1)
        if card == a:
            counts["control_only"] += 1
            low -= forgotten
            high += 1 - forgotten
        elif card == b:
            counts["history_only"] += 1
            low += forgotten - 1
            high += forgotten
        else:
            counts["neither"] += 1
            low -= 1
            high += 1
    return dict(counts=dict(counts), paired=n, totals=[low, high] if n else None)


def exhaustive(decisions, observations):
    # One unknown per distinct (user, prefix, card), even for an unseen agreement.
    known = {(u, pos - 1, card): int(grade == 1) for u, pos, card, grade in observations}
    pairs = [((u, t, a), (u, t, b)) for u, t, _, a, b in decisions if None not in (a, b)]
    unknown = sorted({key for pair in pairs for key in pair} - known.keys())
    totals = []
    for assignment in product((0, 1), repeat=len(unknown)):
        values = {**known, **dict(zip(unknown, assignment, strict=True))}
        totals.append(sum(values[b] - values[a] for a, b in pairs))
    return len(totals), [min(totals), max(totals)] if pairs else None


def check():
    if not __debug__:
        raise RuntimeError("Assertions required")
    # Two histories, repeated positions across histories and repeated cards.
    pool = (9, 3, 5)
    arms = ((3, 3), (9, 9), (3, 5), (3, 5), (3, 5), (3, 5),
            (None, 3), (3, None), (None, None))
    roster = tuple((8 - i % 2, 10 + i // 2, pool, a, b) for i, (a, b) in enumerate(arms))
    pin = freeze(roster)
    observed = ((3, 4), (5, 1), (3, 1), (3, 2), (5, 1), (9, 3), (5, 3), (9, 1), (3, 1))
    rows = tuple((u, t + 1, *obs) for (u, t, *_), obs in zip(roster, observed, strict=True))
    result = bounds(roster, pin, rows)
    assert result["counts"] == dict(same_seen=1, same_unseen=1, control_only=2, history_only=1,
                                    neither=1, control_skip=1, history_skip=1, both_skip=1)
    assert result["paired"] == 6 and result["totals"] == [-2, 3]
    assert exhaustive(roster, rows) == (64, result["totals"])
    assert bounds(roster[6:], freeze(roster[6:]), rows[6:])["totals"] is None
    reverse = tuple((u, t, cards, b, a) for u, t, cards, a, b in roster)
    assert bounds(reverse, freeze(reverse), rows)["totals"] == [-3, 2]
    # Check every possible binary pattern, including both grades of a seen history choice.
    for grades in product((1, 3), repeat=6):
        altered = tuple((*row[:3], g) for row, g in zip(rows[:6], grades, strict=True)) + rows[6:]
        assert exhaustive(roster, altered) == (64, bounds(roster, pin, altered)["totals"])

    bad_rows = (rows[:-1], rows + rows[:1], (rows[0],) + rows[0:1] + rows[2:],
                ((8, 12, 3, 4),) + rows[1:], ((7, 11, 3, 4),) + rows[1:],
                ((8, 11, 7, 4),) + rows[1:], ((8, 11, 3, True),) + rows[1:])
    bad_rosters = (reverse, roster[:1] + roster[:1] + roster[2:],
                   ((8, 10, pool, 2, 3),) + roster[1:],
                   ((8, 10, (3, 3), 3, 3),) + roster[1:])
    rejected = 0
    for plan, actual in ([(roster, r) for r in bad_rows] + [(p, rows) for p in bad_rosters]):
        try:
            bounds(plan, pin, actual)
        except ValueError:
            rejected += 1
        else:
            raise RuntimeError("missed evidence fault")
    return dict(result, assignments=64, patterns=64, rejected=rejected, verdict=None)


if __name__ == "__main__":
    print(check())
