"""Join synthetic idle pools to a recorded boundary score without using future membership."""
from copy import deepcopy
from dataclasses import astuple
from itertools import product

from check_session_coverage import coverage, packet
from check_session_endpoints import Review, pool
from check_session_evidence import digest, reject, require
from check_session_guards import Entry
from check_session_pool import GRID, fixture, pins
from check_session_score_pins import HISTORIES, MODES, route
from check_session_score_report import ARMS, PAIRS
from session_pool import compare, TARGETS
from session_rank_stream import reduce_block
from session_recall import f32


def freeze(uid, rows, keys, mode):
    owners = pool(rows)
    identity = digest([uid, [astuple(r) for r in rows], sorted(owners.items())])
    entries = [Entry(c, "review", None, None) for c in sorted(owners, reverse=True)]
    roles = {a: (k, mode, route(k, mode)[0]) for a, k in zip(ARMS, keys, strict=True)}

    def value(arm, ms, card):
        serial = 4 * PAIRS.index(keys) + 2 * MODES.index(mode) + ARMS.index(arm)
        if card == 7:
            return .5 if ms == 200 else (64 - serial) / 64
        if card == 8:
            return (48 - serial) / 64
        if ms == 200 and card == 1:
            return 1.
        if card == 2:
            return .8125
        if card == 3:
            return .84375
        if ms >= 500 and card == 12:
            return .25
        return (12 + ARMS.index(arm) + 2 * MODES.index(mode) +
                4 * PAIRS.index(keys) + HISTORIES.index(uid)) / 32

    args, blocks = fixture(uid, identity, entries, value)
    return dict(roles=roles, owners=owners, args=args, blocks=blocks)


def seal(case):
    uid, prefix, entries, grid, trust = case["args"]
    return dict(history=uid, prefix=prefix, roster=trust, grid=digest(grid),
                roles=digest(case["roles"]), owners=digest(sorted(case["owners"].items())),
                frames=pins(case["blocks"]))


def verify(case, trusted):
    require(seal(case) == trusted)
    require(set(e.card for e in case["args"][2]) == case["owners"].keys())
    return compare(*case["args"], case["blocks"], trusted["frames"])


def boundary(uid, prefix, q, grade, role, mode):
    # Independently supplied event-side probabilities. The observation
    # marked overlap is ineligible for a query but still updated card 7.
    # Event values are independent of the queue builder. Every role and
    # format has a distinguishable raw prediction for each recorded card.
    code = {
        "SM238-NONE": {"reference": 64, "lowrank": 62},
        "SM238-HISTORY": {"reference": 63, "lowrank": 61},
        "SM239-NONE": {"reference": 60, "lowrank": 58},
        "SM239-HISTORY": {"reference": 59, "lowrank": 57},
    }[role][mode]
    arm = role.split("-")[1].lower()
    source, counts, _, _ = coverage([(uid, prefix + [q], [3]*len(prefix) + [grade])])
    rows = []
    for e, card, previous, sub, why in source[uid]:
        prob = None
        if why == "paired":
            p = {7: code, 8: code - 16}[card] / 64
            prob = [1-p, p, f32(min(1-1e-5, p))]
        rows.append([uid, e.review, card, previous, e.grade, sub, why, [.5, .5, .5], prob])
    if counts["boundary"]:
        require(counts["boundary"] == 1)
        result = reduce_block(uid, source[uid], arm, *packet(arm, rows))
        require(result["boundary"][0] == 1)
    return rows[-1]


def link(case, expected, arm, stamp, record):
    uid, i, card, prev, _, _, why, _, estimate = record
    require(stamp == (case["roles"][arm], uid, expected["prefix"], "boundary", 0))
    require(uid == expected["history"] and i == 15 and why == "paired")
    require(case["owners"].get(card) == prev and prev is not None)
    ms, rows = case["blocks"][arm][-1][0]
    require(ms == 0 and estimate is not None and dict(rows)[card] == estimate[1])
    return card, prev, estimate[1]


def ranks(a, b):
    n = min(len(a), len(b))
    return dict(comparable=n, top_changed=a[0] != b[0] if n else None,
                overlap10=sum(i in b[:10] for i in a[:10]) if n >= 10 else None)


def transitions(frames, target, fixed):
    orders = []
    for _, rows in frames:
        scores = frames[0][1] if fixed else rows
        orders.append([card for p, card in sorted((p, card) for card, p in scores) if p <= target])
    seen, changes = set(), []
    for i, (a, b) in enumerate(zip(orders[:-1], orders[1:], strict=True), 1):
        left = [c for c in a if c not in b]
        entered = [c for c in b if c not in a]
        changes.append(dict(ms=GRID[i], count=len(b), added=len(entered), removed=len(left),
                            reopened=not a and bool(b), reset=GRID[i] == 1800000,
                            flat_swap=len(entered) == len(left) > 0,
                            reversals=sum(c in seen for c in left + entered),
                            eligible=ranks(a, b),
                            common=ranks([c for c in a if c in b], [c for c in b if c in a])))
        seen.update(left + entered)
    sizes = list(map(len, orders))
    return dict(initial=sizes[0], span=max(sizes)-min(sizes), steps=changes)


def check():
    require(TARGETS == (.82, .80, .85) and len(GRID) == 19)
    paired = excluded = steps = faults = 0
    for uid, keys, mode in product(HISTORIES, PAIRS, MODES):
        prefix = [Review(i, 100*i, 20) for i in range(1, 14)] + [Review(7, 1400, 101)]
        case = freeze(uid, prefix, keys, mode)
        trusted = seal(case)
        report = verify(case, trusted)
        require(case["owners"] == {**{i: i for i in range(1, 14)}, 7: 14})
        for arm in ARMS:
            frames = case["blocks"][arm][-1]
            for t, policy in product(TARGETS, ("moving", "fixed")):
                ref = transitions(frames, t, policy == "fixed")
                require(report[arm][t][policy] == ref)
                steps += len(ref["steps"])
            stamp = (case["roles"][arm], uid, trusted["prefix"], "boundary", 0)
            for card, duration, why, grade in (
                    (7, 25, "paired", 1), (8, 100, "paired", 3),
                    (44, 25, "new", 3), (7, 101, "overlap", 1)):
                stream = prefix + [Review(card, 1500, duration), Review(91, 1600, 20)]
                require(seal(freeze(uid, stream[:14], keys, mode)) == trusted)
                record = boundary(uid, stream[:14], stream[14], grade, keys[ARMS.index(arm)], mode)
                require(record[6] == why)
                if why == "paired":
                    require(link(case, trusted, arm, stamp, record)[:2] ==
                            ((7, 14) if card == 7 else (8, 8)))
                    paired += 1
                else:
                    require(record[-1] is None)
                    reject(link, case, trusted, arm, stamp, record)
                    excluded += 1

        # Even with a fresh frame hash and unchanged counts the recorded
        # raw prediction must veto a zero-time swap. Test both barriers.
        arm = "history"
        q = Review(7, 1500, 25)
        row = boundary(uid, prefix, q, 1, keys[1], mode)
        stamp = (case["roles"][arm], uid, trusted["prefix"], "boundary", 0)
        for role, policy in ((keys[0], mode), (keys[1], MODES[1-MODES.index(mode)]),
                             (PAIRS[1-PAIRS.index(keys)][1], mode)):
            swapped = boundary(uid, prefix, q, 1, role, policy)
            require(swapped[:-1] == row[:-1] and swapped[-1] != row[-1])
            reject(link, case, trusted, arm, stamp, swapped)
        changed = deepcopy(case)
        rows = changed["blocks"][arm][-1][0][1]
        a, b = [next(x for x in rows if x[0] == c) for c in (7, 8)]
        a[1], b[1] = b[1], a[1]
        reject(verify, changed, trusted)
        repinned = seal(changed)
        other = verify(changed, repinned)
        for t in TARGETS:
            require(report[arm][t]["moving"]["initial"] == other[arm][t]["moving"]["initial"])
        reject(link, changed, repinned, arm, stamp, row)
        for idx, bad in ((0, 42), (1, 14), (2, 8), (3, 7)):
            altered = row.copy()
            altered[idx] = bad
            reject(link, case, trusted, arm, stamp, altered)
        for idx, bad in ((0, case["roles"]["none"]), (0, (keys[1], "wrong", "wrong")),
                         (2, "wrong"), (3, "live"), (4, 200)):
            altered = list(stamp)
            altered[idx] = bad
            reject(link, case, trusted, arm, tuple(altered), row)
        reject(verify, freeze(uid, prefix + [Review(44, 1500, 10)], keys, mode), trusted)
        faults += 15
    return dict(cases=8, paired=paired, excluded=excluded, steps=steps, rejected=faults, verdict=None)
