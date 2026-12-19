"""Synthetic paired idle traces, without model inference or real scheduler calls."""
from copy import deepcopy

from check_session_evidence import digest, rank_change, reject, require
from check_session_guards import Entry
from session_pool import compare, roster_pin, TARGETS

GRID = [0, 200, 500, 1000, 2000, 2500, 3000, 5000, 10000, 30000, 60000,
        89999, 90000, 120000, 300000, 600000, 1799999, 1800000, 1800001]


def fixture(history, prefix, entries, values):
    pin = roster_pin(history, prefix, entries, GRID)
    packets = {}
    for arm in ("none", "history"):
        frames = [[ms, [[e.card, values(arm, ms, e.card)] for e in entries]] for ms in GRID]
        packets[arm] = [arm, history, prefix, pin, frames]
    return (history, prefix, entries, GRID, pin), packets


def pins(packets):
    return {arm: digest(body) for arm, body in packets.items()}


def check():
    entries = [Entry(c, "review", None, None) for c in reversed(range(13))]

    def values(arm, ms, c):
        base = .8 if c < 12 else 1.
        if arm == "none":
            return base
        if ms == 200:
            return {0: 1., 12: 0.}.get(c, base)
        if ms == 500:
            return 0. if c == 11 else base
        if 1000 <= ms < 5000:
            return 1.
        if ms >= 1800000 and c == 12:
            return .82
        return base

    args, packets = fixture(9, 31, entries, values)
    trusted = pins(packets)
    result = compare(*args, packets, trusted)
    for arm in packets:
        frames = [dict(rows) for _, rows in packets[arm][-1]]
        for target in TARGETS:
            policies = result[arm][target]
            require(policies["fixed"]["span"] == 0)
            for k in ("moving", "fixed"):
                require(policies[k] == policies[k+"_guards"])
            steps = policies["moving"]["steps"]
            require(sum(r["reset"] for r in steps) == 1 and steps[-2]["reset"])
            for i, row in enumerate(steps):
                ref = rank_change(frames[i], frames[i+1], target, row["ms"])
                require((len(ref["added"]), len(ref["removed"]), ref["reopened"]) ==
                        (row["added"], row["removed"], row["reopened"]))
                for key in ("eligible", "common"):
                    require(ref[key] == (row[key]["top_changed"], row[key]["overlap10"]))
            if arm == "history":
                require(steps[0]["flat_swap"] and steps[0]["common"]["top_changed"] is False)
                require(steps[0]["eligible"]["overlap10"] == 9)
                require(steps[1]["reversals"] == 2 and steps[1]["common"]["top_changed"])
                require(steps[2]["common"]["top_changed"] is None)
                require([s["ms"] for s in steps if s["reopened"]] == [5000])
                require(steps[-2]["added"] == int(target >= .82))

    def invalid(change, repin=True):
        changed = deepcopy(packets)
        change(changed["history"])
        reject(compare, *args, changed, pins(changed) if repin else trusted)

    invalid(lambda x: x.__setitem__(0, "none"))
    invalid(lambda x: x.__setitem__(1, 3))
    invalid(lambda x: x.__setitem__(2, 32))
    invalid(lambda x: x.__setitem__(3, "other"))
    invalid(lambda x: x[-1].pop())
    invalid(lambda x: x[-1].append(x[-1][-1]))
    invalid(lambda x: x[-1][1].__setitem__(0, 0))
    invalid(lambda x: x[-1][0][1].pop())
    invalid(lambda x: x[-1][0][1].append([88, .2]))
    invalid(lambda x: x[-1][1][1][0].__setitem__(0, 11))
    invalid(lambda x: x[-1][0][1][0].__setitem__(1, -.1))
    invalid(lambda x: x[-1][0][1][0].__setitem__(1, .3), repin=False)

    # A clock gate reopens an empty pool even if recall and order stay fixed.
    guards = [Entry(4, "intra", 0, 3), Entry(5, "intra", None, None, 120)]
    inputs, timers = fixture(3, 42, guards, lambda *_: .4)
    for arm in compare(*inputs, timers, pins(timers)).values():
        for policy in arm.values():
            trace = policy["fixed_guards"]
            require(trace == policy["moving_guards"] and trace["initial"] == 0)
            require([r["ms"] for r in trace["steps"] if r["added"]] == [90000, 120000])
            require([r["ms"] for r in trace["steps"] if r["reopened"]] == [90000])
            require(all(r["common"]["overlap10"] is None for r in trace["steps"]))
            require(policy["fixed"]["span"] == 0)

    # Exercise the same reducer on a wider synthetic pool. A prefix is never extended in place.
    wide = [Entry(i, "review", None, None) for i in range(4096)]
    inputs, broad = fixture(4, 5300, wide, lambda arm, ms, i: ((i+(ms//100 if arm=="history" else 0))%100)/100)
    output = compare(*inputs, broad, pins(broad))
    for target in TARGETS:
        require(output["none"][target]["moving"] == output["history"][target]["fixed"])
        require(any(s["added"] for s in output["history"][target]["moving"]["steps"]))
    moving = result["history"][.82]["moving"]["steps"]
    return dict(histories=3, clocks=len(GRID), targets=len(TARGETS), arms=len(output), policies=len(policy),
                faults=12, timer_reopen_ms=next(s["ms"] for s in trace["steps"] if s["reopened"]),
                score_reopen_ms=next(s["ms"] for s in moving if s["reopened"]), wide=len(wide),
                swap=moving[0], reversal=moving[1], reset=moving[-2])
