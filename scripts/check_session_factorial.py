"""Synthetic four-cell test. No files, trained weights or real histories."""
from dataclasses import replace
from math import log, log1p

from check_session_contrasts import paired_intervals, paired_losses
from check_session_evidence import digest, reject, require
from session_export import Event
from session_factorial import ROLES, collect, source_key
from session_order import bind
from session_recall import f32

ROSTER = ((91, 9), (3, 17), (56, 32769))
OPTIONS = (2000, 41, {"history_pct": .975, "interaction": .95,
                      "gap_without_history": .95, "gap_with_history": .95,
                      "history_without_gap": .95, "history_with_gap": .95})


def source(h, n):
    return [Event(h, i, 1 + i % 4, i % 5 != 0, i % 7 != 0) for i in range(1, n + 1)]


def packet(role, h, n):
    events = source(h, n)
    rows = []
    for e in events:
        if e.instant:
            again = ((h + e.review + ROLES.index(role)) % 17) / 16
            p = f32(min(1 - 1e-5, max(1e-5, 1 - again)))
            rows.append((h, e.review, "live", e.grade, again, p))
    return role, source_key(events), rows


def stream(role):
    for h, n in ROSTER:
        yield packet(role, h, n)


def check():
    manifest = [(h, source_key(source(h, n)), {r: digest(packet(r, h, n)) for r in ROLES})
                for h, n in ROSTER]
    counts, means, result = collect(manifest, (source(*x) for x in ROSTER),
                                    {r: stream(r) for r in reversed(ROLES)}, *OPTIONS)
    # Full-table oracle separately selects eligible ordinals and maps the unsorted IDs.
    full = {r: [] for r in ROLES}
    for r in ROLES:
        for _, _, rows in stream(r):
            for h, i, clock, grade, _, p in rows:
                if i % 7:
                    loss = -log1p(-p) if grade == 1 else -log(p)
                    full[r].append((h, i, clock, grade, loss))
    _, oracle = bind([x[0] for x in ROSTER], full)
    require(means == paired_losses(oracle, ROLES))
    require(result == paired_intervals(oracle, ROLES, *OPTIONS))
    require(result["interaction"][0] != 0 and result["history_pct"][0] != 0)

    small = [source(*x) for x in ROSTER[:2]]
    cells = {r: [packet(r, *x) for x in ROSTER[:2]] for r in ROLES}
    pins = manifest[:2]
    bad = [({}, small), ({**cells, "both": cells["gap"]}, small),
           ({**cells, "both": cells["both"][:-1]}, small),
           ({**cells, "both": cells["both"] * 2}, small),
           ({**cells, "both": cells["both"][::-1]}, small),
           (cells, small[::-1]), (cells, small[:-1]), (cells, small * 2)]
    for changed, sources in bad:
        reject(collect, pins, sources, changed, *OPTIONS)
    reject(collect, pins[:1] * 2, small[:1] * 2, {r: cells[r][:1] * 2 for r in ROLES}, *OPTIONS)
    h, mask, original = pins[0]
    _, _, rows = cells["both"][0]
    first = rows[0]

    def invalid(name="both", key=mask, records=rows, repin=True):
        altered = name, key, records
        order = {**original, "both": digest(altered)} if repin else original
        reject(collect, [(h, mask, order), pins[1]], small,
               {**cells, "both": [altered, cells["both"][1]]}, *OPTIONS)

    invalid(name="history")
    invalid(key=source_key([replace(small[0][0], benchmark=False), *small[0][1:]]))
    invalid(records=cells["gap"][0][2], repin=False)
    for altered in (rows[1:], rows[::-1], rows + rows[-1:], [first, *rows]):
        invalid(records=altered)
    for field, value in ((0, 3), (1, 5), (2, "boundary"), (3, 1), (4, .11), (5, .5)):
        invalid(records=[(*first[:field], value, *first[field+1:]), *rows[1:]])
    empty = [replace(e, benchmark=False) for e in small[0]]
    key = source_key(empty)
    blank = {r: [(r, key, cells[r][0][2])] for r in ROLES}
    reject(collect, [(h, key, {r: digest(v[0]) for r, v in blank.items()})],
           [empty], blank, *OPTIONS)
    return dict(counts=counts, cells=len(means), contrasts=len(result), draws=OPTIONS[0],
                faults=len(bad) + 1 + 3 + 4 + 6 + 1)
