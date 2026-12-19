"""Test roster binding on invented sparse histories without model or dataset access."""
from random import Random

from check_session_auc import paired
from check_session_contrasts import paired_intervals, paired_losses
from check_session_evidence import reject, require
from check_session_roster import historical_order
from session_order import bind


def check():
    roster = historical_order([9, 4, 3], {3: 7, 4: 7, 9: 2}, {5})
    require(roster == [9, 3, 4])
    arms = ("none", "history", "gap", "both")
    keys = [(9, 1, "live", 1), (9, 2, "live", 3), (3, 2, "live", 4),
            (4, 1, "live", 1), (4, 3, "live", 2), (4, 7, "live", 3)]
    cells = {arm: [(*key, (key[0]+j)/16) for key in keys] for j, arm in enumerate(arms)}
    ids, bound = bind(roster, cells)
    table = paired_losses(bound, arms)
    for arm in arms:
        require([(ids[p], *row) for p, *row in bound[arm]] == cells[arm])
    # Draw independently from the original history IDs and the mapped positions.
    a, b = Random(53), Random(53)
    expected = []
    for _ in range(2000):
        users = [a.choice([9, 3, 4]) for _ in ids]
        draw = [b.randrange(len(ids)) for _ in ids]
        require(users == [ids[i] for i in draw])
        for j, arm in enumerate(arms):
            require([table[arm][i] for i in draw] == [(user+j)/16 for user in users])
        expected.append(300 / sum(users))
    expected.sort()
    measured = paired_intervals(bound, arms, 2000, 53, {"history_pct": .975})
    require(all(abs(a-b) < 1e-12 for a, b in zip(measured["history_pct"][1], (expected[24], expected[1974]))))
    for endpoint in ("live", "boundary"):
        scores = {a: [(u, r, endpoint, g, p) for u, r, _, g, p in cells[a]] for a in arms[:2]}
        ids, rows = bind(roster, scores)
        delta, used, dropped = paired(rows["none"], rows["history"], endpoint)
        require(delta == 0 and {ids[i] for i in used} == {9, 4} and {ids[i] for i in dropped} == {3})
    for invalid in (sorted(ids), ids[:-1], (*ids, 7), (*ids, 4), ()):
        reject(bind, invalid, cells)
    orig = cells["both"]
    for invalid in (sorted(orig), orig[:-1], orig[2:], orig + orig[:1], orig[:1] + orig,
                    [(9, 1, "boundary", 1, .5), *orig[1:]], [(9, 1, "live", 4, .5), *orig[1:]]):
        reject(bind, roster, {**cells, "both": invalid})
    print("Four matched cells, 2000 paired draws, both AUC endpoints, 12 faults rejected.")


if __name__ == "__main__":
    check()
