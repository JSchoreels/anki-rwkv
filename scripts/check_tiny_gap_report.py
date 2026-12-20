"""Paired Tiny session contrasts on invented evidence only. No scoring."""
from copy import deepcopy
from itertools import groupby, product
from math import isclose, isfinite
from statistics import fmean

from check_session_contrasts import contrasts, limits
from check_session_evidence import require


MASKS = {"none": (22, 24, 25, 26, 27, 28, 29), "history": (22, 24, 25, 26, 27),
         "gap": (22, 25, 26, 27, 28, 29), "both": (22, 25, 26, 27)}
CLOCKS = ("live", "boundary")
CODEC = (8, 127, 8, "fp16", "2.16.4")
NAMES = ("history_pct", "gap_without_history", "gap_with_history",
         "history_with_gap", "history_without_gap", "interaction")


def reduce_cells(cells, reference):
    """Use one independent roster and the same history draws for both clocks."""
    require(set(cells) == set(product(CLOCKS, MASKS)))
    require(reference and reference == sorted(reference))
    require(len({(h, j) for h, j, _ in reference}) == len(reference))
    require(all(g in (1, 2, 3, 4) for _, _, g in reference))
    tables = {clock: {} for clock in CLOCKS}
    for (clock, arm), (meta, rows) in cells.items():
        expected = ("SM239-" + arm.upper(), 185825, 98, MASKS[arm], CODEC, CODEC, clock)
        require(meta == expected)
        require([r[:3] for r in rows] == reference)
        require(all(len(r) == 4 and isfinite(r[3]) and r[3] >= 0 for r in rows))
        tables[clock][arm] = [fmean(r[3] for r in group)
                              for _, group in groupby(rows, key=lambda x: x[0])]
    return tables


def check():
    # The four histories have unequal event counts. Each has one vote.
    roster = [(h, j, 1 + (h + j) % 4) for h in range(4) for j in range(h + 1)]
    cells = {}
    for clock, sign in zip(CLOCKS, (1, -1)):
        for arm, mask in MASKS.items():
            meta = ("SM239-" + arm.upper(), 185825, 98, mask, CODEC, CODEC, clock)
            rows = []
            for h, j, grade in roster:
                value = 12 + h
                if arm in ("history", "both"):
                    value += sign * (h - 2)
                if arm in ("gap", "both"):
                    value += sign * (1 + h)
                if arm == "both":
                    value += sign * (h == 2)
                rows.append((h, j, grade, value / 32))
            cells[clock, arm] = meta, rows

    tables = reduce_cells(cells, roster)
    samples = {(c, name): [] for c in CLOCKS for name in NAMES}
    for draw in product(range(4), repeat=4):
        total = sum(draw)
        cross = draw.count(2)
        for clock, sign in zip(CLOCKS, (1, -1)):
            effects = contrasts(tables[clock], draw)
            # Direct integer sums independent of the four-cell reduction.
            expected = (100 * (total - 8) / (48 + total), (4 + total) / 128,
                        (4 + total + cross) / 128, (total - 8 + cross) / 128,
                        (total - 8) / 128, cross / 128)
            for name, value in zip(NAMES, expected):
                require(isclose(effects[name], sign * value, abs_tol=1e-14))
                samples[clock, name].append(effects[name])
    for (clock, name), values in samples.items():
        primary = clock == "live" and name == "history_pct"
        lo, hi = (3, 252) if primary else (6, 249)
        ordered = sorted(values)
        require(limits(values, .975 if primary else .95) == (ordered[lo], ordered[hi]))
    require(contrasts(tables["live"], range(4))["history_pct"] < 0)
    require(contrasts(tables["boundary"], range(4))["history_pct"] > 0)

    rejected = 0

    def reject(altered):
        nonlocal rejected
        try:
            reduce_cells(altered, roster)
        except ValueError:
            rejected += 1
        else:
            raise AssertionError("Invalid pairing accepted")

    for key, (meta, rows) in cells.items():
        reject({k: v for k, v in cells.items() if k != key})
        for i, replacement in enumerate(("SM238-BOTH", 332279, 97, (22,),
                                         (6, 31, 8, "fp16", "2.16.4"),
                                         (8, 127, 8, "fp32", "2.16.4"),
                                         "boundary" if key[0] == "live" else "live")):
            reject({**cells, key: (meta[:i] + (replacement,) + meta[i + 1:], rows)})
        for bad in (rows[::-1], rows[:-1], [rows[1], *rows[1:]],
                    [(*rows[0][:2], 4, rows[0][3]), *rows[1:]],
                    [(*rows[0][:3], float("nan")), *rows[1:]]):
            reject({**cells, key: (meta, bad)})
    # A common omission across all eight cells still fails against the roster.
    missing = deepcopy(cells)
    for _, rows in missing.values():
        rows.pop()
    reject(missing)
    return dict(cells=len(cells), histories=4, draws=256, effects=len(samples), rejected=rejected)
