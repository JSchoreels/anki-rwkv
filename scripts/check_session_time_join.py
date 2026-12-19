"""Test the historical clock join on invented tables. Never read an export."""
import ast
from itertools import permutations
from pathlib import Path
import subprocess
from unittest.mock import patch

REV = "5bacb65424d4a5b2c7995c5e2138ad1836fb797c"


def clock_reader():
    import numpy as np

    code = subprocess.check_output(["git", "show", f"{REV}:rwkv/extra_inputs.py"],
                                   cwd=Path(__file__).resolve().parents[1])
    node, = [f for f in ast.parse(code).body if isinstance(f, ast.FunctionDef) and f.name == "_time_frame"]
    # Supply a fixed synthetic root even if the operator has a real data path configured.
    env = dict(np=np, Path=Path, TIME_ENV="unused", os=type("Fake", (), {"environ": {}}))
    exec(compile(ast.Module(body=[node], type_ignores=[]), "<clock>", "exec"), env)
    return env["_time_frame"]


def check():
    import pandas as pd

    if not __debug__:
        raise RuntimeError("Assertions required")
    reader = clock_reader()
    ids = (2, 9, 31, 98)
    full = pd.DataFrame(dict(card_id=[71, 72, 73, 71], rating=[3, 3, 3, 3],
                             duration=[900]*4, review_time=[10000, 13700, 15900, 17500],
                             original_event=[11, 12, 13, 14]), index=ids)
    base = full.drop(columns="review_time")

    def historical(other):
        frames = iter([base, other])

        def read(path, columns):
            return next(frames)[columns].copy()

        with patch.object(pd, "read_parquet", read):
            times, durations = reader("synthetic/main", 1)
        assert durations.tolist() == [900]*4
        return times.tolist()

    def aligned(other):
        # A source event ID is independent of the DataFrame index. Card ID alone can repeat.
        keys = ["original_event", "card_id", "rating", "duration"]
        return (other.index.is_unique and len(other) == len(base)
                and all(k in other for k in keys)
                and other.original_event.is_unique
                and other.reindex(base.index)[keys].equals(base[keys]))

    safe = reassigned = same_cards = 0
    for assignment in permutations(ids):
        timed = full.copy()
        timed.index = list(assignment)
        for order in permutations(ids):
            other = timed.loc[list(order)]
            times = historical(other)
            correct = assignment == ids
            assert (times == full.review_time.tolist()) == correct
            assert aligned(other) == correct
            if correct:
                safe += 1
            else:
                reassigned += 1
                same_cards += int(other.reindex(base.index).card_id.equals(base.card_id))

    failures = [full.iloc[:-1], full.set_axis([2, 9, 31, 31]), full.set_axis([2, 9, 31, 100]),
                full.assign(rating=1), full.assign(duration=901)]
    for other in failures:
        assert not aligned(other)
        try:
            historical(other)
        except ValueError as error:
            assert str(error).startswith("SM179:")
        else:
            raise AssertionError("Invalid clock table accepted")
    assert not aligned(full.drop(columns="original_event"))
    assert (safe, reassigned, same_cards) == (24, 552, 24)
    return dict(safe=safe, reassigned=reassigned, same_cards=same_cards, rejected=len(failures))


if __name__ == "__main__":
    print(check())
