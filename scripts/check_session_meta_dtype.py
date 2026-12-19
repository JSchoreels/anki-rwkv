"""Synthetic join and note-key audit for the session trainer. No training or data access."""
import ast
import subprocess
import textwrap
from pathlib import Path

REV = "5bacb65424d4a5b2c7995c5e2138ad1836fb797c"
ROOT = Path(__file__).resolve().parents[1]


def source(path):
    return subprocess.check_output(["git", "show", f"{REV}:{path}"], cwd=ROOT).decode()


def check():
    import numpy as np
    import pandas as pd

    if not __debug__:
        raise RuntimeError("Checks require assertions")
    loader = source("rwkv/data_processing.py")
    placeholder, = [ast.literal_eval(node.value) for node in ast.parse(loader).body
                    if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "ID_PLACEHOLDER"]
    assert placeholder == 314159265358979323
    join = textwrap.dedent("\n".join(loader.splitlines()[225:247]))
    sample = source("scripts/gpu_r01_samples.py")
    start = sample.index('        ordering = np.argsort(values, kind="stable")')
    grouping = textwrap.dedent(sample[start:sample.index("        by_length = {}", start)])
    order = [100, 150, 151, 200, 150, 151]
    expected = [1, placeholder+150, placeholder+151, 1, placeholder+150, placeholder+151]
    report = {"pandas": pd.__version__, "numpy": np.__version__, "rows": len(order)}
    for dtype in ("Int64", "int64"):
        cards = pd.DataFrame(dict(card_id=[100, 200], note_id=[1, 1], deck_id=[10, 20]))
        decks = pd.DataFrame(dict(deck_id=[10, 20], preset_id=[11, 22]))
        # Retain exact join keys in the control. Ordinary integer columns may widen on a left join.
        cards = cards.astype({"note_id": dtype, "deck_id": dtype})
        decks = decks.astype({"deck_id": dtype, "preset_id": dtype})
        env = dict(df=pd.DataFrame(dict(card_id=order, day_offset=0, duration=5)),
                   df_len=len(order), df_cards=cards, df_decks=decks, ID_PLACEHOLDER=placeholder)
        exec(join, env)
        frame = env["df"]
        assert frame.card_id.tolist() == order
        assert frame.note_id_is_nan.tolist() == [0, 1, 1, 0, 1, 1]
        values = frame.note_id.to_numpy()
        scope = dict(np=np, values=values)
        exec(grouping, scope)
        indices = scope["indices"]
        # Compare Python integers, since a float comparison can round the reference too.
        stored = [int(x) for x in values]
        assert stored[0] == stored[3] == 1 and stored[1:3] == stored[4:]
        groups = [indices[v].tolist() for v in values]
        assert groups == [[j for j, key in enumerate(stored) if key == v] for v in stored]
        report[dtype] = dict(joined=str(frame.note_id.dtype), offsets=[x-placeholder for x in stored[1:3]],
                             distinct=len(indices), lookup=groups[1:3], exact=stored == expected)
        if dtype == "Int64":
            assert stored == expected and len(indices) == 3
    # A negative finding ends this schema check. Never transfer its keys to any scorer.
    report["verdict"] = "exact" if report["int64"]["exact"] else "reject"
    return report


if __name__ == "__main__":
    print(check())
