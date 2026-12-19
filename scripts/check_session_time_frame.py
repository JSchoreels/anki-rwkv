"""Trace selected pinned pandas and NumPy stages on synthetic aligned events only."""
import ast
import subprocess
import textwrap
from pathlib import Path

REV = "5bacb65424d4a5b2c7995c5e2138ad1836fb797c"
ROOT = Path(__file__).resolve().parents[1]


def source(path):
    return subprocess.check_output(["git", "show", f"{REV}:{path}"], cwd=ROOT).decode()


def load_parts(code, env, functions, constants):
    tree = ast.parse(code)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in functions:
            exec(compile(ast.Module(body=[node], type_ignores=[]), "<function>", "exec"), env)
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) in constants:
            if ast.unparse(node.targets[0]) not in env:
                env[ast.unparse(node.targets[0])] = ast.literal_eval(node.value)
    assert (functions | constants) <= env.keys()


def check():
    import numpy as np
    import pandas as pd

    if not __debug__:
        raise RuntimeError("Assertions required")
    process = source("rwkv/data_processing.py")
    extra = source("rwkv/extra_inputs.py")
    samples = source("scripts/gpu_r01_samples.py")
    show = np.array([1000, 3000, 1804000, 1806000])
    duration = np.full(4, 1000)
    env = dict(np=np, MODE="session", _time_frame=lambda *_: (show.copy(), duration.copy()))
    load_parts(extra, env, {"session_raw", "session_values", "add_columns"},
               {"SESSION", "SCALE", "SESSION_GAP_SECONDS", "AGAIN_WINDOW"})
    load_parts(process, env, {"add_segment_features"}, set())
    load_parts(samples, env, set(), {"KEEP", "REJECT"})
    names = env["COLUMNS"] = env["SESSION"]
    assert len(names) == 6 and "KEEP = KEEP + _extra_inputs.COLUMNS" in samples
    env["KEEP"] = env["KEEP"] + names
    lines = process.splitlines()
    frame = pd.DataFrame(dict(card_id=[71, 72, 71, 72], rating=3, duration=duration,
                              day_offset=0, is_first_review=[True, True, False, False]),
                         index=[2, 9, 31, 98])
    # Mirror the sparse input index as a sidecar to audit the order independently.
    frame["origin"] = frame.index
    env.update(df=frame, df_cards=pd.DataFrame(dict(card_id=[72, 71], deck_id=[5, 6], note_id=[8, 9])),
               df_decks=pd.DataFrame(dict(deck_id=[6, 5], preset_id=[44, 45])))
    for first, last in ((221, 221), (226, 227), (332, 333)):
        exec(textwrap.dedent("\n".join(lines[first-1:last])), env)
        assert env["df"].origin.tolist() == [2, 9, 31, 98]
    base = env["df"]
    assert base.index.tolist() == [0, 1, 2, 3] and "origin" not in env["KEEP"]
    start = samples.index('    data["skip"] = np.zeros(len(section_df)')
    pack = compile(textwrap.dedent(samples[start:samples.index("    if grade_probes:", start)]),
                   "<query packing>", "exec")

    def packed(rows):
        rows = env["add_columns"](rows.copy(), None, 7)
        data = {k: rows[k].to_numpy() if k in rows else np.zeros(len(rows), dtype=np.int64)
                for k in env["KEEP"] + env["REJECT"]}
        scope = dict(env, data=data, section_df=rows, show_time=False, equalize_review_ths=[])
        exec(pack, scope)
        out = scope["data"]
        assert out["review_th"].tolist() == [1, 2, 3, 3, 4, 4]
        assert out["skip"].tolist() == [False, False, True, False, True, False]
        owners = rows.origin.to_numpy()[out["review_th"]-1]
        assert out["card_id"].tolist() == [{2: 71, 9: 72, 31: 71, 98: 72}[i] for i in owners]
        values = np.column_stack([out[name] for name in names])
        assert np.array_equal(values[[2, 4]], values[[3, 5]])
        return owners, values

    owners, reference = packed(base)
    assert owners.tolist() == [2, 9, 31, 31, 98, 98]
    gap, _, _, _, pos, _ = env["session_raw"](show, duration)
    assert gap.tolist() == [0, 1, 1800, 1] and pos.tolist() == [0, 1, 0, 1]
    for name, raw in (("sm179_gap", gap), ("sm179_sess_pos", pos)):
        mean, std = env["SCALE"][name]
        decoded = np.expm1(reference[:, names.index(name)] * std + mean)
        assert np.allclose(decoded, raw[[0, 1, 2, 2, 3, 3]], rtol=0, atol=1e-8)

    swap = base.iloc[[0, 1, 3, 2]].reset_index(drop=True)
    for fault in [swap, base.assign(duration=[1000, 1000, 1001, 1000])]:
        try:
            env["add_columns"](fault.copy(), None, 7)
        except ValueError as exc:
            assert str(exc).startswith("SM179:")
        else:
            raise AssertionError("Expected historical rejection")
    swap["review_th"] = range(1, 5)
    moved, altered = packed(swap)
    assert moved.tolist() == [2, 9, 98, 98, 31, 31]
    assert np.array_equal(reference, altered)
    by_event = dict(zip(owners, reference, strict=True))
    wrong = [j for j, key in enumerate(moved) if not np.array_equal(by_event[key], altered[j])]
    assert wrong == [2, 3, 4, 5]
    return dict(events=4, packed=6, wrong_positions=len(wrong), original_reset=int(owners[2]),
                swapped_reset=int(moved[2]), rejected=2)


if __name__ == "__main__":
    print(check())
