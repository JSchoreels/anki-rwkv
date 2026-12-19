"""Exercise the pinned strided carry table with invented integer keys and CPU tags."""
import ast
from contextlib import contextmanager
from pathlib import Path
import subprocess
from types import SimpleNamespace

REV = "5bacb65424d4a5b2c7995c5e2138ad1836fb797c"
ROOT = Path(__file__).resolve().parents[1]


def pinned(np, torch):
    def tree(path):
        return ast.parse(subprocess.check_output(["git", "show", f"{REV}:{path}"], cwd=ROOT))

    streams, = [ast.literal_eval(node.value) for node in tree("expertium/variants.py").body
                if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "BATCH_STREAMS"]
    assert streams == ["card_id", "deck_id", "note_id", "preset_id", "user_id"]
    env = dict(np=np, torch=torch, contextmanager=contextmanager, BATCH_STREAMS=streams)
    needed = {"parse", "strided_layout", "lane_universe", "carry_entities", "quantize_rows",
              "CarryTable", "StateCarry"}
    for node in tree("scripts/state_carry_train.py").body:
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "INT8_STREAMS":
            env["INT8_STREAMS"] = ast.literal_eval(node.value)
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in needed:
            exec(compile(ast.Module(body=[node], type_ignores=[]), "<carry>", "exec"), env)
    assert needed <= env.keys()
    return SimpleNamespace(**env)


def check():
    import numpy as np
    import pandas as pd
    import torch

    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    api = pinned(np, torch)
    layout = api.strided_layout(34, 16)
    # Fourteen two-window lanes, then two three-window lanes. Last window is short.
    starts = list(range(0, 28, 2)) + [28, 31]
    assert layout == [[(lane, start + update) for lane, start in enumerate(starts)
                       if update < 2 or lane >= 14] for update in range(3)]
    run = api.StateCarry({"lanes": "strided"})
    checked = recovered = 0
    expected = {}
    for user in (7, 8):
        rows = []
        for update, pairs in enumerate(layout):
            for lane, window in pairs:
                for offset in range(2 if window < 33 else 1):
                    rows.append((2*window + offset, 314159265358979473 + int(update == 1)))
        ids = [key for _, key in sorted(rows)]
        assert len(ids) == 67
        frame = pd.DataFrame({name: ids if name != "user_id" else [user]*len(ids)
                              for name in api.BATCH_STREAMS})
        universe = api.lane_universe(frame, layout, 2)
        for update, pairs in enumerate(layout):
            samples = []
            for lane, window in pairs:
                part = frame.iloc[2*window:2*window+2]
                samples.append(SimpleNamespace(card_features=torch.zeros(len(part), 1),
                    ids={name: torch.tensor(part[name].tolist(), dtype=torch.long) for name in frame}))
            item = SimpleNamespace(offset=update*32, carry=api.carry_entities(samples),
                                   carry_lanes=[lane for lane, _ in pairs],
                                   carry_universe=universe if not update else None)
            width = len(samples)
            batch = SimpleNamespace(labels=torch.zeros(width, 2))
            run.attach(item, batch, user)
            assert run.user == user and run.lane_offset == (14 if update == 2 else 0)
            if update == 0:
                assert not run.table.slots
            lanes = torch.arange(width) + run.lane_offset
            for stream, name in enumerate(api.BATCH_STREAMS):
                canonical = run.entities[stream]
                if update == 2:
                    assert canonical[-1].item() == -1
                entities = canonical[::2].contiguous()
                codes = run.table.codes(stream, entities, lanes)
                # Independent expected slots ordered by (lane, exact entity).
                keys = sorted({(lane, int(frame[name].iloc[2*window]))
                               for step in layout for lane, window in step})
                current = [(lane, int(frame[name].iloc[2*window])) for lane, window in pairs]
                assert entities.tolist() == [entity for _, entity in current]
                assert codes.tolist() == [keys.index(pair) for pair in current]
                assert run.table.size[stream] == len(keys)
                assert run.table.fresh_of(stream, codes).tolist() == [lane == 0 for lane, _ in current]
                prior = run.table.lookup(stream, 0, codes, torch.float32)
                tags = []
                for i, (lane, entity) in enumerate(current):
                    key = user, name, lane, entity
                    old = expected.get(key)
                    assert (prior is not None and bool(prior[0][i])) == (old is not None)
                    if old is not None:
                        tag, previous = old
                        assert prior[1][i].item() == tag and prior[3][i].item() == -tag
                        assert prior[2][i].item() == 127*(lane+1)
                        if update - previous == 2:
                            recovered += 1
                    tag = checked + 1
                    expected[key] = tag, update
                    tags.append(tag)
                    checked += 1
                tm = torch.tensor(tags, dtype=torch.float32).view(width, 1)
                state = (127*(lanes+1)).float().view(width, 1, 1, 1)
                records = [(codes, torch.arange(width), (tm, state, -tm))]
                run.table.commit(stream, 0, records, width)

    assert run.stats["users"] == 2 and run.stats["updates"] == 6
    assert checked == 340 and recovered == 16 and not torch.cuda.is_initialized()
    return dict(users=2, windows=68, checked=checked, recovered=recovered)


if __name__ == "__main__":
    print(check())
