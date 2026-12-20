"""Join invented Parquet metadata and check read-only encoding against literal identities."""
import ast
import hashlib
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from check_session_identity import SOURCE, prefix_source
from check_session_meta_admit import CONFIG, FIELDS, historical, inspect_table
from check_session_meta_exact import exact_join
from session_adapter import Entity
from session_identity_batch import gather


# Independent truth, including all three substitution flags before encoding.
TRUTH = {
    100: (9007199254740992, 10, 11, False, False, False),
    200: (9007199254740993, 20, 22, False, False, False),
    150: (314159265358979473, 314159265358979323, 314159265358979323, True, True, True),
    151: (314159265358979474, 314159265358979323, 314159265358979323, True, True, True),
    9007199254740993: (9007199254740992, 30, 11, False, False, False),
    300: (999, 40, 314159265358979323, False, False, True),
}


def admitted(frame, columns, expected):
    if set(frame.user_id) != {7} or inspect_table(frame, columns, expected) != "exact":
        raise ValueError("unverified metadata")
    return list(frame[list(columns)].itertuples(index=False, name=None))


def mapped(order, cards, decks):
    joined, flags = exact_join(order, cards, decks)
    result = []
    for row, missing in zip(joined.itertuples(index=False, name=None),
                            flags.itertuples(index=False, name=None), strict=True):
        result.append((Entity(*row, 7, any(missing)), missing))
    return result


def scalar_prefix(tree):
    import numpy as np
    import torch
    from rwkv import config

    env = dict(src=tree, torch=torch, np=np, config=config, ast=ast, hashlib=hashlib)
    names = {"extract", "warmup", "row_encoding", "tensor_digest", "Prefix"}
    nodes = [node for node in ast.parse(prefix_source()).body if getattr(node, "name", "") in names]
    assert len(nodes) == len(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), SOURCE, "exec"), env)
    env["encode"] = env["extract"]("rwkv/prepare_batch.py", "add_encodings")
    periods = tuple(config.DAY_OFFSET_ENCODE_PERIODS)
    assert periods == (3, 7, 30, 100, 365, 3650, 36500)
    return env["Prefix"], periods


def check(tree):
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch

    if not __debug__:
        raise RuntimeError("Assertions required")
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    read, _, placeholder = historical(pd)
    assert placeholder == 314159265358979323
    prefix, periods = scalar_prefix(tree)
    high = 9007199254740993
    with TemporaryDirectory(prefix="invented-mixed-") as directory:
        root = Path(directory)

        def write(label, user, columns, rows):
            path = root / label / f"user_id={user}" / "part.parquet"
            path.parent.mkdir(parents=True)
            pq.write_table(pa.table(dict(zip(columns, zip(*rows), strict=True))), path)

        write("cards", 7, FIELDS, [(high, high-1, 30), (100, high-1, 10),
                                   (200, high, 20), (300, 999, 40)])
        write("decks", 7, CONFIG, [(20, 22), (30, 11), (10, 11)])
        write("cards", 8, FIELDS, [(100, 111, 77)])
        write("decks", 8, CONFIG, [(77, 42)])
        source = read(root / "cards", 7)
        config = read(root / "decks", 7)

    notes = {k: v[:2] for k, v in TRUTH.items() if not v[3]}
    cards = admitted(source, FIELDS, notes)
    decks = admitted(config, CONFIG, {10: (11,), 20: (22,), 30: (11,)})
    rounded = source.copy()
    rounded.loc[rounded.card_id == 200, "note_id"] = high-1
    rejected = 0
    for bad in (rounded, source.astype({"note_id": "float64"}), source.assign(user_id=8),
                pd.concat([source, source.iloc[:1]])):
        try:
            admitted(bad, FIELDS, notes)
        except ValueError:
            rejected += 1
        else:
            raise AssertionError("unverified metadata admitted")

    comparisons = rows = 0
    order = [100, 150, 151, 200, 150, high, 300, 151]
    for sequence in (order, order[::-1]):
        records = mapped(sequence, cards, decks)
        actual = []
        literal = []
        known = {}
        for day, (card, (entity, missing)) in enumerate(zip(sequence, records, strict=True)):
            expected = TRUTH[card]
            assert missing == expected[3:]
            assert entity == Entity(card, *expected[:3], 7, any(expected[3:]))
            assert known.setdefault(card, entity) == entity
            actual.append((entity.card, entity.note, entity.deck, entity.preset, day))
            literal.append((card, *expected[:3], day))
        for seed in (29, 103):
            state = prefix(seed, actual)
            oracle = prefix(seed, literal)
            before = state.snapshot()
            queries = [(known[c], 30 + i) for i, c in enumerate(order)]
            expected = torch.stack([oracle.vector((c, *TRUTH[c][:3], 30 + i))
                                    for i, c in enumerate(order)])
            assert expected.shape == (8, 68)
            assert torch.equal(expected[0, 12:24], expected[5, 12:24])
            assert torch.equal(expected[0, 32:40], expected[5, 32:40])
            assert torch.equal(expected[1, 24:40], expected[2, 24:40])
            assert not torch.equal(expected[1, 12:24], expected[2, 12:24])
            assert not torch.equal(expected[0, 12:24], expected[3, 12:24])
            for indices in (list(range(8)), list(reversed(range(8)))):
                requests = [queries[i] for i in indices]
                for width in (1, 3, 8):
                    out = torch.cat([gather(state, known, requests[i:i+width], periods)
                                     for i in range(0, len(requests), width)])
                    assert out.numpy().tobytes() == expected[indices].numpy().tobytes()
                    comparisons += 1
                    rows += len(out)
            for bad in (replace(known[150], substituted=False), replace(known[200], note=high-1)):
                try:
                    gather(state, known, [(bad, 40)], periods)
                except ValueError:
                    rejected += 1
                else:
                    raise AssertionError("changed metadata accepted")
            assert state.snapshot() == before == oracle.snapshot()
    return dict(comparisons=comparisons, rows=rows, columns=68, rejected=rejected)
