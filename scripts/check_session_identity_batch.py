"""Compare batched code lookup to the pinned scalar encoder, without histories or weights."""
import ast
from dataclasses import replace
import hashlib

from check_session_evidence import reject
from check_session_identity import SOURCE, prefix_source
from session_adapter import Entity
from session_identity_batch import gather


def check(tree):
    import torch
    import numpy as np
    from rwkv import config

    env = dict(src=tree, torch=torch, np=np, config=config, ast=ast, hashlib=hashlib)
    names = {"extract", "warmup", "row_encoding", "tensor_digest", "Prefix"}
    nodes = [node for node in ast.parse(prefix_source()).body if getattr(node, "name", "") in names]
    assert len(nodes) == len(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), SOURCE, "exec"), env)
    env["encode"] = env["extract"]("rwkv/prepare_batch.py", "add_encodings")
    periods = tuple(config.DAY_OFFSET_ENCODE_PERIODS)
    assert periods == (3, 7, 30, 100, 365, 3650, 36500)
    a, b = Entity(10, 5, 2, 1, 7), Entity(11, 5, 3, 1, 7)
    c, d = Entity(12, 10, 4, 2, 7), Entity(13, 7, 4, 2, 7, True)
    e = Entity(14, 8, 8, 3, 7)

    def row(entity, day):
        return entity.card, entity.note, entity.deck, entity.preset, day

    initial = [(a, 2), (b, 3), (c, 5), (a, 7)]
    state = env["Prefix"](29, [row(*item) for item in initial])
    known = {x.card: x for x, _ in initial}
    schedule = [(b, 8), (a, 9), (c, 10), (a, 11), (b, 30)]
    cases = faults = 0

    def batch(items):
        return gather(state, known, items, periods)

    def raw(tensor):
        return tensor.contiguous().numpy().tobytes()

    original = raw(batch(schedule))
    for step, future in enumerate([d, e, None]):
        before = state.snapshot()
        assert raw(batch(schedule[:5])) == original
        scalar = torch.stack([state.vector(row(*item)) for item in schedule])
        assert torch.equal(scalar[0, 12:24], scalar[1, 12:24])
        assert not torch.equal(scalar[0, 24:32], scalar[1, 24:32])
        assert torch.equal(scalar[0, 32:40], scalar[1, 32:40])
        assert not torch.equal(scalar[0, 32:40], scalar[2, 32:40])
        for indices in (list(range(len(schedule))), list(reversed(range(len(schedule))))):
            items = [schedule[i] for i in indices]
            expected = raw(scalar[indices])
            for width in (1, 2, 4, len(schedule)):
                got = torch.cat([batch(items[j:j+width]) for j in range(0, len(items), width)])
                assert raw(got) == expected
                cases += 1
        for bad in (replace(a, note=10), replace(a, deck=4), replace(a, preset=2),
                    replace(a, substituted=True), replace(a, user=8)):
            reject(batch, [(a, 8), (bad, 8)])
            faults += 1
        reject(batch, [(a, 1)])
        reject(batch, [])
        faults += 2
        if future:
            reject(batch, [(future, 40)])
            faults += 1
        assert state.snapshot() == before
        if future:
            state.vector(row(future, 31+step), answer=True)
            known[future.card] = future
            schedule.extend([(future, 40), (future, 36501)])
    return dict(cases=cases, faults=faults, columns=scalar.shape[1], prefix=hashlib.sha256(original).hexdigest())
