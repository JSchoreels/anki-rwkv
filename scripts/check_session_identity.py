"""Invented progressive session features, using the existing immutable warm-up."""
import ast
from copy import deepcopy
import hashlib
from pathlib import Path
import subprocess

from session_adapter import Entity, pair

SOURCE = "24338d802a2cba46c38eb7ba777d5504719d170b:artifacts/small-model/sm231/prefix.py"


def prefix_source():
    return subprocess.check_output(["git", "show", SOURCE], cwd=Path(__file__).resolve().parents[1])


def check(tree):
    import torch
    import numpy as np
    from rwkv import config

    assert list(config.ID_ENCODE_DIMS.items()) == [
        ("card_id", 12), ("note_id", 12), ("deck_id", 8), ("preset_id", 8)]
    env = dict(src=tree, torch=torch, np=np, config=config, ast=ast, hashlib=hashlib)
    names = {"extract", "warmup", "row_encoding", "tensor_digest", "Prefix"}
    nodes = [node for node in ast.parse(prefix_source()).body if getattr(node, "name", "") in names]
    assert len(nodes) == len(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), SOURCE, "exec"), env)
    env["encode"] = env["extract"]("rwkv/prepare_batch.py", "add_encodings")

    def row(entity, day):
        return entity.card, entity.note, entity.deck, entity.preset, day

    a, b = Entity(10, 5, 2, 1, 7), Entity(11, 5, 2, 1, 7)
    c, d = Entity(12, 6, 3, 1, 7), Entity(13, 7, 4, 2, 7, True)
    e = Entity(14, 8, 4, 2, 7)
    initial = [(a, 2), (b, 3), (a, 4)]
    suffix = [(c, 5), (b, 6), (d, 6), (e, 10), (d, 11)]
    warm = [row(*item) for item in initial]

    def stream(width, backward):
        state = env["Prefix"](29, warm)
        phases = state.frozen[1]
        seen = list(initial)
        codes = [state.vector(x) for x in warm]
        digests = [env["tensor_digest"](v) for v in codes]
        assert torch.equal(codes[0][12:40], codes[1][12:40])
        assert not torch.equal(codes[0][:12], codes[1][:12])
        traces = []
        for start in range(0, len(suffix), width):
            if start:
                # Exercise a different in-memory handoff boundary for each chunk size.
                state = deepcopy(state)
            for entity, day in suffix[start:start+width]:
                before = state.snapshot()
                prefix = [x for x, _ in seen]
                base = torch.zeros(len(prefix), 30)
                updates = torch.cat([base, torch.stack(codes)], dim=1)
                raw = torch.zeros(30)
                raw[23] = 1

                def encode(items, candidate, when, features):
                    return torch.cat([features, state.vector(row(candidate, when))])

                outputs = {}
                for query in ([b, a] if backward else [a, b]):
                    clocks = dict(live=(query, day+1, raw), boundary=(query, day, raw))
                    out = pair(prefix, query, updates, clocks, encode, lambda x: x)
                    for key, tensor in out.items():
                        assert torch.equal(tensor[:-1], updates)
                        outputs[query.card, key] = env["tensor_digest"](tensor[-1])
                # Unseen query probes below the known-card adapter never enter its candidate set.
                probe = state.vector(row(entity, day))
                state.vector(row(e, day+99))
                assert before == state.snapshot()
                actual = state.vector(row(entity, day), answer=True)
                assert env["tensor_digest"](probe) == env["tensor_digest"](actual)
                codes.append(actual)
                digests.append(env["tensor_digest"](actual))
                seen.append((entity, day))
                assert phases == state.frozen[1]
                for idx, (old, when) in enumerate(seen):
                    assert state.frozen[2][old.card] == next(t for x, t in seen if x.card == old.card)
                    assert digests[idx] == env["tensor_digest"](state.vector(row(old, when)))
                    first = prefix.index(old) if old in prefix else idx
                    assert torch.equal(codes[idx][40:].view(7, 4)[:, 2:], codes[first][40:].view(7, 4)[:, 2:])
                traces.append((outputs, state.snapshot(), env["tensor_digest"](torch.stack(codes))))
        return traces

    baseline = stream(1, False)
    for width, reverse in [(2, False), (5, True), (1, True)]:
        assert stream(width, reverse) == baseline
    return dict(warm=len(warm), updates=len(suffix), schedules=4, final=baseline[-1][-1])
