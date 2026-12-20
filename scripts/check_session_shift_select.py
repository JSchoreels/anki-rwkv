"""Identify the contexts in which paired probes can use the historical CPU packer."""
import ast
from hashlib import sha256
import os
import subprocess
from types import SimpleNamespace as NS

from check_session_slots import REV, ROOT

PINS = {
    "prepare_batch": "f17fa5766bdd6de7450386b2b288b757db5f8987a11a436d770c473aa9bfd9cf",
    "config": "8ef1471b4601c904726fabfd6a2ae97b23b56206d9691f18ab360dedff37c1df",
    "architecture": "7307cf1bf7dbcea26ab521a8187151e5c83021f9372411a1d4b712bc49e8b1e4",
}
LAYERS = ("card_id", "deck_id", "note_id", "preset_id", "user_id")


def packer(torch, np):
    assert REV == "7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090"
    trees = {}
    for key, pin in PINS.items():
        raw = subprocess.check_output(["git", "show", f"{REV}:rwkv/{key}.py"], cwd=ROOT)
        assert sha256(raw).hexdigest() == pin
        trees[key] = ast.parse(raw)
    env = dict(torch=torch, np=np, PreparedBatch=NS, RWKVSample=NS)
    for node in trees["config"].body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) in (
                "ID_ENCODE_DIMS", "ID_SPLIT", "RWKV_SUBMODULES", "DAY_OFFSET_ENCODE_PERIODS"):
            env[node.targets[0].id] = ast.literal_eval(node.value)
    layers, = [node.value for node in trees["architecture"].body
               if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "_layers"]
    assert tuple(ast.literal_eval(item.elts[0]) for item in layers.elts) == LAYERS
    env["DEFAULT_ANKI_RWKV_CONFIG"] = NS(modules=[(name, None) for name in LAYERS])
    for node in trees["prepare_batch"].body:
        if isinstance(node, ast.FunctionDef) and node.name in ("prepare", "greedy_splits"):
            exec(compile(ast.Module(body=[node], type_ignores=[]), "prepare_batch", "exec"), env)
    return env["prepare"]


def histories(order):
    result = []
    for user in (1, 2):
        rows = []
        for i, card in enumerate([7, 8, 9, 7, 7, 8, 7, 9] + ([8] if user == 2 else [])):
            ids = dict(card_id=card, note_id=7 if card != 9 else 9, deck_id=7,
                       preset_id=7, user_id=user)
            for role in (("answer",) if i < 4 else (*order, "answer")):
                tag = user * 1000 + 10 * i + {"answer": 1, "live": 2, "boundary": 3}[role]
                rows.append(NS(ids=ids, tag=tag, skip=role != "answer"))
        result.append(rows)
    return result


def sample(torch, np, rows):
    # Stand in for post-insertion sample tensors. The real packer computes
    # all gather offsets, padding, skips and time-shift positions.
    ids, modules = {}, {}
    n = len(rows)
    for name in LAYERS:
        values = [r.ids[name] for r in rows]
        ids[name] = torch.tensor(values, dtype=torch.int32)
        groups = {}
        for i, value in enumerate(values):
            groups.setdefault(value, []).append(i)
        lengths = sorted(set(map(len, groups.values())))
        sizes = [sum(len(g) == length for g in groups.values()) for length in lengths]
        perm = [i for g in sorted(groups.values(), key=len) for i in g]
        modules[name] = NS(split_len=np.array(lengths, dtype=np.int32),
                           split_B=np.array(sizes, dtype=np.int32),
                           from_perm=torch.tensor(perm, dtype=torch.int32))
    days = torch.zeros(n, dtype=torch.int32)
    return NS(card_features=torch.tensor([[r.tag] for r in rows], dtype=torch.float32),
              ids=ids, modules=modules, skips=torch.tensor([r.skip for r in rows]),
              day_offsets=days, day_offsets_first=days, global_labels=torch.zeros(n, 7),
              label_review_ths=torch.arange(n))


def expected(histories, layer, prefix=None):
    reads, groups = {}, {}
    for j, rows in enumerate(histories):
        last = {}
        if prefix:
            for r in prefix[j]:
                assert not r.skip
                last[r.ids[layer]] = r.tag
        for r in rows:
            key = r.ids[layer]
            groups.setdefault((j, key), []).append(r.tag)
            reads[r.tag] = last.get(key, r.tag)
            if not r.skip:
                last[key] = r.tag
    return reads, sorted(groups.values())


def inspect(torch, batch, streams, prefix=None):
    width = max(map(len, streams))
    tags = batch.start[:, 0].long()
    assert tags.tolist() == [t for rows in streams for t in
                             [r.tag for r in rows] + [0] * (width - len(rows))]
    skip = {r.tag: r.skip for rows in streams for r in rows}
    trace, padding = {}, 0
    for i, layer in enumerate(LAYERS):
        oracle, groups = expected(streams, layer, prefix)
        blocks, seen, reads = [], [], {}
        for g, w, s, pos in zip(batch.sub_gather[i], batch.sub_gather_lens[i],
                                batch.skips[i], batch.time_shift_selects[i], strict=True):
            assert ((g >= -1) & (g < len(tags))).all()
            real = g >= 0
            assert s[~real].all() and (pos[~real] == 0).all()
            padding += int((~real).sum())
            x = tags.index_select(0, g.clamp(min=0)).masked_fill(~real, 0).view(-1, w)
            assert (x.flatten()[real] != 0).all()
            assert ((pos >= 0) & (pos < w)).all()
            prior = x.gather(1, pos.view(-1, w))
            for row, flags, previous in zip(x.tolist(), s.view(-1, w).tolist(),
                                             prior.tolist(), strict=True):
                real_row = [tag for tag in row if tag]
                n = len(real_row)
                assert n and row[:n] == real_row
                assert flags[:n] == [skip[tag] for tag in real_row]
                seen.append(real_row)
                reads.update(zip(real_row, previous[:n], strict=True))
            blocks.append(x.flatten())
        assert sorted(seen) == groups
        trace[layer] = (reads, oracle)
        tags = torch.cat(blocks)
    assert padding > 0
    return trace


def check():
    if not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU only, assertions required")
    import numpy as np
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from copy import deepcopy
    prepare = packer(torch, np)

    def pack(streams):
        return prepare([sample(torch, np, rows) for rows in streams], seed=20261220)

    reference = histories(())
    baseline = inspect(torch, pack(reference), reference)
    assert all(a == b for a, b in baseline.values())
    rejected = warm = restored = cold_errors = cut_errors = 0
    for order in (("live", "boundary"), ("boundary", "live")):
        streams = histories(order)
        batch = pack(streams)
        full = inspect(torch, batch, streams)
        prefix = [rows[:4] for rows in streams]
        tail = [rows[4:] for rows in streams]
        # Three genuine context rows include every entity's latest answer.
        with_context = inspect(torch, pack([rows[1:] for rows in streams]),
                               [rows[1:] for rows in streams])
        bare = pack(tail)
        cold = inspect(torch, bare, tail)
        cut = inspect(torch, bare, tail, prefix)
        for layer in LAYERS:
            actual, oracle = full[layer]
            assert actual == oracle
            assert all(actual[t] == v for t, v in baseline[layer][0].items())
            warm += len(actual)
            assert with_context[layer][0] == with_context[layer][1]
            for rows in tail:
                for r in rows:
                    assert actual[r.tag] == with_context[layer][0][r.tag]
                    restored += 1
            # The pinned builder starts each entity at position zero. Prove
            # exactly where that aliases a skipped probe, including the write.
            expected_cut = expected(tail, layer, prefix)[0]
            assert all(actual[t] == v for t, v in expected_cut.items())
            for trace, start in ((cold, 1), (cut, 0)):
                reads, target = trace[layer]
                _, groups = expected(tail, layer)
                errors = {t: v for t, v in reads.items() if v != target[t]}
                assert errors == {t: g[0] for g in groups for t in g[start:3]}
                if trace is cold:
                    cold_errors += len(errors)
                else:
                    cut_errors += len(errors)

        for fault in ("owner", "write", "padding", "index"):
            bad = deepcopy(batch)
            if fault == "owner":
                # Identically numbered first card from the other history.
                g = next(g for g in bad.sub_gather[0] if (g == 0).any())
                g[g == 0] = max(map(len, streams))
            elif fault == "write":
                s = next(s for s in bad.skips[0] if s.any())
                g = bad.sub_gather[0][next(i for i, x in enumerate(bad.skips[0]) if x is s)]
                s[(s & (g >= 0)).nonzero()[0].item()] = False
            elif fault == "padding":
                g, = bad.sub_gather[-1]
                bad.skips[-1][0][g == -1] = False
            else:
                bad.time_shift_selects[-1][0][4] = 4
            try:
                trace = inspect(torch, bad, streams)
                assert all(a == b for a, b in trace.values())
            except AssertionError:
                rejected += 1
            else:
                raise AssertionError(fault)
    return dict(orders=2, layers=5, warm=warm, restored=restored, rejected=rejected,
                cold_errors=cold_errors, cut_errors=cut_errors, sources=PINS)
