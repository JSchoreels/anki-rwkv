"""Synthetic prefix-slot adapter. No historical answer is replayed as a new update."""
from hashlib import sha256
import os
from struct import unpack
from types import SimpleNamespace as NS

from check_session_shift import PINS as SHIFT, isolate, scalar, vector
from check_session_shift_select import LAYERS, PINS, expected, packer, sample


def streams(order):
    result = []
    for user in (1, 2):
        history = []
        # Card 9 disappears for eight answers. Siblings 7 and 8 share a note.
        for i, card in enumerate([9, 7, 8, 7, 8, 7, 8, 7, 8, 9] + ([7] if user == 2 else [])):
            ids = dict(card_id=card, deck_id=7, note_id=7 if card != 9 else 9,
                       preset_id=7, user_id=user)
            for role in (("answer",) if i < 7 else (*order, "answer")):
                tag = user*1000 + i*10 + {"answer": 1, "live": 2, "boundary": 3}[role]
                history.append(NS(tag=tag, ids=ids, skip=role != "answer"))
        result.append(history)
    return result


def entry(tag, slot):
    kind = {1: "answer", 2: "live", 3: "boundary"}[tag % 10]
    return (tag, *(vector(tag//10, kind, slot, role) for role in (0, 1)))


def manifest(rows):
    # Independent trusted last-write registry, kept separate from slot values.
    pins = {}
    for history in rows:
        for r in history:
            if not r.skip:
                for slot, layer in enumerate(LAYERS):
                    key = (r.ids["user_id"], slot, r.ids[layer])
                    _, t, c = entry(r.tag, slot)
                    pins[key] = r.tag, sha256(t+c).digest()
    return pins


def mixer(torch, env, slot, role, values, index):
    buf = bytearray(b"".join(v[role+1] for v in values))
    x = torch.frombuffer(buf, dtype=torch.float32).view(1, -1, 64)
    select = torch.tensor([index], dtype=torch.long)
    source = x.gather(1, select.unsqueeze(-1).expand(-1, -1, 64))
    quantize = env["int_row_quant"](264)

    def shift(data, mixer):
        assert mixer == ("t" if role == 0 else "c")
        return quantize(data)

    env["SCORE"] = {slot: NS(shift=shift)}
    out = env["score_shift"](source, select, slot, role)
    return [v.numpy().tobytes() for v in out[0]]


def packed(torch, np, prepare, env, rows, slots, pins, prior_writes):
    if slots.keys() != pins.keys():
        raise ValueError("missing or extra slot")
    for key, (tag, t, c) in slots.items():
        if pins[key] != (tag, sha256(t+c).digest()):
            raise ValueError("stale or foreign slot")
    events = {r.tag: r for history in rows for r in history}
    if len(events) != sum(map(len, rows)) or events.keys() & prior_writes:
        raise ValueError("repeated event")
    batch = prepare([sample(torch, np, history) for history in rows], seed=20261220)
    tags = batch.start[:, 0].long()
    reads, shifts, writes, saved = {}, {}, set(), slots.copy()
    for slot, layer in enumerate(LAYERS):
        blocks, seen = [], set()
        for g, w, skip, positions in zip(batch.sub_gather[slot], batch.sub_gather_lens[slot],
                                        batch.skips[slot], batch.time_shift_selects[slot], strict=True):
            assert skip[g == -1].all() and (positions[g == -1] == 0).all()
            x = tags.index_select(0, g.clamp(min=0)).masked_fill(g == -1, 0)
            blocks.append(x)
            for group, flags, selected in zip(x.view(-1, w).tolist(), skip.view(-1, w).tolist(),
                                               positions.view(-1, w).tolist(), strict=True):
                count = sum(bool(t) for t in group)
                assert count and all(group[:count]) and not any(group[count:])
                first = events[group[0]]
                key = (first.ids["user_id"], slot, first.ids[layer])
                assert key not in seen
                seen.add(key)
                if key not in slots and flags[0]:
                    raise ValueError("cold probe")
                # A private row is used for shift gathering only. The actual
                # update stream never receives this row or increments for it.
                values = [slots[key]] if key in slots else []
                offset = len(values)
                index = [0] if offset else []
                written = False
                for j, tag in enumerate(group[:count]):
                    r = events[tag]
                    assert key == (r.ids["user_id"], slot, r.ids[layer]) and flags[j] == r.skip
                    values.append(entry(tag, slot))
                    pos = selected[j] + offset if written else 0
                    index.append(pos)
                    reads[slot, tag] = values[pos][0]
                    if not r.skip:
                        saved[key] = values[-1]
                        written = True
                        assert (slot, tag) not in writes
                        writes.add((slot, tag))
                if slot in (0, 2):
                    for role in (0, 1):
                        out = mixer(torch, env, slot, role, values, index)
                        for tag, raw in zip(group[:count], out[offset:], strict=True):
                            shifts[slot, tag, role] = raw
        tags = torch.cat(blocks)
        assert sorted(tags[tags != 0].tolist()) == sorted(events)
    assert writes == {(s, t) for s in range(5) for t, r in events.items() if not r.skip}
    return reads, shifts, writes, saved


def check():
    if not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU only, assertions required")
    import numpy as np
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    prepare, env = packer(torch, np), isolate(torch)
    cuts = owners = coded = rejected = writes = 0

    def run(rows, state=None, pins=None, prior=None):
        return packed(torch, np, prepare, env, rows, state or {}, pins or {}, prior or set())

    for order in (("live", "boundary"), ("boundary", "live")):
        histories = streams(order)
        bare = [[r for r in history if not r.skip] for history in histories]
        a, b, updates, final = run(histories)
        control = run(bare)
        assert control[2:] == (updates, final)
        for slot, layer in enumerate(LAYERS):
            oracle, _ = expected(histories, layer)
            for tag, target in oracle.items():
                assert a[slot, tag] == target
                if (slot, tag) in updates:
                    assert control[0][slot, tag] == target
                if slot in (0, 2):
                    for role in (0, 1):
                        raw = entry(target, slot)[role+1]
                        ref = raw if tag == target else scalar(unpack("<64f", raw))
                        assert b[slot, tag, role] == ref
                        if (slot, tag) in updates:
                            assert control[1][slot, tag, role] == ref
        for cut in (7, 8, 9, 13, 14, 15):
            head = [h[:cut] for h in histories]
            tail = [h[cut:] for h in histories]
            ar, br, done, saved = run(head)
            pins = manifest(head)
            prior = {tag for _, tag in done}
            cr, dr, after, end = run(tail, saved, pins, prior)
            assert not ar.keys() & cr.keys() and ar | cr == a
            assert not br.keys() & dr.keys() and br | dr == b
            assert done.isdisjoint(after) and done | after == updates and end == final
            assert saved[1, 0, 9][0] == 1001 and cr[0, 1091] == 1001
            owners += len(a)
            coded += len(b)
            writes += len(updates)
            cuts += 1
            key = (1, 0, 7)
            missing = saved.copy()
            del missing[key]
            stale = dict(saved)
            stale[key] = entry(1011, 0)
            foreign = dict(saved)
            foreign[key] = saved[2, 0, 7]
            assert stale[key] != saved[key] != foreign[key]
            duplicate = [[next(r for r in h if not r.skip), *t]
                         for h, t in zip(head, tail, strict=True)]
            for why, rows, state, registry in (
                    ("missing or extra slot", tail, missing, pins),
                    ("stale or foreign slot", tail, stale, pins),
                    ("stale or foreign slot", tail, foreign, pins),
                    ("repeated event", duplicate, saved, pins),
                    ("cold probe", [h[7:] for h in histories], {}, {})):
                try:
                    run(rows, state, registry, prior if why != "cold probe" else set())
                except ValueError as exc:
                    assert str(exc) == why
                    rejected += 1
                else:
                    raise AssertionError("Ineffective slot fault")
    return dict(cuts=cuts, owners=owners, shifts=coded, updates=writes, rejected=rejected,
                sources={**PINS, **SHIFT})
