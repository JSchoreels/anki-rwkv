"""Join synthetic FP32 shifts and low-rank state at the same completed answer."""
from hashlib import sha256
import os
from struct import unpack

from check_session_factor_chain import restore, snapshot
from check_session_factor_codec import PARTS, definitions
from check_session_shift import PINS, isolate, scalar
from check_session_shift_restore import entry, mixer

CUTS = (15, 16, 17, 29, 30, 31, 32, 33, 34, 36)
USERS = (1, 2)
ORDERS = (("live", "boundary"), ("boundary", "live"))


def keys(user, card):
    return (user, 0, card), (user, 2, 9 if card == 9 else 7)


def card_at(step):
    # The dormant card is warmed at zero and next answered after cut 36.
    return 9 if step in (0, 37) else 7+(step-1) % 2


def advance(torch, codec, state, key, step):
    user, slot, owner = key
    n, stored, left = state
    n += 1
    axis = (n-1) % 2 if n < 16 else (n-14) % 4
    v = torch.zeros(1, 1, 6)
    v[..., axis] = 1.
    scale = (user*10+owner+slot) * (1+step/64) * (4, 2, 1, .5)[axis]
    proposed = stored + scale * (v.unsqueeze(-1) @ v.unsqueeze(-2))
    matrix, factors = codec.encode(proposed, left, v, torch.tensor([n]), None)
    assert torch.isfinite(matrix).all() and torch.isfinite(factors).all()
    active = factors.abs().amax(dim=-2).ne(0).sum().item()
    assert active == (min(n, 2) if n < 16 else min(4, n-13))
    return n, matrix, factors


def seal(header, kind, value):
    return header, kind, value, sha256(repr((header, kind)).encode()+value).digest()


def save(bits, shifts, states):
    assert shifts.keys() == states.keys()
    result = {}
    for key, (count, matrix, factors) in snapshot(states).items():
        tag, t, c = shifts[key]
        header = (bits, key, tag, count)
        result[key] = tuple(seal(header, kind, raw) for kind, raw in
                            enumerate((t, c, matrix, factors)))
    return result


def resume(torch, saved, registry):
    # The independent registry holds only bit width, identity, last answer and
    # number of writes. A component can be intact but from a different event.
    if saved.keys() != registry.keys():
        raise ValueError("coverage")
    shifts, states = {}, {}
    for key, parts in saved.items():
        header = registry[key]
        if len(parts) != 4 or header[1] != key or header[2] % 10 != 1:
            raise ValueError("owner or event")
        for i, part in enumerate(parts):
            if part != seal(header, i, part[2]):
                raise ValueError("inconsistent generation")
        t, c, matrix, left = (p[2] for p in parts)
        shifts[key] = header[2], t, c
        states[key] = header[3], matrix, left
    return shifts, restore(torch, states)


def faults(torch, saved, old, registry):
    k = (1, 2, 7)
    assert old[k][0][0] != saved[k][0][0]
    bits, _, tag, n = registry[k]
    # Every mixed component is a valid standalone record.
    bad = [old[k], saved[2, 2, 7]]
    for i in (0, 2, 3):
        parts = list(saved[k])
        parts[i] = old[k][i]
        bad.append(tuple(parts))
    for header in ((bits, k, tag, n+1), (bits, k, tag+1, n)):
        bad.append(tuple(seal(header, i, p[2]) for i, p in enumerate(saved[k])))
    for item in bad:
        assert item != saved[k] and all(p == seal(*p[:3]) for p in item)
        try:
            resume(torch, {**saved, k: item}, registry)
        except ValueError:
            continue
        raise AssertionError("Undetected mixed record")
    return len(bad)


def check():
    if not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU only, assertions required")
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    env = isolate(torch)
    codec_type = definitions(torch)["LowRankCodec"]
    cuts = reads = rejected = writes = 0
    finals = []
    for bits in (6, 8):
        def fresh():
            return codec_type("2.16.4", f"q{bits}")

        def update(shifts, states, codec, step):
            for user in USERS:
                for key in keys(user, card_at(step)):
                    if key not in states:
                        states[key] = 0, torch.zeros(1, 1, 6, 6), torch.zeros(1, 1, 6, 4)
                    states[key] = advance(torch, codec, states[key], key, step)
                    shifts[key] = entry(user*1000 + step*10 + 1, key[1])

        # Uninterrupted answer-only stream. Recompute ownership separately
        # from event identities rather than trusting serialized counters.
        shifts, states, trace = {}, {}, []
        codec = fresh()
        for step in range(38):
            update(shifts, states, codec, step)
            trace.append(save(bits, shifts, states))
        finals.append(snapshot(states))
        for cut in CUTS:
            registry = {}
            for user in USERS:
                for slot, owner in ((0, 7), (0, 8), (0, 9), (2, 7), (2, 9)):
                    events = ([0] if owner == 9 else list(range(1, cut+1)) if slot == 2
                              else list(range(owner-6, cut+1, 2)))
                    key = (user, slot, owner)
                    registry[key] = bits, key, user*1000+events[-1]*10+1, len(events)
            saved = trace[cut]
            assert registry[1, 2, 7][-1] == cut and registry[1, 0, 7][-1] == (cut+1)//2
            for order in ORDERS:
                shifts, states = resume(torch, saved, registry)
                assert save(bits, shifts, states) == saved
                rejected += faults(torch, saved, trace[cut-1], registry)
                for user in USERS:
                    for card in (7, 8, 9):
                        for key in keys(user, card):
                            tag = registry[key][2]
                            expected = entry(tag, key[1])
                            assert shifts[key] == expected
                            probes = [entry(user*1000+(cut+1)*10+(2 if k == "live" else 3), key[1])
                                      for k in order]
                            for role in (0, 1):
                                got = mixer(torch, env, key[1], role, [shifts[key], *probes], [0, 0, 0])
                                ref = scalar(unpack("<64f", expected[role+1]))
                                assert got[1:] == [ref, ref]
                                reads += 2
                            assert snapshot({key: states[key]})[key] == (
                                registry[key][3], saved[key][2][2], saved[key][3][2])
                assert save(bits, shifts, states) == saved
                update(shifts, states, fresh(), cut+1)
                assert save(bits, shifts, states) == trace[cut+1]
                writes += 4
                cuts += 1
    assert finals[0] != finals[1] and not torch.cuda.is_initialized()
    return dict(bits=[6, 8], cuts=cuts, owners=cuts*10, reads=reads, writes=writes, rejected=rejected,
                sources={**PINS, **{k: v[0] for k, v in PARTS.items()}})
