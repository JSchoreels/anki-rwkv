"""Exercise both query clocks in one Tiny CPU driver. No weights or review files."""
from dataclasses import dataclass, replace
import hashlib
import os
from pathlib import Path
import sys

from check_tiny_f8_seams import REV, verify_tree
from check_tiny_gap_mask import BASE, MASKS


FORMAT = "w8+lr2.16.4q8x8"
ROLES = ("card-A", "card-B", "note")
KEEP = {"control": (), "history": (28, 29), "gap": (24,), "both": (24, 28, 29)}


@dataclass(frozen=True)
class Header:
    architecture: str
    mask: tuple
    precision: str = FORMAT
    generation: int = 17


def check(root):
    if not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU and assertions required")
    verify_tree(root)
    sys.path.insert(0, str(root))
    import torch
    from scripts import small_model_wkv, state_lowrank, state_vq

    torch.set_num_threads(1)
    for module in (small_model_wkv, state_lowrank, state_vq):
        assert Path(module.__file__).resolve().is_relative_to(root)
    codec = state_lowrank.LowRankCodec("2.16.4", "q8")
    codec.set_ref(264, 264)
    quant = state_vq.int_row_quant(codec.shift_bits)
    assert (codec.qmax, codec.shift_width, codec.shift_bits) == (127, 8, 264)
    assert BASE == "w64-c1-d2p1u1" and KEEP.keys() == MASKS.keys()
    gen = torch.Generator().manual_seed(683)
    events = torch.randn((34, 98), generator=gen)
    events[:, 24] = torch.linspace(.1, .9, 34)
    # This fixture varies only gap. It is not a reconstruction of actual scheduling clocks.
    zeros = torch.zeros(64)

    def fresh():
        return {key: (0, torch.zeros(1, 4, 16, 16), torch.zeros(1, 4, 16, 4),
                      zeros.clone(), zeros.clone()) for key in ROLES}

    def fingerprint(states):
        result = []
        for key in ROLES:
            n, *values = states[key]
            assert all(torch.isfinite(x).all() for x in values)
            result.append((key, n, tuple(hashlib.sha256(x.contiguous().numpy().tobytes()).digest()
                                         for x in values)))
        return tuple(result)

    def restore(header, states, expected, trusted):
        if header != expected or set(states) != set(ROLES) or fingerprint(states) != trusted:
            raise ValueError("Invalid snapshot")
        return {k: (n, *(x.clone() for x in values)) for k, (n, *values) in states.items()}

    def dummy(row, state, is_note):
        n, matrix, left, time, channel = state
        x = row[:64] + row[34:98] * .25
        if is_note:
            x = x.roll(5) * .75
        value = x + time * .125 - channel * .25
        v = value.reshape(1, 4, 16)
        read = value + matrix.mean(-1).flatten() * .125
        return read, v, x

    def write(state, observation):
        n, matrix, left, _, _ = state
        read, v, x = observation
        key = x.roll(1).reshape(1, 4, 16)
        nxt = matrix * .75 + v.unsqueeze(-1) * key.unsqueeze(-2)
        count = torch.tensor([n + 1])
        stored, factors = codec.encode(nxt, left, v, count, None)
        rank = 1 if n == 0 else 2 if n < 15 else 4
        assert min(n + 1, codec.kind_of(count).item()) == rank
        assert torch.count_nonzero(factors[..., rank:]).item() == 0
        return n + 1, stored, factors, quant(x), quant(read)

    def row_at(i, header, clock):
        row = events[i].clone()
        if clock == "boundary":
            row[24] = 0.
        row[list(header.mask)] = 0.
        return row

    def replay(arm, probe):
        mask = (22,) + tuple(i for i in range(24, 30) if i not in KEEP[arm])
        assert tuple(MASKS[arm]) == mask
        header = Header(BASE, mask)
        states = fresh()
        answers, queries = [], []
        rejected = 0
        for i in range(34):
            card = ROLES[i % 2]
            keys = (card, "note")
            assert states[card][0] == i // 2 and states["note"][0] == i
            if probe and i in (0, 1, 2, 3, 4, 15, 16, 30, 31, 32, 33):
                trusted = fingerprint(states)
                states = restore(header, states, header, trusted)
                if i == 31:
                    swapped = dict(states, note=states[card])
                    swapped[card] = states["note"]
                    faults = ((replace(header, precision="w8+lr2.16.4q6x8"), states),
                              (replace(header, mask=()), states),
                              (replace(header, generation=18), states),
                              (replace(header, architecture="w64"), states),
                              (header, swapped), (header, fresh()))
                    for bad, payload in faults:
                        try:
                            restore(bad, payload, header, trusted)
                        except ValueError:
                            rejected += 1
                        else:
                            raise AssertionError("invalid restore accepted")
            if probe:
                before = fingerprint(states)
                for clock in ("boundary", "live"):
                    row = row_at(i, header, clock)
                    output = tuple(dummy(row, states[k], k == "note")[0].numpy().tobytes()
                                   for k in keys)
                    queries.append((i, card, clock, output))
                    assert before == fingerprint(states)
                assert (queries[-2][-1] != queries[-1][-1]) == (24 in KEEP[arm])
            # Both streams update from the actual invented event, regardless of earlier probes.
            row = row_at(i, header, "answer")
            output = []
            for key in keys:
                observation = dummy(row, states[key], key == "note")
                output.append(observation[0].numpy().tobytes())
                states[key] = write(states[key], observation)
            answers.append((i, card, tuple(output), fingerprint(states)))
            if probe:
                assert queries[-1][-1] == tuple(output)
        assert [states[k][0] for k in ROLES] == [17, 17, 34]
        return answers, queries, rejected

    writes = probes = rejected = 0
    for arm in KEEP:
        clean, _, _ = replay(arm, False)
        actual, queries, invalid = replay(arm, True)
        assert clean == actual
        assert [q[:3] for q in queries] == [(i, ROLES[i % 2], clock)
                                          for i in range(34) for clock in ("boundary", "live")]
        writes += 2 * len(actual)
        probes += len(queries)
        rejected += invalid
    assert not torch.cuda.is_initialized()
    verify_tree(root)
    return dict(arms=len(KEEP), writes=writes, queries=probes, rejected=rejected, revision=REV)
