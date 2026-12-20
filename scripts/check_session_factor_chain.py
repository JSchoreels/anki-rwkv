"""Exercise the pinned CPU factor codec across invented writes and in-memory restores."""
import os

from check_session_factor_codec import definitions

CARDS = (("card", 7), ("card", 8))
NOTE = ("note", 7)
KEYS = (*CARDS, NOTE)
SKIPS = (1, 16, 31, 32)


def snapshot(table):
    """Test representation only. Preserve count, matrix and left factors as exact bytes."""
    return {key: (count, matrix.numpy().tobytes(), left.numpy().tobytes())
            for key, (count, matrix, left) in table.items()}


def restore(torch, saved):
    def unpack(raw, width):
        return torch.frombuffer(bytearray(raw), dtype=torch.float32).reshape(1, 1, 6, width).clone()
    return {key: (count, unpack(matrix, 6), unpack(left, 4))
            for key, (count, matrix, left) in saved.items()}


def check():
    if not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU only, assertions required")
    import torch

    torch.set_num_threads(1)
    assert torch.empty(0).device.type == "cpu"
    codec_type = definitions(torch)["LowRankCodec"]
    # Two distinct card streams refer to one shared note. IDs overlap across namespaces.
    timeline = []
    for answer in range(1, 35):
        if answer in SKIPS:
            timeline.append((answer, True))
        timeline.append((answer, False))

    def initial():
        return 0, torch.zeros(1, 1, 6, 6), torch.zeros(1, 1, 6, 4)

    def advance(codec, state, key, answer):
        count, stored, left = state
        n = count + 1
        # A rank-one increment can introduce only one new direction per write.
        # Alternate two axes until the rank limit rises, then add two distinct axes.
        axis = (n-1) % 2 if n < 16 else (n-14) % 4
        v = torch.zeros(1, 1, 6)
        v[..., axis] = 1.
        weight = (1 + KEYS.index(key)) * (1 + answer / 64) * (4, 2, 1, .5)[axis]
        nxt = stored + weight * (v.unsqueeze(-1) @ v.unsqueeze(-2))
        matrix, factors = codec.encode(nxt, left, v, torch.tensor([n]), None)
        assert torch.isfinite(matrix).all() and torch.isfinite(factors).all()
        assert matrix.device.type == factors.device.type == "cpu"
        active = factors.abs().amax(dim=-2).ne(0).sum().item()
        expected = min(n, 2) if n < 16 else min(4, n-13)
        assert active == expected
        return n, matrix, factors

    finals = []
    splits = 0
    for bits in (6, 8):
        def new_codec():
            return codec_type("2.16.4", f"q{bits}")

        # Reference streams never see another key or a skipped query.
        refs = {}
        for key, first, stride in ((CARDS[0], 1, 2), (CARDS[1], 2, 2), (NOTE, 1, 1)):
            ref = new_codec()
            states = [initial()]
            for answer in range(first, 35, stride):
                states.append(advance(ref, states[-1], key, answer))
            refs[key] = states

        def write(codec, table, item):
            answer, skipped = item
            if not skipped:
                card = CARDS[(answer-1) % 2]
                for key in (card, NOTE):
                    table[key] = advance(codec, table[key], key, answer)

        table = {k: initial() for k in KEYS}
        codec = new_codec()
        trace = [snapshot(table)]
        for item in timeline:
            write(codec, table, item)
            n = item[0] - int(item[1])
            expected = {CARDS[0]: refs[CARDS[0]][(n+1)//2], CARDS[1]: refs[CARDS[1]][n//2],
                        NOTE: refs[NOTE][n]}
            trace.append(snapshot(table))
            assert trace[-1] == snapshot(expected)
            if item[1]:
                assert trace[-1] == trace[-2]
        assert [table[k][0] for k in KEYS] == [17, 17, 34]
        finals.append(trace[-1])

        # Discard the codec and all tensor references at each possible interior cut.
        for cut in range(1, len(timeline)):
            resumed = restore(torch, trace[cut])
            assert snapshot(resumed) == trace[cut]
            fresh = new_codec()
            for position in range(cut, len(timeline)):
                write(fresh, resumed, timeline[position])
                assert snapshot(resumed) == trace[position+1]
            splits += 1
    assert finals[0] != finals[1]
    return dict(bits=[6, 8], positions=len(timeline), skips=len(SKIPS), counts=[17, 17, 34],
                splits=splits, directions=[2, 3, 4])
