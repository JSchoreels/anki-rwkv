"""Exercise decoded Tiny shifts with an invented recurrence and pinned CPU quantizer."""
from pathlib import Path
import os
import struct
import sys

from check_tiny_f8_seams import REV, verify_tree

VECTOR = struct.Struct("<e64b")
UNIT = 2.0 ** -24


def check(root):
    if not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU and assertions required")
    verify_tree(root)
    sys.path.insert(0, str(root))
    import torch
    from scripts import small_model_wkv, state_vq

    torch.set_num_threads(1)
    for module in (small_model_wkv, state_vq):
        assert Path(module.__file__).resolve().is_relative_to(root)
    reference = state_vq.int_row_quant(264)

    def pack(row):
        assert row.shape == (64,) and row.dtype == torch.float32 and torch.isfinite(row).all()
        scale32 = (row.abs().max() / 127).item()
        scale, = struct.unpack("<e", struct.pack("<e", min(65504., scale32)))
        scale = scale or 1.
        codes = (row / scale).round().clamp(-127, 127).to(torch.int8)
        return VECTOR.pack(scale, *codes.tolist())

    def unpack(blob):
        scale, *codes = VECTOR.unpack(blob)
        assert scale > 0 and -128 not in codes
        return torch.tensor(codes, dtype=torch.float32) * scale

    def advance(source, pair):
        time, channel = pair
        # Both inputs affect the read and both next writes, with different roles.
        out = source + time * .5 - channel * .25
        return out, (out + channel * .125, time * .25 - out * .5)

    def encode(pair):
        return tuple(pack(row) for row in pair)

    def decode(payload):
        return tuple(unpack(blob) for blob in payload)

    def nonidentical(a, b):
        assert not torch.equal(a[0], b[0])
        assert encode(a[1]) != encode(b[1])

    # The half-scale witness must affect both the read and a subsequent store.
    witness = torch.zeros(64)
    witness[0] = 190.75 * UNIT
    zero = torch.zeros_like(witness)
    once = unpack(pack(witness))
    twice = unpack(pack(once))
    assert torch.equal(once, reference(witness)) and torch.equal(twice, reference(once))
    assert once[0] == 190 * UNIT and twice[0] == 127 * UNIT
    # Give the next vectors a separate peak so their own scales do not underflow.
    stimulus = zero.clone()
    stimulus[1] = 200 * UNIT
    for role in range(2):
        clean, fault = [zero, zero], [zero, zero]
        clean[role], fault[role] = once, twice
        nonidentical(advance(stimulus, clean), advance(stimulus, fault))

    # Interleave two cards sharing one note. No-probe reference holds FP32
    # reconstructions from the historical quantizer. Resume holds bytes only.
    owners = ("card-A", "card-B", "note")
    counts = dict.fromkeys(owners, 0)
    expected = dict.fromkeys(owners, (zero, zero))
    stored = dict.fromkeys(owners, encode((zero, zero)))
    gen = torch.Generator().manual_seed(20261220)
    splits = queries = swaps = 0
    for j in range(34):
        for owner in (owners[j % 2], "note"):
            before = stored[owner]
            if counts[owner] in (0, 1, 2, 15, 16):
                # Simulate serialization. Preserve the encoded payload verbatim.
                wire = b"".join(before)
                before = wire[:VECTOR.size], wire[VECTOR.size:]
                splits += 1
            pair = decode(before)
            assert all(torch.equal(x, y) for x, y in zip(pair, expected[owner]))
            source = torch.randn(64, generator=gen)
            for offset in (-.125, .125):
                probe = advance(source + offset, pair)[0]
                assert torch.equal(probe, advance(source + offset, expected[owner])[0])
                assert stored[owner] == before
                queries += 1
            answer = advance(source, decode(before))
            output, update = advance(source, expected[owner])
            assert torch.equal(output, answer[0])
            if counts[owner]:
                other = "card-A" if owner == "note" else "note"
                nonidentical(answer, advance(source, decode(stored[other])))
                nonidentical(answer, advance(source, pair[::-1]))
                swaps += 2
            stored[owner] = encode(answer[1])
            assert stored[owner] == encode(update)
            expected[owner] = tuple(reference(row) for row in update)
            assert all(torch.equal(x, y) for x, y in zip(decode(stored[owner]), expected[owner]))
            counts[owner] += 1
    assert list(counts.values()) == [17, 17, 34] and not torch.cuda.is_initialized()
    verify_tree(root)
    return dict(writes=sum(counts.values()), queries=queries, splits=splits, swaps=swaps,
                reencodings=2, revision=REV)
