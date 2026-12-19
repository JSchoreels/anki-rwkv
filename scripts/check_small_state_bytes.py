"""Build 126 Small module payloads. Invented bytes only, no native execution."""
from struct import pack

# Stream order matches the public Small architecture. The channel list names
# layers with a shift, including layer 3 on deck and no layers on preset or user.
LAYERS = (2, 4, 1, 3, 3)
CHANNEL = ((0,), (0, 3), (0,), (), ())
COMPACT = (0, 2)


def module(index, count):
    if count is None:
        return None
    if not 0 <= count <= 255:
        raise ValueError("stored answer count outside one byte")
    compact = index in COMPACT
    out = bytearray(b"ARWKVMODSTATE2\x26" if compact else b"ARWKVMODSTATE1")
    out.extend(pack("<I", LAYERS[index]))

    def vector(size):
        out.extend(pack("<I", size))
        if size and compact:
            out.extend(pack("<e", 1.0))
            out.extend(bytes(size))
        else:
            out.extend(bytes(4 * size))

    for layer in range(LAYERS[index]):
        vector(64)
        if compact:
            rank = min(count, 2 if count < 16 else 4)
            out.extend(pack("<IBB", 1024, count, rank))
            for _ in range(4 * 2 * rank):
                out.extend(pack("<e", 1.0))
                for _ in range(16 // 4):
                    out.extend(bytes(3))  # four six-bit codes
        else:
            vector(1024)
        vector(64 if layer in CHANNEL[index] else 0)
    return bytes(out)


def join(left, right):
    if left is None and right is None:
        return b""
    if left is None or right is None:
        raise ValueError("unmatched streams")
    return b"ARWKVPAIRSTATE1" + pack("<I", len(left)) + left + right


def check():
    if not __debug__:
        raise RuntimeError("Payload checks require assertions")
    for count, rank in ((0, 0), (1, 1), (2, 2), (15, 2), (16, 4), (255, 4)):
        lengths = (245 + 224 * rank, 17986, 165 + 112 * rank, 13110, 13110)
        values = [module(i, count) for i in range(5)]
        assert tuple(map(len, values)) == lengths
        assert all(len(join(v, v)) == 19 + 2 * n for v, n in zip(values, lengths))
        assert join(None, None) == b""
        for pair in ((None, values[0]), (values[2], None)):
            try:
                join(*pair)
            except ValueError:
                continue
            raise AssertionError("asymmetric presence accepted")
    # Independent card and note histories. Unseen card with a known note.
    assert module(0, None) is None
    assert len(module(0, 1)) + len(module(2, 16)) == 469 + 613
    assert sum(lengths) == 45960
    return dict(max_all=sum(lengths), paired=2 * sum(lengths) + 5 * 19,
                thirty_frames=60 * sum(lengths))


if __name__ == "__main__":
    print(check())
