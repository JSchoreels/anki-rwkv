"""Validate in-memory export bytes against an independently supplied projection schema."""
from math import isfinite, prod
from struct import iter_unpack, pack, unpack_from

from check_session_evidence import require, reject

MAGIC = {"fp32": b"ARWKVWEIGHTS1", "w8": b"ARWKVWEIGHTS8PC1"}
PROJECTION = "features2card.0.weight"
KEEP = {
    "SM238-NONE": (), "SM238-HISTORY": (28, 29),
    "SM238-GAP": (24,), "SM238-BOTH": (24, 28, 29),
    "SM239-NONE": (), "SM239-HISTORY": (28, 29),
}


def validate(data, schema, arm, encoding):
    """Check a complete container. Arm and schema provenance must be established separately."""
    require(type(data) is bytes and arm in KEEP and encoding in MAGIC)
    require(type(schema) is dict and PROJECTION in schema)
    for name, dims in schema.items():
        require(type(name) is str and name and type(dims) is tuple and len(dims) <= 255)
        require(all(type(d) is int and 0 < d <= 0xffffffff for d in dims))
    require(len(schema[PROJECTION]) == 2 and schema[PROJECTION][1] == 98)
    buf = memoryview(data)
    pos = 0

    def take(n):
        nonlocal pos
        require(n <= len(buf) - pos)
        pos += n
        return buf[pos-n:pos]

    def word(fmt):
        return unpack_from("<" + fmt, take({"B": 1, "H": 2, "I": 4}[fmt]))[0]

    magic = MAGIC[encoding]
    require(take(len(magic)) == magic)
    require(word("I") == len(schema))
    seen = set()
    inactive = {22} | (set(range(24, 30)) - set(KEEP[arm]))
    for _ in schema:
        name = bytes(take(word("H"))).decode("utf8")
        require(name in schema and name not in seen)
        seen.add(name)
        kind = word("B") if encoding == "w8" else 0
        shape = tuple(word("I") for _ in range(word("B")))
        require(shape == schema[name])
        require(kind == int(encoding == "w8" and len(shape) == 2 and name.endswith(".weight")))
        size = prod(shape)
        if kind:
            scales = [s for s, in iter_unpack("<f", take(4 * shape[0]))]
            require(all(isfinite(s) and s > 0 for s in scales))
            values = take(size).cast("b")
        else:
            values = (v for v, in iter_unpack("<f", take(size * 4)))
        for i, value in enumerate(values):
            if kind:
                require(value != -128)
                try:
                    value = unpack_from("<f", pack("<f", value * scales[i // shape[1]]))[0]
                except OverflowError as error:
                    raise ValueError("nonfinite decoded weight") from error
            require(isfinite(value))
            if name == PROJECTION and i % 98 in inactive and value != 0:
                column = i % 98
                reason = "inherited" if column == 22 else "session"
                raise ValueError(f"{reason} column {column} requires explicit masking")
    require(pos == len(buf) and seen == set(schema))
    return sorted(inactive)


def check():
    if not __debug__:
        raise RuntimeError("Assertions required")
    # Independent invented two-row projection, a bias and a matrix without .weight.
    schema = {PROJECTION: (2, 98), "features2card.0.bias": (2,), "gru_w_weight": (1, 2)}
    accepted = faults = inherited = session = 0
    for arm, keep in KEEP.items():
        for fmt, magic in MAGIC.items():
            w8 = fmt == "w8"

            def fixture(*, flip=None, names=tuple(schema), scale=.25, code=2, bias=.25):
                out = bytearray(magic + pack("<I", len(names)))
                for name in names:
                    key = name.encode()
                    shape = schema[name]
                    out.extend(pack("<H", len(key)) + key)
                    if w8:
                        out.append(int(name == PROJECTION))
                    out.append(len(shape))
                    for dim in shape:
                        out.extend(pack("<I", dim))
                    if name == PROJECTION:
                        row = [code if c in (0, 23, 30, 97, *keep) else 0 for c in range(98)]
                        vals = row + row
                        if flip is not None:
                            vals[98 + flip] = 1
                        if w8:
                            out.extend(pack("<ff196b", .125, scale, *vals))
                        else:
                            out.extend(pack("<196f", *vals))
                    else:
                        out.extend(pack("<ff", bias, -.125))
                return bytes(out)

            valid = fixture()
            blocked = [22] + [i for i in range(24, 30) if i not in keep]
            assert validate(valid, schema, arm, fmt) == blocked
            accepted += 1
            for col in blocked:
                try:
                    validate(fixture(flip=col), schema, arm, fmt)
                except ValueError as exc:
                    expected = "inherited" if col == 22 else "session"
                    assert str(exc) == f"{expected} column {col} requires explicit masking"
                    inherited += int(col == 22)
                    session += int(col != 22)
                else:
                    raise RuntimeError("missed disabled column")
            end = len(magic)
            tag = end + 6 + len(PROJECTION)
            dim = tag + int(w8) + 1
            bad = [valid[:-1], valid + b"x", valid[:end] + pack("<I", 4) + valid[end+4:],
                   b"!" + valid[1:], valid[:end+4] + b"\xff\xff" + valid[end+6:],
                   valid[:dim] + pack("<I", 0xffffffff) + valid[dim+4:],
                   valid.replace(b"gru_w_weight", b"bad_w_weight"),
                   fixture(names=(PROJECTION, PROJECTION, "gru_w_weight")),
                   fixture(bias=float("nan")), fixture(bias=float("inf"))]
            if w8:
                bad += [fixture(scale=s) for s in (0., -.5, float("nan"), float("inf"), 3e38)]
                bad += [fixture(code=-128), valid[:tag] + b"\x00" + valid[tag+1:]]
            else:
                bad += [fixture(code=float("inf")), fixture(code=float("nan"))]
            for blob in bad:
                reject(validate, blob, schema, arm, fmt)
            reject(validate, valid, schema, "unknown", fmt)
            reject(validate, valid, {**schema, PROJECTION: (2, 92)}, arm, fmt)
            faults += len(bad) + 2
    assert (accepted, faults, inherited, session) == (12, 198, 12, 56)
    return dict(valid=accepted, malformed=faults, inherited=inherited, session=session, verdict=None)


if __name__ == "__main__":
    print(check())
