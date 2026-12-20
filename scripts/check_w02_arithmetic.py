"""Exact dyadic witnesses for wide Tiny GroupNorm. CPU only, no kernel imports."""
from fractions import Fraction as Q
import hashlib
import subprocess

REV = "bf5c05cd15f21cb2c03c694f453fd78987e96621"
SOURCE = "2c7041381eeb3a8fc03ec0f597dd693e3769e10275b557bd1c4672069d41b516"


def verify_source():
    raw = subprocess.check_output(["git", "show", REV + ":rwkv/model/exact_group_norm.py"])
    assert hashlib.sha256(raw).hexdigest() == SOURCE
    text = raw.decode()
    assert "__fmaf_rn(__fmaf_rn(dy, x, -__fmul_rn(dy, mean)), rstd, sum)" in text
    _, wide = text.split("void gamma_beta_chains_wide(")
    chains, tree = wide.split("void gamma_beta_tree_wide(")
    assert chains.count("gamma_step(sum,") == chains.count("__fadd_rn(sum,") == 2
    assert "offset = 16; offset > 0; offset /= 2" in tree
    assert "__fadd_rn(lane[l], lane[l + offset])" in tree
    assert "write(lane[0])" in tree and "__float2bfloat16(x)" in text


def rn(value, bits=24):
    """Round exact dyadics to nearest even. Fixtures use normal values and zero."""
    value = Q(value)
    if not value:
        return value
    assert value.denominator.bit_count() == 1
    exponent = abs(value.numerator).bit_length() - value.denominator.bit_length()
    assert -126 <= exponent < 127
    unit = Q(2) ** (exponent + 1 - bits)
    return round(value / unit) * unit


def reduce_channel(rows, size, bits, fault=None):
    """One gradient channel. Sparse entries denote dy or (dy, x, mean, rstd)."""
    assert size > 128 and all(0 <= n < size for n in rows)
    partial = []
    for r in range(32):
        total = Q(0)
        order = range(r, size, 32)
        if fault == "chain":
            # Move the second row to the end of its chain.
            order = [*order[:1], *order[2:], *order[1:2]]
        for n in order:
            if n not in rows:  # Zero contribution.
                continue
            row = rows[n]
            if isinstance(row, tuple):
                dy, x, mean, scale = (rn(v, bits) for v in row)
                product = dy * x
                if fault == "inner":
                    product = rn(product)
                term = rn(product - rn(dy * mean)) * scale
                if fault == "outer":
                    term = rn(term)
            else:
                term = rn(row, bits)
            total = rn(total + term, bits if fault == "early" else 24)
        partial.append(rn(total, bits) if fault == "spill" else total)
    for offset in (16, 8, 4, 2, 1):
        if fault == "tree":
            partial = [rn(a + b) for a, b in zip(partial[::2], partial[1::2])]
        else:
            partial = [rn(partial[i] + partial[i + offset]) for i in range(offset)]
    return rn(partial[0], bits)


def check():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    verify_source()
    u = Q(1, 2**23)
    big = 2**24
    # Expected pairs are analytic reference and deliberately altered output.
    cases = [
        ("inner", 24, {0: (1 + u, 1 - u, 1 - u, 1)}, -u*u, 0),
        ("outer", 24, {0: (-1, 1, 0, 1), 32: (1, 1 + u, 0, 1 - u)}, -u*u, 0),
        ("chain", 24, {0: big, 32: 1, 64: -big}, 0, 1),
        ("tree", 24, {0: big, 1: 1, 16: -big}, 1, 0),
        ("early", 8, {0: 256, 32: 1, 64: -256}, 1, 0),
        ("spill", 8, {0: 256, 32: 1, 16: -256}, 1, 0),
    ]
    tested = ties = 0
    for size in (129, 513):
        for fault, bits, rows, expected, altered in cases:
            assert reduce_channel(rows, size, bits) == expected
            assert reduce_channel(rows, size, bits, fault) == altered != expected
            tested += 1
        for extra, rounded in ((1, 256), (3, 260)):
            # Put the second term on the last row, including the unrolled tail.
            rows = {0: 256, size - 1: extra}
            assert reduce_channel(rows, size, 8) == rounded
            assert reduce_channel(rows, size, 24) == 256 + extra
            ties += 1
    return dict(witnesses=tested, ties=ties, residues=32, source=SOURCE)


if __name__ == "__main__":
    print(check())
