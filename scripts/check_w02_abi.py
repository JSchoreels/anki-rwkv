"""Intercept wide normalization bindings using distinct inert host objects only."""
import ast
from hashlib import sha256
import os
import re
from types import SimpleNamespace as NS

import numpy as np

from check_w03_route import PIN, evaluate, read

SOURCE = "2c7041381eeb3a8fc03ec0f597dd693e3769e10275b557bd1c4672069d41b516"
ROWS = (128, 129, 511, 512, 513, 102600)
CHAINS = "gamma_beta_chains_wide"
TREE = "gamma_beta_tree_wide"


class Buffer:
    device = "inert"
    is_cuda = True
    serial = 0

    def __init__(self, shape, dtype, contiguous=None):
        Buffer.serial += 1
        self.address = 2**40 + Buffer.serial * 2**27
        self.shape = shape
        self.dtype = dtype
        self.packed = contiguous

    def data_ptr(self):
        return self.address

    def dim(self):
        return len(self.shape)

    def is_contiguous(self):
        return self.packed is None

    def contiguous(self):
        return self if self.packed is None else self.packed


def arguments(actual, expected):
    assert len(actual) == len(expected)
    for got, want in zip(actual, expected, strict=True):
        if isinstance(want, Buffer):
            assert type(got) is np.uint64 and int(got) == want.address > 2**32
        else:
            assert type(got) is type(want) and got == want


def trace(nodes, n, dtype):
    shape = n, 64
    grad = Buffer(shape, dtype)
    original = Buffer(shape, dtype, grad)
    x, out, dx = [Buffer(shape, dtype) for _ in range(3)]
    weight, bias, dw, db = [Buffer((64,), dtype) for _ in range(4)]
    mean, rstd = [Buffer((n, 4), dtype) for _ in range(2)]
    allocations, calls, native = [], [], []

    def empty(size, device, dtype):
        assert device == x.device
        buffer = Buffer((size,) if isinstance(size, int) else size, dtype)
        allocations.append(buffer)
        return buffer

    def forward(*args):
        assert args == (x, weight, bias, n, 64, 1, 4, .00064)
        native.append("forward")
        return out, mean, rstd

    def backward(*args):
        assert args == (grad, x, mean, rstd, weight, n, 64, 1, 4, [True, n <= 128, n <= 128])
        native.append("backward")
        return (dx, dw, db) if n <= 128 else (dx, None, None)

    ctx = NS()
    ctx.save_for_backward = lambda *xs: setattr(ctx, "saved_tensors", xs)
    aten = NS(native_group_norm=forward, native_group_norm_backward=backward)
    torch = NS(float32="fp32", bfloat16="bf16", empty=empty, ops=NS(aten=aten))
    env = dict(torch=torch, np=np, nvrtc=NS(raw_launch=lambda *args: calls.append(args)),
               kernel=lambda dt: {name: (name, dt) for name in (CHAINS, TREE)})
    evaluate(nodes, env)
    assert env["forward"](ctx, x, weight, bias, 4, .00064) is out
    assert ctx.saved_tensors == (x, weight, mean, rstd)
    result = env["backward"](ctx, original)
    assert native == ["forward", "backward"]
    if n == 128:
        assert result == (dx, dw, db, None, None) and not allocations and not calls
        return 0, 0

    scratch, gamma, beta = allocations
    assert result == (dx, gamma, beta, None, None)
    all_buffers = [grad, original, x, out, dx, mean, rstd, weight, bias, *allocations]
    assert len({b.address for b in all_buffers}) == len(all_buffers)
    (chain, device, grid, threads, a), (tree, dev, blocks, lanes, b) = calls
    assert device == dev == x.device and threads == lanes == (32,)
    assert grid == (32, 2, 2) and blocks == (2, 2)

    def verify(left, right, formats):
        assert formats == (dtype, dtype, "fp32", dtype, dtype)
        assert chain[0] == CHAINS and tree[0] == TREE
        assert scratch.shape == (2, 32, 64) and gamma.shape == beta.shape == (64,)
        arguments(left, (grad, x, mean, rstd, scratch, np.int64(n), np.int32(4), np.int32(64)))
        arguments(right, (scratch, gamma, beta, np.int32(64)))

    types = chain[1], tree[1], scratch.dtype, gamma.dtype, beta.dtype
    verify(a, b, types)
    faults = [
        ((*a[:2], a[3], a[2], *a[4:]), b, types),
        ((np.uint64(int(a[0]) % 2**32), *a[1:]), b, types),
        (a, (a[1], *b[1:]), types),
        (a, (b[0], b[1], b[1], b[3]), types),
        (a, b, (*types[:2], "bf16", *types[3:])),
        ((np.uint64(original.address), *a[1:]), b, types),
        ((*a[:5], np.int32(n), *a[6:]), b, types),
        (a, (*b[:3], np.int64(64)), types),
    ]
    for wrong in faults:
        try:
            verify(*wrong)
        except AssertionError:
            continue
        raise AssertionError("Undetected binding change")
    return len(calls), len(faults)


def check():
    if not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU only, assertions required")
    assert PIN == "bf5c05cd15f21cb2c03c694f453fd78987e96621"
    code = read("rwkv/model/exact_group_norm.py")
    assert sha256(code.encode()).hexdigest() == SOURCE
    for name, signature in (
        (CHAINS, "const F* dy, const F* x, const F* mean, const F* rstd, float* partial, long long N, int G, int C"),
        (TREE, "const float* partial, F* dgamma, F* dbeta, int C"),
    ):
        params, = re.findall(r"__global__ void "+name+r"\((.*?)\)", code, re.S)
        assert " ".join(params.split()) == signature
    source = ast.parse(code)
    gamma, = [f for f in source.body if getattr(f, "name", "") == "gamma_beta_backward"]
    cls, = [f for f in source.body if getattr(f, "name", "") == "ExactGroupNorm"]
    nodes = [gamma] + [f for f in cls.body if isinstance(f, ast.FunctionDef)]
    cases = [trace(nodes, n, dtype) for dtype in ("fp32", "bf16") for n in ROWS]
    assert cases == ([(0, 0)] + [(2, 8)]*5)*2
    return dict(cases=len(cases), fallback=cases.count((0, 0)), calls=sum(c for c, _ in cases),
                rejected=sum(r for _, r in cases), source=SOURCE)
