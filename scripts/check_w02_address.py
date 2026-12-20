"""Check wide GroupNorm address expressions only. Never compile or import kernels."""
import ast
from hashlib import sha256
from operator import add, floordiv, mul
import re
import subprocess

import numpy as np

from check_session_evidence import reject, require

REV = "bf5c05cd15f21cb2c03c694f453fd78987e96621"
SOURCE = "2c7041381eeb3a8fc03ec0f597dd693e3769e10275b557bd1c4672069d41b516"
SIZES = (128, 129, 511, 512, 513, 102600)


def unique(pattern, source):
    item, = re.findall(pattern, source)
    return item


def expression(text):
    """Interpret the three integer operations present in these nonnegative indices."""
    tree = ast.parse(text.replace("blockIdx.", "b").replace("threadIdx.", "t"), mode="eval")
    ops = {ast.Add: add, ast.Mult: mul, ast.Div: floordiv}

    def term(node, env):
        if isinstance(node, ast.Name):
            return env[node.id]
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value
        require(isinstance(node, ast.BinOp) and type(node.op) in ops)
        return ops[type(node.op)](term(node.left, env), term(node.right, env))

    return lambda env: term(tree.body, env)


def indices(source):
    chains, tree = source.split("void gamma_beta_tree_wide(")
    r, kind, c = unique(r"const int r = (.*?), kind = (.*?), c = (.*?);", chains)
    channel, output = unique(r"const int c = (.*?), kind = (.*?);", tree)
    formulas = dict(r=r, kind=kind, c=c, channel=channel, output=output,
                    D=unique(r"const int D = (.*?);", chains),
                    g=unique(r"const long long g = (.*?);", chains),
                    write=unique(r"partial\[(.*?)\] = sum;", chains),
                    read=unique(r"lane\[l\] = partial\[(.*?)\];", tree))
    for name in ("dy", "x", "mean", "rstd"):
        for symbol in ("row", "n"):
            formulas[name, symbol] = unique(r"read\(" + name + r"\[(" + symbol + r" .*?)\]\)", chains)
    return {k: expression(v) for k, v in formulas.items()}


def same(value, expected):
    require(np.array_equal(value, expected))


def layout(f):
    owners = {}
    groups = []
    for z in range(2):
        for lane in range(32):
            channel = 32*z + lane
            for kind in range(2):
                for residue in range(32):
                    env = dict(bx=residue, by=kind, bz=z, tx=lane, C=64, G=4)
                    for key in ("r", "kind", "c", "D", "g"):
                        env[key] = f[key](env)
                    require((env["r"], env["kind"], env["c"], env["g"]) ==
                            (residue, kind, channel, channel >> 4))
                    slot = f["write"](env)
                    require(slot not in owners and 0 <= slot < 4096)
                    owners[slot] = (kind, channel, residue)
            groups.append(env["g"])
    require(len(owners) == 4096)
    for k in range(2):
        for block in range(2):
            for lane in range(32):
                env = dict(bx=k, by=block, tx=lane, C=64)
                channel = 32*block + lane
                env.update(c=f["channel"](env), kind=f["output"](env))
                require((env["c"], env["kind"]) == (channel, k))
                for l in range(32):
                    slot = f["read"](dict(env, l=l))
                    require(owners.get(slot) == (k, channel, l))
    return np.array(groups)


def addresses(f, n):
    groups = layout(f)
    channels = np.arange(64)
    # The unrolled body consumes groups of sixteen per residue before the scalar tail.
    seen = np.zeros(n, dtype=bool)
    for r in range(32):
        rows = np.arange(r, n, 32)
        cut = len(rows) // 16 * 16
        for symbol, part in (("row", rows[:cut]), ("n", rows[cut:])):
            if not len(part):
                continue
            require(not seen[part].any())
            seen[part] = True
            env = dict(C=64, G=4, c=channels, g=groups)
            env[symbol] = part[:, None]
            reference = (part[:, None] << 6) + channels
            for name in ("dy", "x"):
                same(f[name, symbol](env), reference)
            expected = np.repeat((part[:, None] << 2) + np.arange(4), 16, axis=1)
            for name in ("mean", "rstd"):
                same(f[name, symbol](env), expected)
    require(seen.all())


def check():
    raw = subprocess.check_output(["git", "show", REV + ":rwkv/model/exact_group_norm.py"])
    require(sha256(raw).hexdigest() == SOURCE)
    text = raw.decode()
    require(unique(r"\nUNROLL = (\d+)\r?\n", text) == "16")
    _, wide = text.split("void gamma_beta_chains_wide(")
    wide = wide.split('"""', 1)[0]
    for fragment in ("long long n = r;", "n + 32LL * ({UNROLL} - 1) < N; n += 32LL * {UNROLL}",
                     "const long long row = n + 32LL * u;", "n < N; n += 32",
                     "int l = 0; l < 32; ++l", "(kind == 0 ? dgamma : dbeta)[c]"):
        require(wide.count(fragment) == 1)
    f = indices(wide)
    for n in SIZES:
        addresses(f, n)
    mutations = (("blockIdx.z", "blockIdx.y"), ("dy[row * C + c]", "dy[row * 32 + c]"),
                 ("g = c / D", "g = (c + 1) / D"),
                 ("(kind * 32 + r) * C", "(kind * 16 + r) * C"),
                 ("(kind * 32 + l) * C", "(kind * 16 + l) * C"),
                 ("rstd[n * G + g]", "rstd[n * G + c]"))
    for before, after in mutations:
        require(wide.count(before) == 1)
        damaged = indices(wide.replace(before, after))
        reject(addresses, damaged, 513)
    return dict(sizes=len(SIZES), slots=4096, outputs=128, reads=4096,
                rejected=len(mutations), source=SOURCE)
