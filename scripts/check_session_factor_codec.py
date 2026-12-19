"""Check historical low-rank storage on invented CPU vectors and matrices."""
import ast
import hashlib
import os
from pathlib import Path
import struct
import subprocess

ROOT = Path(__file__).resolve().parents[1]
REV = "7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090"
PARTS = {
    "small_model_wkv": ("705db0b1dbfcebfe45ec0cbc2f3afed737b2eafc23623d7724745774c28b5c60",
                        "F16_MAX round_scale_f16"),
    "state_lowrank": ("c1f4d82f309759a30ce84b3c824833a357949dd6e3f4bb4648db3f17f6afd9d2",
                      "SOLVE_DTYPE KEEP_TOL FACTOR_QMAX LowRankCodec _eigh lowrank_factors quant_vectors"),
}


def definitions(torch):
    env = {"torch": torch}
    for path, (digest, names) in PARTS.items():
        raw = subprocess.check_output(["git", "show", f"{REV}:scripts/{path}.py"], cwd=ROOT)
        assert hashlib.sha256(raw).hexdigest() == digest
        selected = {}
        for node in ast.parse(raw).body:
            key = getattr(node, "name", None)
            if isinstance(node, ast.Assign):
                key = getattr(node.targets[0], "id", None)
            if key in names.split():
                if key == "quant_vectors":
                    # Use the scale helper above without importing the GPU kernel module.
                    node.body = [n for n in node.body if not isinstance(n, ast.ImportFrom)]
                selected[key] = node
        assert set(selected) == set(names.split())
        exec(compile(ast.Module(list(selected.values()), []), path, "exec"), env)
    return env


def rounded(value, fmt="f"):
    return struct.unpack(fmt, struct.pack(fmt, value))[0]


def reference(row, limit):
    raw = rounded(max(map(abs, row)) / limit)
    scale = rounded(min(65504., raw), "e") or 1.
    codes = [min(limit, max(-limit, round(rounded(x / scale)))) for x in row]
    return [rounded(code * scale) for code in codes]


def check():
    if not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Requires assertions and CPU only")
    import torch

    torch.set_num_threads(1)
    env = definitions(torch)
    assert torch.empty(0).device.type == "cpu"
    counts = [1, 2, 15, 16, 17]
    ranks = [1, 2, 2, 4, 4]
    widths = []
    for bits, limit in ((6, 31), (8, 127)):
        codec = env["LowRankCodec"]("2.16.4", f"q{bits}")
        assert codec.qmax == limit
        rows = torch.tensor([
            [0., 0., 0., 0., 0., 0.],
            [limit, -limit, .5, 1.5, -2.5, 3.5],
            [1., -.875, .333, -.251, .125, 0.],
            [1e-10, -1e-10, 0., 0., 0., 0.],
            [1e8, -1e8, 65504., -65504., 0., 0.],
            [limit * 2.**-24, 2.**-24, 0., 0., 0., 0.],
        ], dtype=torch.float32)
        expected = torch.tensor([reference(row, limit) for row in rows.tolist()])
        assert expected[1].tolist() == [limit, -limit, 0., 2., -2., 4.]
        assert expected[4, 0].item() == limit * 65504.
        for dim, x, want in ((-1, rows, expected), (-2, rows.T, expected.T)):
            assert torch.equal(env["quant_vectors"](x, dim, limit), want)
        # Distinct singular values with known, signed right vectors. The basis spans
        # the invented updated state. Each count is a separate storage fixture.
        basis = torch.eye(6)[:, :4]
        previous = basis.expand(len(counts), 1, 6, 4).clone()
        nxt = torch.zeros(len(counts), 1, 6, 6)
        for k, value in enumerate((16., -9., 4., -1.)):
            nxt[:, 0, k, 5-k] = value
        stored, left = codec.encode(nxt, previous, torch.zeros(len(counts), 1, 6),
                                    torch.tensor(counts), None)
        target = torch.zeros_like(nxt)
        magnitudes = torch.zeros_like(previous)
        for i, rank in enumerate(ranks):
            for k in range(rank):
                factor = reference([4. - k], limit)[0]
                magnitudes[i, 0, k, k] = factor
                target[i, 0, k, 5-k] = (-1)**k * factor**2
        assert torch.equal(left.abs(), magnitudes)
        assert torch.equal(stored, target)
        widths.append(stored)
    assert not torch.equal(*widths)
    return dict(vectors=2 * 2 * len(rows), matrices=len(counts) * 2, ranks=ranks, bits=[6, 8])
