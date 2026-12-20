"""Validate expanded Tiny state arrays against the archived structural fingerprint.

The fixture uses one isolated, storage-free template and invented CPU arrays.
No model execution, real checkpoint I/O or changes to the training packet.
"""
from hashlib import sha256
import json
from math import prod
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

if __name__ == "__main__" and sys.flags.isolated:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import check_session_export_schema as layouts
from check_sm240_identity import WEIGHT, verify_arm


TINY = "c10cd94cbbc642b6526e598c303e771e90e1a879788478cfbd78784c54c7f634"
TAG = "sm226-run"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def fingerprint(entries):
    data = json.dumps(dict(entries=entries, buffers={}), sort_keys=True).encode()
    return sha256(data).hexdigest()


def verify(arm, arrays):
    """For independently authenticated, CPU-decoded FP32 states only."""
    require(isinstance(arrays, dict) and len(arrays) == 210 and WEIGHT in arrays, "tensor set")
    entries = {}
    for key, value in arrays.items():
        require(type(key) is str and type(value) is np.ndarray and value.dtype == np.float32,
                "invalid tensor type")
        entries[key] = [list(value.shape), "torch.float32", "parameter",
                        key.endswith(".weight") and value.ndim == 2]
    require(entries[WEIGHT][0] == [128, 105], "projection")
    require(sum(v.size for v in arrays.values()) == 186721, "element count")
    expanded = fingerprint(entries)
    # Reverse only the seven-column expansion on metadata, never on actual arrays.
    entries[WEIGHT][0] = [128, 98]
    require(fingerprint(entries) == TINY, "inventory mismatch")
    verify_arm(arm, arrays)  # includes the finite-value check across all tensors
    return expanded


def template():
    """Construct only the new 105-input specification in an isolated interpreter."""
    tree = layouts.guard(TAG)
    require(sys.flags.isolated and Path.cwd().resolve() == tree, "isolation")
    sys.path.insert(0, str(tree))
    import torch
    from expertium.variants import build

    torch.set_num_threads(1)
    with torch.device("meta"):
        tiny = build("w64-c1-d2p1u1").float()
        layer = tiny.features2card[0]
        require(list(tiny.zero_features) == [22] and layer.in_features == 98, "Tiny inputs")
        tiny.features2card[0] = torch.nn.Linear(105, layer.out_features)
    record = layouts.inventory(tiny)
    require(not record["buffers"] and not torch.cuda.is_initialized(), "unexpected state")
    for name, module in tuple(sys.modules.items()):
        if name.split(".")[0] in ("rwkv", "expertium") and getattr(module, "__file__", None):
            require(Path(module.__file__).resolve().is_relative_to(tree), "unpinned import")
    require(layouts.guard(TAG) == tree, "source drift")
    print("EXPANDED " + json.dumps(record))


def check():
    tree = layouts.guard(TAG)
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("SM", "RWKV", "GPU_", "EXPERTIUM_", "PYTHONPATH"))}
    env.update(SM179_INPUTS="session", PYTORCH_JIT="0", RWKV_NO_JIT="1")
    proc = subprocess.run([sys.executable, "-I", "-B", str(Path(__file__).resolve()), "template"],
                          cwd=tree, env=env, text=True, stdout=subprocess.PIPE, check=True)
    line, = [s for s in proc.stdout.splitlines() if s.startswith("EXPANDED ")]
    entries = json.loads(line[len("EXPANDED "):])["entries"]
    require(all(v[1:3] == ["torch.float32", "parameter"] for v in entries.values()), "dtype")
    require(sum(prod(v[0]) for v in entries.values()) == 186721, "expanded size")
    base = {name: np.zeros(row[0], dtype=np.float32) for name, row in entries.items()}
    expanded = fingerprint(entries)
    states = {}
    for arm, cols in zip("ABCD", [[], [98, 99, 100], [101], [102, 103, 104]]):
        state = base.copy()
        state[WEIGHT] = base[WEIGHT].copy()
        for col in cols:
            state[WEIGHT][-1, col] = 0.125
        require(verify(arm, state) == expanded, "wrong expanded schema")
        states[arm] = state

    rejected = []
    def reject(name, state):
        try:
            verify("A", state)
        except ValueError:
            rejected.append(name)
        else:
            raise AssertionError(name)

    key = "features2card.3.weight"
    matrix = base[key]
    require(matrix.shape == (64, 128), "second layer")
    incomplete = base.copy()
    del incomplete[key]
    reject("missing", incomplete)
    reject("extra", {**base, "extra": matrix})
    reject("renamed", {**incomplete, "renamed.weight": matrix})
    reject("transposed", {**base, key: matrix.T})
    reject("wrong dtype", {**base, key: matrix.astype(np.float16)})
    reject("nonfinite", {**base, key: np.full_like(matrix, np.nan)})
    reject("old width", {**base, WEIGHT: base[WEIGHT][:, :98]})
    reject("wrong arm", states["D"])
    reject("wrong shape swap", {**base, key: base[WEIGHT], WEIGHT: matrix})
    # An equal-shape exchange changes bytes, not the structural fingerprint.
    left, right = "features2card.0.bias", "features2card.2.bias"
    marked = {**base, left: np.ones_like(base[left])}
    swapped = {**marked, left: marked[right], right: marked[left]}
    require(not np.array_equal(marked[left], swapped[left]), "vacuous swap")
    require(verify("A", marked) == verify("A", swapped) == expanded, "swap control")
    return dict(synthetic=True, tensors=len(entries), parameters=186721, arms=len(states),
                original=TINY, expanded=expanded, rejected=rejected, same_shape_ambiguous=True)


if __name__ == "__main__":
    if sys.argv[1:] != ["template"] or not sys.flags.isolated:
        raise SystemExit("isolated template only")
    template()
