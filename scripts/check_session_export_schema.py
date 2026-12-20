"""Derive structural export schemas from isolated meta models. No checkpoint I/O."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PINS = {
    "sm226-run": "5bacb65424d4a5b2c7995c5e2138ad1836fb797c",
    "sm195-run": "7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090",
}


def guard(tag):
    tree = (ROOT.parent / "wt" / tag).resolve()

    def git(*args):
        return subprocess.check_output(["git", "-C", str(tree), *args], text=True).strip()

    if not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU and assertions required")
    if git("rev-parse", "HEAD") != PINS[tag] or git("status", "--porcelain", "--", "scripts", "rwkv", "expertium"):
        raise RuntimeError("Unpinned tree")
    return tree


def inventory(model):
    params = dict(model.named_parameters(remove_duplicate=False))
    buffers = dict(model.named_buffers(remove_duplicate=False))
    state = model.state_dict()
    assert not params.keys() & buffers.keys()
    assert params.keys() <= state.keys() <= params.keys() | buffers.keys()
    assert all(t.is_meta for group in (params, buffers, state) for t in group.values())
    entries = {}
    for name, tensor in state.items():
        role = "parameter" if name in params else "buffer"
        w8 = name.endswith(".weight") and tensor.ndim == 2
        entries[name] = [list(tensor.shape), str(tensor.dtype), role, w8]
    return dict(entries=entries, buffers={
        name: [list(t.shape), str(t.dtype), name in state] for name, t in buffers.items()})


def child(tag, masks):
    tree = guard(tag)
    assert Path.cwd().resolve() == tree and sys.flags.isolated
    sys.path.insert(0, str(tree))
    import torch
    from expertium.variants import build

    torch.set_num_threads(1)
    result = {}
    for arm, mask in masks.items():
        small = arm.startswith("SM238")
        spec = dict(base="w64" if small else "w64-c1-d2p1u1", zero_features=mask.copy())
        with torch.device("meta"):
            model = build(spec).float()
        assert model.card_features_dim == 98 and list(model.zero_features) == mask
        assert sum(p.numel() for p in model.parameters()) == (332279 if small else 185825)
        result[arm] = inventory(model)
    for name, module in tuple(sys.modules.items()):
        if name.split(".")[0] in ("scripts", "rwkv", "expertium") and getattr(module, "__file__", None):
            assert Path(module.__file__).resolve().is_relative_to(tree), name
    assert not torch.cuda.is_initialized() and guard(tag) == tree
    print("INVENTORY " + json.dumps(result), flush=True)


def schema(record):
    """Provide the shape tuples expected by check_session_weight_guard.validate."""
    return {name: tuple(row[0]) for name, row in record["entries"].items()}


def require_same(expected, actual):
    if expected != actual:
        raise ValueError("Incompatible export inventory")


def compare():
    from check_session_muon_map import MASKS
    from check_session_weight_guard import KEEP, PROJECTION

    assert MASKS.keys() == KEEP.keys() and len(KEEP) == 6
    for arm, keep in KEEP.items():
        assert MASKS[arm] == sorted({22} | (set(range(24, 30)) - set(keep)))
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("SM", "RWKV", "GPU_", "EXPERTIUM_", "PYTHONPATH"))}
    env.update(SM179_INPUTS="session", PYTORCH_JIT="0", RWKV_NO_JIT="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    reports = []
    for tag in PINS:
        proc = subprocess.run([sys.executable, "-I", "-B", str(Path(__file__).resolve()), tag],
                              input=json.dumps(MASKS), stdout=subprocess.PIPE,
                              cwd=guard(tag), env=env, text=True, check=True)
        line, = [s for s in proc.stdout.splitlines() if s.startswith("INVENTORY ")]
        data = json.loads(line[len("INVENTORY "):])
        assert data.keys() == MASKS.keys()
        reports.append(data)
    first, second = reports
    require_same(first, second)
    for arm, record in first.items():
        require_same(first[arm.split("-")[0] + "-NONE"], record)
        shape = schema(record)[PROJECTION]
        assert len(shape) == 2 and shape[1] == 98 and record["entries"][PROJECTION][3]
    return first


def check():
    from check_session_weight_guard import PROJECTION

    rows = compare()
    rejected = 0
    sizes = {}
    for arm, expected in rows.items():
        small = arm.startswith("SM238")
        other = rows["SM239-NONE" if small else "SM238-NONE"]
        bare, missing, encoding = (deepcopy(expected) for _ in range(3))
        bare["entries"][PROJECTION][0][1] = 92
        del missing["entries"][PROJECTION]
        encoding["entries"][PROJECTION][3] = False
        for wrong in (other, bare, missing, encoding):
            try:
                require_same(expected, wrong)
            except ValueError:
                rejected += 1
            else:
                raise RuntimeError("Missed inventory fault")
        entries = expected["entries"]
        sizes["Small" if small else "Tiny"] = dict(
            tensors=len(entries), buffers=len(expected["buffers"]), w8=sum(r[3] for r in entries.values()),
            sha256=hashlib.sha256(json.dumps(expected, sort_keys=True).encode()).hexdigest())
    return dict(arms=len(rows), revisions=len(PINS), rejected=rejected, sizes=sizes, verdict=None)


if __name__ == "__main__":
    tag, = sys.argv[1:]
    child(tag, json.load(sys.stdin))
