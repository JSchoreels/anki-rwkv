"""Audit optimizer ownership from storage-free parameter metadata. No checkpoint I/O."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

REV = "5bacb65424d4a5b2c7995c5e2138ad1836fb797c"
ROOT = Path(__file__).resolve().parents[1]
TREE = ROOT.parent / "wt" / "sm226-run"
MASKS = {
    "SM238-NONE": [22, 24, 25, 26, 27, 28, 29],
    "SM238-HISTORY": [22, 24, 25, 26, 27],
    "SM238-GAP": [22, 25, 26, 27, 28, 29],
    "SM238-BOTH": [22, 25, 26, 27],
    "SM239-NONE": [22, 24, 25, 26, 27, 28, 29],
    "SM239-HISTORY": [22, 24, 25, 26, 27],
}


def guard():
    def git(*args):
        return subprocess.check_output(["git", "-C", str(TREE), *args], text=True).strip()

    if not __debug__ or git("rev-parse", "HEAD") != REV:
        raise RuntimeError("Trainer revision mismatch")
    if git("status", "--porcelain", "--", "scripts", "rwkv", "expertium"):
        raise RuntimeError("Unpinned trainer edits")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU only")


def ownership(master, optimizer):
    """Match the two separate state_dict index spaces to an ordered external name map."""
    import torch

    names = {id(p): name for name, p in master.named_parameters()}
    assert len(names) == len(set(names.values()))
    owners = {}
    counts = {}
    state = optimizer.state_dict()
    assert set(state) == {"adamw", "muon"}
    for kind in ("adamw", "muon"):
        groups = getattr(optimizer, kind).param_groups
        saved = state[kind]
        assert not saved["state"]
        counts[kind] = 0
        for group, (actual, encoded) in enumerate(zip(groups, saved["param_groups"], strict=True)):
            for position, (param, slot) in enumerate(zip(actual["params"], encoded["params"], strict=True)):
                assert param.is_meta and param.dtype == torch.float32 and param.grad is None
                key = kind, slot
                assert key not in owners
                owners[key] = (group, position, names[id(param)], tuple(param.shape), str(param.dtype))
                counts[kind] += param.numel()
    assert len(owners) == len(names) and {v[2] for v in owners.values()} == set(names.values())
    assert all(counts.values())
    return owners, counts


def sentinel_checks(first, second):
    # Independent name sentinels detect an incorrect association even if layout and dtype match.
    tags = {slot: value[2] for slot, value in first.items()}

    def matches(candidate):
        return candidate.keys() == second.keys() and all(
            candidate[k] == owner[2] for k, owner in second.items())

    assert first == second and matches(tags)
    for kind in ("adamw", "muon"):
        seen = {}
        for slot, (group, _, _, shape, dtype) in first.items():
            if slot[0] != kind:
                continue
            identity = group, shape, dtype
            if identity in seen:
                other = seen[identity]
                swapped = tags.copy()
                swapped[slot], swapped[other] = swapped[other], swapped[slot]
                assert not matches(swapped)
                break
            seen[identity] = slot
        else:
            raise ValueError("No matching negative control for " + kind)


def check():
    guard()
    os.environ.update(SM179_INPUTS="session", PYTORCH_JIT="0", RWKV_NO_JIT="1")
    sys.path.insert(0, str(TREE))
    import torch
    from expertium.variants import build
    from scripts.expertium_options import make_optimizer

    torch.set_num_threads(1)
    for namespace in ("scripts", "rwkv", "expertium"):
        for name, module in tuple(sys.modules.items()):
            if name.startswith(namespace + ".") and getattr(module, "__file__", None):
                assert Path(module.__file__).resolve().is_relative_to(TREE.resolve()), name

    def layout(spec):
        with torch.device("meta"):
            master = build(spec).float()
        assert master.card_features_dim == 98 and list(master.zero_features) == spec["zero_features"]
        assert all(p.is_meta for p in master.parameters())
        return ownership(master, make_optimizer("expertium-iter53", master))

    reports = {}
    for key, mask in MASKS.items():
        small = key.startswith("SM238")
        size = "Small" if small else "Tiny"
        base = "w64" if small else "w64-c1-d2p1u1"
        first, counts = layout(dict(base=base, zero_features=mask.copy()))
        second, restored = layout(dict(base=base, zero_features=mask.copy()))
        assert counts == restored and sum(counts.values()) == (332279 if small else 185825)
        sentinel_checks(first, second)
        digest = hashlib.sha256(json.dumps(list(first.items())).encode()).hexdigest()
        report = dict(groups=counts, tensors=len(first), digest=digest)
        assert reports.setdefault(size, report) == report
    guard()
    assert not torch.cuda.is_initialized()
    return dict(arms=len(MASKS), layouts=2*len(MASKS), rejected=2*len(MASKS), sizes=reports)


if __name__ == "__main__":
    print(check())
