"""Dry run of long Tiny result collection. No recurrence or device kernels."""

from hashlib import sha256

import torch


def layout(case):
    n, pad = case["n"], case["pad"]
    if not (64 <= n <= 65516 and 0 <= pad < (n-1) % 32 + 1):
        raise ValueError("tail")
    if case["k"] != ((n-1)//32 - 1)*32:
        raise ValueError("split")
    full = (1, n, 1, 16)
    state = (1, 1, 16, 16)
    fields = {
        "output": (full, torch.bfloat16),
        "retained": ((1, n-pad, 1, 16), torch.bfloat16),
        "split_state": (state, torch.float32),
        "final_state": (state, torch.float32),
    }
    for i in range(6):
        fields[f"grad{i}"] = (full, torch.float32 if i == 3 else torch.bfloat16)
    return fields


def raw(tensor):
    return tensor.detach().view(torch.uint8).reshape(-1)


def compare(case, reference, candidate):
    """Check CPU captures against one trusted fixture. Return per-field digests."""
    plan = layout(case)
    binding = tuple(case[k] for k in ("inputs", "n", "k", "pad", "seed"))
    captures = (reference, candidate)
    storage = set()
    size = 0
    for identity, fields in captures:
        if identity != binding or fields.keys() != plan.keys():
            raise ValueError("capture identity")
        for key, (shape, dtype) in plan.items():
            x = fields[key]
            if x.device.type != "cpu" or x.shape != shape or x.dtype != dtype or not x.is_contiguous():
                raise ValueError(f"{key} layout")
            allocation = x.untyped_storage()
            if allocation.data_ptr() in storage:
                raise ValueError(f"{key} aliased storage")
            storage.add(allocation.data_ptr())
            size += allocation.nbytes()
    if size > 128 * 1024**2:
        raise ValueError("storage cap")
    out = {}
    for key in plan:
        left, right = (capture[1][key] for capture in captures)
        if not torch.equal(raw(left), raw(right)):
            raise ValueError(f"{key} bits")
        if not torch.isfinite(left).all():
            raise ValueError(f"{key} nonfinite")
        if key.startswith("grad") and left[:, case["n"]-case["pad"]:].count_nonzero():
            raise ValueError(f"{key} padding")
        out[key] = sha256(raw(left).numpy()).hexdigest()
    if not torch.equal(raw(reference[1]["output"][:, :case["n"]-case["pad"]]),
                       raw(reference[1]["retained"])):
        raise ValueError("retention")
    return dict(storage_bytes=size, digests=out)


def dry_run(case):
    plan = layout(case)
    binding = tuple(case[k] for k in ("inputs", "n", "k", "pad", "seed"))
    n = case["n"]
    keep = n - case["pad"]

    def invented():
        fields = {}
        for j, (key, (shape, dtype)) in enumerate(plan.items()):
            x = torch.full(shape, float(j+1), dtype=dtype, device="cpu")
            if key.startswith("grad"):
                x[:, keep:] = 0
            fields[key] = x
        fields["output"][:, 1::2] *= -1
        fields["retained"].copy_(fields["output"][:, :keep])
        return binding, fields

    left, right = invented(), invented()
    result = compare(case, left, right)
    detected = 0

    def reject(candidate, expected):
        nonlocal detected
        try:
            compare(case, left, candidate)
        except ValueError as exc:
            if str(exc) != expected:
                raise
            detected += 1
        else:
            raise AssertionError(f"missed {expected}")

    for key, x in right[1].items():
        view = raw(x)
        for position in (0, len(view) - x.element_size()):
            view[position] ^= 1
            reject(right, f"{key} bits")
            view[position] ^= 1
    reject((binding[:-1] + (-1,), right[1]), "capture identity")
    reject((binding, dict(right[1], grad0=right[1]["grad0"][:, case["k"]:])), "grad0 layout")
    reject((binding, dict(right[1], grad3=right[1]["grad3"].bfloat16())), "grad3 layout")
    reject((binding, dict(right[1], grad0=left[1]["grad0"])), "grad0 aliased storage")
    for pair in (left, right):
        raw(pair[1]["retained"])[0] ^= 1
    reject(right, "retention")
    for pair in (left, right):
        raw(pair[1]["retained"])[0] ^= 1
        pair[1]["final_state"].flatten()[0] = float("inf")
    reject(right, "final_state nonfinite")
    for pair in (left, right):
        pair[1]["final_state"].flatten()[0] = 4
    if keep < n:
        right[1]["grad0"][:, -1] = -0.0
        reject(right, "grad0 bits")
        for pair in (left, right):
            pair[1]["grad0"][:, -1] = 1
        reject(right, "grad0 padding")
        for pair in (left, right):
            pair[1]["grad0"][:, -1] = 0
    if compare(case, left, right) != result:
        raise AssertionError("fault restoration")
    return dict(n=n, inputs=case["inputs"], faults=detected, **result)
