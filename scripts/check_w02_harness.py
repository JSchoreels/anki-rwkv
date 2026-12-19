"""Pair CPU captures of wide normalization results. No normalization calls."""

from hashlib import sha256

import torch


NATIVE = ("native_forward", "native_dx", "native_affine")
WIDE = ("native_forward", "native_dx", "wide_chains", "wide_tree")


def spec(case):
    n = case["n"]
    dtype = {"torch.float32": torch.float32, "torch.bfloat16": torch.bfloat16}[case["precision"]]
    if n < 1 or n > 102600 or case["path"] != ("wide" if n > 128 else "native"):
        raise ValueError("case")
    shapes = dict(output=(n, 64), dx=(n, 64), dweight=(64,), dbias=(64,))
    return (n, case["precision"], case["inputs"]), dtype, shapes


def bits(tensor):
    return tensor.detach().view(torch.uint8).reshape(-1)


def check_field(key, left, right):
    if not torch.equal(bits(left), bits(right)):
        raise ValueError(f"{key} bits")
    if not torch.isfinite(left).all():
        raise ValueError(f"{key} nonfinite")


def compare(case, reference, candidate):
    identity, dtype, shapes = spec(case)
    routes = (NATIVE, WIDE if case["n"] > 128 else NATIVE)
    stores = set()
    size = 0
    for (name, packet), route in zip((("reference", reference), ("candidate", candidate)),
                                     routes, strict=True):
        if packet[:3] != (name, identity, route):
            raise ValueError("capture binding")
        fields = packet[3]
        if fields.keys() != shapes.keys():
            raise ValueError("fields")
        for key, shape in shapes.items():
            x = fields[key]
            if x.device.type != "cpu" or x.shape != shape or x.dtype != dtype or not x.is_contiguous():
                raise ValueError(f"{key} layout")
            allocation = x.untyped_storage()
            if allocation.data_ptr() in stores:
                raise ValueError(f"{key} alias")
            stores.add(allocation.data_ptr())
            size += allocation.nbytes()
    if size > 128 * 1024**2:
        raise ValueError("capture storage")
    digests = {}
    for key in shapes:
        left, right = reference[3][key], candidate[3][key]
        check_field(key, left, right)
        digests[key] = sha256(bits(left).numpy()).hexdigest()
    return dict(storage_bytes=size, digests=digests)


def dry_run(case):
    identity, dtype, shapes = spec(case)
    route = WIDE if case["n"] > 128 else NATIVE

    def invented():
        return {key: torch.full(shape, float(i), dtype=dtype, device="cpu")
                for i, (key, shape) in enumerate(shapes.items(), 1)}

    left = ("reference", identity, NATIVE, invented())
    right = ("candidate", identity, route, invented())
    result = compare(case, left, right)
    detected = 0

    def reject(expected, function, *args):
        nonlocal detected
        try:
            function(*args)
        except ValueError as exc:
            if str(exc) != expected:
                raise
            detected += 1
        else:
            raise AssertionError(f"missed {expected}")

    for key, x in right[3].items():
        raw = bits(x)
        for offset in (0, len(raw) - x.element_size()):
            raw[offset] ^= 1
            reject(f"{key} bits", check_field, key, left[3][key], x)
            raw[offset] ^= 1
    reject("capture binding", compare, case, right, left)
    reject("capture binding", compare, case, left,
           ("candidate", identity, NATIVE if route == WIDE else WIDE, right[3]))
    reject("capture binding", compare, case, left, ("candidate", (), route, right[3]))
    reject("output alias", compare, case, left, (*right[:3], left[3]))
    reject("dx layout", compare, case, left, (*right[:3], dict(right[3], dx=right[3]["dx"][:-1])))
    wrong = torch.zeros(64, dtype=torch.float32 if dtype == torch.bfloat16 else torch.bfloat16)
    reject("dbias layout", compare, case, left, (*right[:3], dict(right[3], dbias=wrong)))
    left[3]["dbias"][0] = right[3]["dbias"][0] = float("inf")
    reject("dbias nonfinite", check_field, "dbias", left[3]["dbias"], right[3]["dbias"])
    left[3]["dbias"][0] = right[3]["dbias"][0] = 4
    if compare(case, left, right) != result:
        raise AssertionError("fault restoration")
    return dict(n=case["n"], precision=case["precision"], inputs=case["inputs"],
                route=case["path"], faults=detected, **result)
