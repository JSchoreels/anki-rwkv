"""Bounded comparison of two synthetic four-head Tiny captures. CPU only."""
from hashlib import sha256
from struct import pack

import torch

LIMIT = 128 * 1024**2
FIELDS = ("output", "retained", "split_state", "final_state", *(f"grad{i}" for i in range(6)))
STATES = {"split_state", "final_state"}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def parts(case, block):
    n, k, pad = case["n"], case["k"], case["pad"]
    require(64 <= n <= 65516 and 0 <= pad < (n - 1) % 32 + 1, "tail")
    require(k == ((n - 1) // 32 - 1) * 32 and 0 < k < n - pad, "split")
    require(1 <= block <= 4096, "block")
    cuts = sorted({*range(0, n, block), k, n - pad, n})
    for start, end in zip(cuts, cuts[1:]):
        names = ["output", *(f"grad{i}" for i in range(6))]
        if end <= n - pad:
            names.append("retained")
        if end == k:
            names.append("split_state")
        if end == n:
            names.append("final_state")
        yield start, end, names


def dtype(key):
    return torch.float32 if key in STATES or key == "grad3" else torch.bfloat16


def raw(x):
    return x.view(torch.uint8).reshape(-1)


def binding(case):
    return tuple(case[k] for k in ("inputs", "n", "k", "pad", "seed"))


def compare(case, block, stream, cap=LIMIT):
    """The producer yields one interval with a pair of independently owned captures."""
    require(0 < cap <= LIMIT, "cap")
    hashes = {key: sha256() for key in FIELDS}
    peak = blocks = 0
    for start, end, names in parts(case, block):
        pair = next(stream, None)
        require(pair is not None and len(pair) == 2, "missing")
        storage, size = set(), 0
        for tag, lo, hi, data in pair:
            require((tag, lo, hi) == (binding(case), start, end), "identity")
            require(set(data) == set(names), "fields")
            for key, x in data.items():
                shape = (1, 4, 16, 16) if key in STATES else (1, end - start, 4, 16)
                require(x.device.type == "cpu" and x.shape == shape and x.dtype == dtype(key)
                        and x.is_contiguous(), "layout")
                allocation = x.untyped_storage()
                require(allocation.data_ptr() not in storage, "alias")
                storage.add(allocation.data_ptr())
                require(allocation.nbytes() == x.numel() * x.element_size(), "backing")
                size += allocation.nbytes()
        require(size <= cap, "cap")
        peak = max(peak, size)
        blocks += 1
        left, right = pair[0][3], pair[1][3]
        for key in names:
            a = left[key]
            require(torch.equal(raw(a), raw(right[key])), "bits")
            require(torch.isfinite(a).all().item(), "nonfinite")
            if key.startswith("grad") and start >= case["n"] - case["pad"]:
                require(a.count_nonzero().item() == 0, "padding")
            hashes[key].update(raw(a).numpy())
        if "retained" in left:
            require(torch.equal(raw(left["output"]), raw(left["retained"])), "retention")
        del pair, left, right, data, a, x, allocation
    require(next(stream, None) is None, "extra")
    return dict(blocks=blocks, peak=peak, digests={k: v.hexdigest() for k, v in hashes.items()})


def capture(case, lo, hi, names):
    # All codes are small positive integers exactly representable in BF16.
    fields = {}
    for key in names:
        j = 0 if key == "retained" else FIELDS.index(key)
        if key in STATES:
            values = torch.arange(1024).view(1, 4, 16, 16)
        else:
            values = torch.arange(lo * 64, hi * 64).view(1, hi - lo, 4, 16)
        x = (values % 193 + j + 1).to(dtype(key))
        if key.startswith("grad") and lo >= case["n"] - case["pad"]:
            x.zero_()
        fields[key] = x
    return binding(case), lo, hi, fields


def synthetic(case, block):
    for lo, hi, names in parts(case, block):
        yield (capture(case, lo, hi, names), capture(case, lo, hi, names))


def oracle(case):
    """Small full buffers, scalar encoding independent of block boundaries."""
    result = {}
    keep = case["n"] - case["pad"]
    for j, key in enumerate(FIELDS):
        count = 1024 if key in STATES else 64 * (keep if key == "retained" else case["n"])
        buf = bytearray()
        for i in range(count):
            value = i % 193 + (0 if key == "retained" else j) + 1
            if key.startswith("grad") and i >= keep * 64:
                value = 0
            word = pack("<f", value)
            buf.extend(word if key in ("split_state", "final_state", "grad3") else word[2:])
        result[key] = sha256(buf).hexdigest()
    return result


def faults(case):
    def reject(expected, edit, cap=LIMIT):
        pairs = list(synthetic(case, 32))
        edit(pairs)
        try:
            compare(case, 32, iter(pairs), cap)
        except ValueError as exc:
            if str(exc) != expected:
                raise
            return 1
        raise AssertionError(expected)

    def set_field(i, key, change):
        def modify(pairs):
            m = pairs[i][1][3]
            m[key] = change(m[key], pairs[i][0][3])
        return modify

    def both(i, key, value):
        def modify(pairs):
            for item in pairs[i]:
                item[3][key].view(-1)[0] = value
        return modify

    count = reject("missing", lambda p: p.pop())
    count += reject("identity", lambda p: p.insert(1, p[0]))
    count += reject("identity", lambda p: p.pop(1))
    count += reject("extra", lambda p: p.append(p[-1]))
    count += reject("bits", set_field(0, "output", lambda x, _: x.flip(2)))
    count += reject("alias", set_field(0, "grad0", lambda x, m: m["grad0"]))
    count += reject("layout", set_field(0, "grad3", lambda x, _: x.bfloat16()))
    count += reject("backing", set_field(0, "output", lambda x, _: x.repeat(2, 1, 1, 1)[:1]))
    count += reject("cap", lambda p: None, 1024)
    count += reject("nonfinite", both(-1, "final_state", float("inf")))
    count += reject("retention", both(0, "retained", 99))
    count += reject("padding", both(-1, "grad0", 1))
    count += reject("fields", lambda p: p[-1][1][3].pop("final_state"))
    for name in FIELDS:
        def corrupt(pairs):
            field = next(pair[1][3][name] for pair in pairs if name in pair[1][3])
            raw(field)[-1] ^= 1
        count += reject("bits", corrupt)

    def seam(pairs):
        raw(pairs[1][1][3]["output"])[0] ^= 1

    count += reject("bits", seam)
    return count


def check(cases):
    if not __debug__:
        raise RuntimeError("Assertions required")
    small = dict(inputs="invented", n=133, pad=2, seed=7, k=96)
    reference = oracle(small)
    for width in (17, 32, 127):
        assert compare(small, width, synthetic(small, width))["digests"] == reference
    detected = faults(small)
    assert detected == 24
    results = []
    for case in cases:
        rec = compare(case, 4096, synthetic(case, 4096))
        assert len(rec["digests"]) == 10
        results.append(dict(n=case["n"], **rec))
    return dict(faults=detected, small=3, results=results)
