"""Synthetic Small two-pass receipts and masked in-memory FP32 and W8 containers."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from check_session_evidence import reject, require
from check_session_export_bind import export, master
from check_session_export_roundtrip import TAG, layouts, reference, shapes, writer
from check_session_muon_map import MASKS
from check_session_receipt_bridge import packet
from check_session_weight_guard import MAGIC, PROJECTION, validate


def cleared(source):
    copy = {**source, PROJECTION: source[PROJECTION].copy()}
    copy[PROJECTION][:, 22] = 0
    return copy


def derive(ops, source):
    """Use the pinned writer, changing only the preset codes after row quantization."""
    codes = bytearray(export(ops, source)["w8"])
    pos = len(MAGIC["w8"]) + 4
    for _ in source:
        size = int.from_bytes(codes[pos:pos + 2], "little")
        pos += 2
        name = codes[pos:pos + size].decode()
        pos += size
        kind, rank = codes[pos:pos + 2]
        pos += 2 + 4 * rank
        array = source[name]
        if kind:
            pos += 4 * array.shape[0]
        if name == PROJECTION:
            require(kind == 1 and array.shape[1] == 98)
            for i in range(array.shape[0]):
                codes[pos + i * 98 + 22] = 0
            break
        pos += array.size if kind else array.nbytes
    else:
        raise ValueError("Missing projection")
    return dict(fp32=export(ops, cleared(source))["fp32"], w8=bytes(codes))


def expected(source):
    """Reconstruct independently from tensor shapes, original scales and active codes."""
    blob = reference(source, "w8")[0]
    offset = len(MAGIC["w8"]) + 4
    for name, a in source.items():
        offset += 4 + len(name.encode()) + 4 * a.ndim
        if name == PROJECTION:
            scales = (np.abs(a).max(1) / np.float32(127)).astype("<f4")
            scales[scales == 0] = 1
            q = np.rint(a / scales[:, None]).clip(-127, 127).astype("i1")
            require(blob[offset:offset + scales.nbytes] == scales.tobytes())
            offset += scales.nbytes
            require(blob[offset:offset + q.size] == q.tobytes())
            q[:, 22] = 0
            blob[offset:offset + q.size] = q.tobytes()
            masked = {**source, name: np.concatenate(
                (a[:, :22], np.zeros_like(a[:, 22:23]), a[:, 23:]), axis=1)}
            return dict(fp32=bytes(reference(masked, "fp32")[0]), w8=bytes(blob))
        offset += (4 * a.shape[0] + a.size if a.ndim == 2 and name.endswith(".weight")
                   else a.nbytes)
    raise ValueError("Missing projection")


def check_disabled(key, source):
    require(not np.any(source[PROJECTION][:, [i for i in MASKS[key] if i != 22]]))


def verify(key, schema, pin, first, row, source, files):
    require(row["size"] == "Small" and row["verified"]["arm"] == key)
    require(row["mask"] == MASKS[key] and row["pass"] == 2)
    require(row["verified"]["ticket"] == pin["ticket"] and row["verified"]["verified_passes"] == 2)
    require(sha256(row["complete"]).hexdigest() == pin["receipt"] == row["verified"]["receipt"])
    doc = json.loads(row["complete"])
    require(doc["ticket"] == pin["ticket"])
    passes = doc["evidence"]["passes"]
    require(len(passes) == 2 and passes[0]["master"] == first != pin["endpoint"])
    require(passes[1]["master"] == pin["endpoint"] == sha256(row["weights"]).hexdigest())
    require(tuple(source) == tuple(schema) and master(schema, source) == row["weights"])
    check_disabled(key, source)
    require(files == expected(source))
    for fmt, blob in files.items():
        require(type(blob) is bytes and validate(blob, schema, key, fmt) == MASKS[key])


def check(issue):
    tree = layouts.guard(TAG)
    ops = writer(tree)
    schema = shapes(tree)["SM238"]
    rng = np.random.default_rng(20261222)
    cases = {}
    with TemporaryDirectory(prefix="mask-fixture-") as directory:
        for i, key in enumerate(k for k in MASKS if k.startswith("SM238-")):
            source = {name: rng.integers(-63, 64, size=dims, dtype=np.int32).astype("<f4") / np.float32(32)
                      for name, dims in schema.items()}
            a = source[PROJECTION]
            a[:, MASKS[key]] = 0
            a[:, 22] = 1
            a[0, 22], a[0, 0] = -8, 1
            previous = {**source, PROJECTION: a.copy()}
            previous[PROJECTION][0, 0] = 2
            first, final = master(schema, previous), master(schema, source)
            pin, reader, read = issue(Path(directory) / key / "root", key, i, {1: first, 2: final})
            row = packet(key, reader(), *read(), pin)
            cases[key] = pin, sha256(first).hexdigest(), row, source, previous, derive(ops, source)
    count = 0
    for i, (key, (pin, first, row, source, previous, files)) in enumerate(cases.items()):
        verify(key, schema, pin, first, row, source, files)
        other = cases[list(cases)[i - 1]]
        raw = export(ops, source)
        rescaled = export(ops, cleared(source))
        require(rescaled["w8"] != files["w8"] and rescaled["fp32"] == files["fp32"])
        hidden = {**source, PROJECTION: source[PROJECTION].copy()}
        hidden[PROJECTION][0, 25] = np.float32(2**-20)
        require(derive(ops, hidden)["w8"] == files["w8"])
        reject(check_disabled, key, hidden)
        count += 1
        changed = derive(ops, previous)
        require(all(changed[fmt] != files[fmt] for fmt in files))
        faults = [
            (first, row, source, rescaled),
            (first, row, source, dict(files, fp32=raw["fp32"])),
            (first, row, source, dict(files, w8=raw["w8"])),
            (first, row, source, dict(files, fp32=changed["fp32"])),
            (first, row, source, dict(files, w8=changed["w8"])),
            (first, row, hidden, files),
            (first, other[2], other[3], other[5]),
            (first, dict(row, mask=other[2]["mask"]), source, files),
            (first, dict(row, **{"pass": 1}), source, files),
            (first, row, previous, changed),
            (pin["endpoint"], row, source, files),
        ]
        for args in faults:
            reject(verify, key, schema, pin, *args)
            count += 1
    require(layouts.guard(TAG) == tree)
    return dict(arms=len(cases), files=2 * len(cases), rejected=count, real_weights=None)
