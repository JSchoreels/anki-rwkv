"""Bind two-pass synthetic receipts to the exact source of both export formats."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from check_session_evidence import reject, require
from check_session_export_roundtrip import TAG, Stream, layouts, reference, shapes, writer
from check_session_muon_map import MASKS
from check_session_pair_pins import DESCRIPTIVE, REQUIRED, bind
from check_session_receipt_bridge import packet
from check_session_weight_guard import PROJECTION, validate


def master(schema, arrays):
    """Fixture format only. Slot order and boundaries come from the trusted inventory."""
    require(arrays.keys() == schema.keys())
    for name, dims in schema.items():
        a = arrays[name]
        require(a.dtype == np.dtype("<f4") and a.shape == dims and np.isfinite(a).all())
    return b"".join(arrays[k].tobytes() for k in sorted(schema))


def export(ops, arrays):
    files = {}
    for fmt, method in (("fp32", "write_f32"), ("w8", "write_int8")):
        out = Stream()
        ops[method](out, arrays)
        files[fmt] = out.getvalue()
    return files


def verify(key, schema, endpoints, row, arrays, files):
    require(row["verified"]["arm"] == key and row["pass"] == 2)
    require(row["mask"] == MASKS[key] and not np.any(arrays[PROJECTION][:, MASKS[key]]))
    raw = master(schema, arrays)
    require(raw == row["weights"] and sha256(raw).hexdigest() == endpoints[key])
    require(set(files) == {"fp32", "w8"})
    for fmt, blob in files.items():
        require(type(blob) is bytes and blob == reference(arrays, fmt)[0])
        require(validate(blob, schema, key, fmt) == MASKS[key])
    return {fmt: sha256(blob).hexdigest() for fmt, blob in files.items()}


def check(issue):
    """issue creates isolated synthetic two-pass records, never live tickets or weights."""
    if not __debug__:
        raise RuntimeError("Assertions required")
    tree = layouts.guard(TAG)
    ops = writer(tree)
    templates = shapes(tree)
    rng = np.random.default_rng(20261221)
    pins = dict.fromkeys(DESCRIPTIVE)
    rows, values, files, earlier = {}, {}, {}, {}
    with TemporaryDirectory(prefix="synthetic-export-") as directory:
        for i, key in enumerate(REQUIRED):
            schema = templates[key.split("-")[0]]
            tensors = {name: rng.integers(-63, 64, size=shape, dtype=np.int32).astype("<f4") / np.float32(32)
                       for name, shape in schema.items()}
            projection = tensors[PROJECTION]
            projection[:, MASKS[key]] = 0
            projection[0, :2] = [2, 0]
            final = master(schema, tensors)
            previous = {**tensors, PROJECTION: projection.copy()}
            previous[PROJECTION][0, 0] = 3
            first = master(schema, previous)
            pin, reader, read = issue(Path(directory) / key / "root", key, i, {1: first, 2: final})
            verified = reader()
            complete, launch, start, weights = read()
            require(json.loads(complete)["evidence"]["passes"][0]["master"] == sha256(first).hexdigest())
            rows[key] = packet(key, verified, complete, launch, start, weights, pin)
            pins[key], values[key], earlier[key] = pin, tensors, previous
            files[key] = export(ops, tensors)
    endpoints, optional = bind(pins, rows)
    require(not optional and tuple(endpoints) == REQUIRED)
    receipts = {}
    rejected = 0
    for key in REQUIRED:
        group = [k for k in REQUIRED if k.split("-")[0] == key.split("-")[0]]
        other = group[group.index(key)-1]
        schema = templates[key.split("-")[0]]
        row, source, pair = rows[key], values[key], files[key]
        receipts[key] = verify(key, schema, endpoints, row, source, pair)
        require(pair["w8"] != files[other]["w8"] and pair["fp32"] != files[other]["fp32"])
        # A tiny active-column change leaves W8 unchanged and still obeys the mask.
        hidden = {**source, PROJECTION: source[PROJECTION].copy()}
        hidden[PROJECTION][0, 1] = np.float32(2**-20)
        collision = export(ops, hidden)
        require(collision["w8"] == pair["w8"] and collision["fp32"] != pair["fp32"])
        masked = {**source, PROJECTION: source[PROJECTION].copy()}
        masked[PROJECTION][0, 25] = np.float32(2**-20)
        require(export(ops, masked)["w8"] == pair["w8"])
        faults = [
            (rows[other], values[other], files[other]),
            (row, source, {**pair, "w8": files[other]["w8"]}),
            (row, source, {**pair, "fp32": files[other]["fp32"]}),
            (row, earlier[key], export(ops, earlier[key])),
            (row, hidden, collision),
            (row, masked, pair),
            (dict(row, mask=rows[other]["mask"]), source, pair),
            (dict(row, weights=master(schema, hidden)), hidden, collision),
        ]
        for proposed in faults:
            reject(verify, key, schema, endpoints, *proposed)
            rejected += 1
    require(layouts.guard(TAG) == tree)
    return dict(bound=len(receipts), files=sum(map(len, receipts.values())), rejected=rejected,
                active_collisions=len(receipts), disabled_collisions=len(receipts), real_weights=None)
