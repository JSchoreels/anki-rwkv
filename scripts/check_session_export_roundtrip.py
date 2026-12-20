"""Exercise pinned weight writers on invented, full-size arrays in memory."""
import ast
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np

import check_session_export_schema as layouts
from check_session_muon_map import MASKS
from check_session_weight_guard import KEEP, MAGIC, PROJECTION, validate
from check_session_evidence import reject, require

TAG = "sm195-run"
SOURCE = "fcfa1fd8b82a7dda35776feeebd75217e7450c44"
DIGESTS = {
    "SM238": "2f8d000ba50379e5c424f75f34d82aa0a253669c1bfaf2515a185a8de4c2ea8e",
    "SM239": "c10cd94cbbc642b6526e598c303e771e90e1a879788478cfbd78784c54c7f634",
}


class Stream(io.BytesIO):
    def __exit__(self, *exc):
        return False

    def read_bytes(self):
        return self.getvalue()


def writer(tree):
    # Compile only the pinned serialization functions. All paths are in-memory streams.
    src = subprocess.check_output(["git", "-C", str(tree), "show",
                                   layouts.PINS[TAG] + ":scripts/small_model_export.py"])
    assert hashlib.sha1(b"blob " + str(len(src)).encode() + b"\0" + src).hexdigest() == SOURCE
    names = {"_header", "write_f32", "quantize_rows_int8", "int8_names", "write_int8", "read_weights"}
    env = dict(np=np, struct=struct, open=lambda stream, mode: stream, Path=lambda stream: stream)
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) in {"F32_MAGIC", "I8_MAGIC"}:
            env[node.targets[0].id] = ast.literal_eval(node.value)
        if isinstance(node, ast.FunctionDef) and node.name in names:
            exec(compile(ast.Module(body=[node], type_ignores=[]), SOURCE, "exec"), env)
    assert names <= env.keys()
    return env


def shapes(tree):
    # Regenerate only the two size templates from the scorer. Trust the independently
    # recorded fingerprints, never a schema inferred from the emitted bytes.
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("SM", "RWKV", "GPU_", "EXPERTIUM_", "PYTHONPATH"))}
    env.update(SM179_INPUTS="session", PYTORCH_JIT="0", RWKV_NO_JIT="1")
    masks = {k + "-NONE": MASKS[k + "-NONE"] for k in DIGESTS}
    proc = subprocess.run([sys.executable, "-I", "-B", str(Path(layouts.__file__).resolve()), TAG],
                          input=json.dumps(masks), cwd=tree, env=env, stdout=subprocess.PIPE,
                          text=True, check=True)
    line, = [s for s in proc.stdout.splitlines() if s.startswith("INVENTORY ")]
    data = json.loads(line[len("INVENTORY "):])
    result = {}
    for family, digest in DIGESTS.items():
        row = data[family + "-NONE"]
        assert hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest() == digest
        result[family] = layouts.schema(row)
    return result


def reference(arrays, fmt):
    # Independent byte count and canonical little-endian layout, including each row scale.
    size = len(MAGIC[fmt]) + 4
    expected = bytearray(MAGIC[fmt] + struct.pack("<I", len(arrays)))
    decoded = {}
    for name, a in arrays.items():
        key = name.encode("utf8")
        quant = fmt == "w8" and a.ndim == 2 and name.endswith(".weight")
        size += 2 + len(key) + (fmt == "w8") + 1 + 4 * a.ndim
        expected.extend(struct.pack("<H", len(key)) + key)
        if fmt == "w8":
            expected.append(int(quant))
        expected.append(a.ndim)
        expected.extend(struct.pack("<" + "I" * a.ndim, *a.shape))
        if quant:
            scales = (np.maximum(a.max(1), -a.min(1)).astype(np.float64) / 127).astype("<f4")
            scales[scales == 0] = 1
            codes = np.rint(a / scales[:, None]).clip(-127, 127).astype("i1")
            expected.extend(scales.tobytes() + codes.tobytes())
            decoded[name] = codes.astype("<f4") * scales[:, None]
            size += 4 * a.shape[0] + a.size
        else:
            expected.extend(a.tobytes())
            decoded[name] = a
            size += 4 * a.size
    assert len(expected) == size
    return expected, decoded


def bind(actual_arm, issued_arm, arrays):
    # The issuer's identity is supplied separately and must be trusted by the caller.
    require(actual_arm == issued_arm and not np.any(arrays[PROJECTION][:, MASKS[issued_arm]]))


def check():
    if not __debug__:
        raise RuntimeError("Assertions required")
    tree = layouts.guard(TAG)
    ops = writer(tree)
    templates = shapes(tree)
    sizes = {}
    valid = hidden = ambiguous = 0
    rng = np.random.default_rng(20261220)
    for arm in KEEP:
        family = arm.split("-")[0]
        schema = templates[family]
        arrays = {k: rng.integers(-8192, 8193, size=dims, dtype=np.int32).astype("<f4") / np.float32(4096)
                  for k, dims in schema.items()}
        projection = arrays[PROJECTION]
        projection[:, MASKS[arm]] = 0
        projection[0, :] = 0
        projection[1, 0] = 2
        bind(arm, arm, arrays)
        sizes[arm] = {}
        for fmt, method in (("fp32", "write_f32"), ("w8", "write_int8")):
            stream = Stream()
            ops[method](stream, arrays)
            blob = stream.getvalue()
            expected, decoded = reference(arrays, fmt)
            assert blob == expected
            assert validate(blob, schema, arm, fmt) == MASKS[arm]
            back = ops["read_weights"](stream)
            assert back.keys() == schema.keys()
            for k, shape in schema.items():
                assert back[k].shape == shape and back[k].tobytes() == decoded[k].tobytes()
            sizes[arm][fmt] = len(blob)
            valid += 1
            if arm.endswith("-NONE"):
                other = family + "-HISTORY"
                assert validate(blob, schema, other, fmt) == MASKS[other]
                reject(bind, other, arm, arrays)
                ambiguous += 1
        # A nonzero disabled session coefficient can collapse to the same code.
        projection[1, 25] = np.float32(2**-20)
        reject(bind, arm, arm, arrays)
        damaged = Stream()
        ops["write_int8"](damaged, arrays)
        assert damaged.getvalue() == blob and fmt == "w8"
        raw = Stream()
        ops["write_f32"](raw, arrays)
        reject(validate, raw.getvalue(), schema, arm, "fp32")
        hidden += 1
        assert sizes[arm] == sizes.get(family + "-NONE", sizes[arm])
    assert layouts.guard(TAG) == tree
    return dict(valid=valid, hidden=hidden, ambiguous=ambiguous, sizes=sizes, verdict=None)
