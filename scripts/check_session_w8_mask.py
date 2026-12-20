"""Synthetic input-projection masks for the historical per-row int8 writer.

No package export, real weights, inference, or assertion of native equivalence.
"""
import ast
import hashlib
from pathlib import Path
import subprocess

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
REV = "7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090"
WRITER = "fcfa1fd8b82a7dda35776feeebd75217e7450c44"
KEEP = {
    "SM238-NONE": (), "SM238-HISTORY": (28, 29),
    "SM238-GAP": (24,), "SM238-BOTH": (24, 28, 29),
    "SM239-NONE": (), "SM239-HISTORY": (28, 29),
}


def sources():
    launcher = ast.parse((ROOT / "scripts/factory_live_train.py").read_text(encoding="utf-8"))
    keep, = [ast.literal_eval(node.value) for node in launcher.body
             if isinstance(node, ast.Assign) and any(
                 isinstance(t, ast.Name) and t.id == "SESSION_KEEP" for t in node.targets)]
    assert keep == KEEP
    data = subprocess.check_output(
        ["git", "show", REV + ":scripts/small_model_export.py"], cwd=ROOT)
    header = f"blob {len(data)}\0".encode()
    assert hashlib.sha1(header + data).hexdigest() == WRITER
    writer, = [node for node in ast.parse(data).body if isinstance(node, ast.FunctionDef)
               and node.name == "quantize_rows_int8"]
    namespace = {"np": np}
    exec(compile(ast.Module(body=[writer], type_ignores=[]), WRITER, "exec"), namespace)
    return namespace["quantize_rows_int8"]


def check():
    if not __debug__:
        raise RuntimeError("Assertions required")
    quantize = sources()
    for keep in KEEP.values():
        masked = np.zeros(98, dtype=bool)
        masked[[22, *sorted(set(range(24, 30)).difference(keep))]] = True
        active = ~masked
        # Row 0 has a unique masked maximum, row 1 a tie, row 2 is zero.
        # Row 3 exercises even rounding, row 4 has only masked weights.
        w = np.zeros((5, 98), dtype=np.float32)
        w[0] = np.linspace(-1, 1, 98, dtype=np.float32)
        w[0, 0] = -.25
        w[0, 25] = -127
        w[1, [0, 22]] = [127, -127]
        w[3, :5] = [127, .5, 1.5, -1.5, -2.5]
        w[4, masked] = 3
        assert masked[25] and active[0]
        codes, scales = quantize(w)
        assert codes[3, :5].tolist() == [127, 0, 2, -2, -2]
        assert scales[2] == 1 and not codes[2].any()
        # Simulate the writer payload. Clear only code bytes in disabled columns.
        payload = scales.astype("<f4").tobytes() + codes.tobytes()
        after = bytearray(payload)
        view = np.frombuffer(after, dtype=np.int8, offset=scales.nbytes).reshape(w.shape)
        view[:, masked] = 0
        saved = np.frombuffer(after, dtype="<f4", count=len(scales))
        assert saved.tobytes() == payload[:scales.nbytes]
        assert view[:, active].tobytes() == codes[:, active].tobytes()
        assert not view[:, masked].any()
        original = codes.astype(np.float32) * scales[:, None]
        decoded = view.astype(np.float32) * saved[:, None]
        assert decoded[:, active].tobytes() == original[:, active].tobytes()
        assert not decoded[:, masked].any()
        fp = w.copy()
        fp[:, masked] = 0
        assert fp[:, active].tobytes() == w[:, active].tobytes()
        assert not fp[:, masked].any()
        before, rescaled = quantize(fp)
        assert np.flatnonzero(rescaled != scales).tolist() == [0, 4]
        assert before[0, 0] != codes[0, 0]
        assert (before[0, 0] * rescaled[0]) != original[0, 0]
        assert np.array_equal(before[1:], view[1:])
    return dict(arms=len(KEEP), rows=5 * len(KEEP), changed_scales=2 * len(KEEP),
                changed_active_rows=len(KEEP), writer=WRITER, native_parity=None)
