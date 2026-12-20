"""Synthetic CPU previous-answer reads with isolated historical shift arithmetic."""
import ast
from hashlib import sha256
import math
import os
import struct
from types import SimpleNamespace

from check_session_slots import REV, sources

PINS = {
    "small_model_wkv": "705db0b1dbfcebfe45ec0cbc2f3afed737b2eafc23623d7724745774c28b5c60",
    "state_vq": "a0129ca9d3c81169e33fa2cda246760ca7e3cb94513a084586c35939a4ca11ff",
}
ORDERS = ((), ("live", "boundary"), ("boundary", "live"),
          ("live", "boundary", "live"), ("boundary", "live", "boundary"))


def isolate(torch):
    env = {"torch": torch, "SCORE": {}}
    raw = sources()
    assert REV == "7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090"
    for path, names in [
        ("small_model_wkv", {"F16_SCALE", "HEAD_SCALE", "F16_MAX", "round_scale_f16"}),
        ("state_vq", {"int_row_quant", "score_shift"}),
    ]:
        assert sha256(raw[path]).hexdigest() == PINS[path]
        for node in ast.parse(raw[path]).body:
            if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) in names:
                env[node.targets[0].id] = ast.literal_eval(node.value)
            if isinstance(node, ast.FunctionDef) and node.name in names:
                if node.name == "int_row_quant":
                    imports = [n for n in node.body if isinstance(n, ast.ImportFrom)]
                    assert len(imports) == 1 and imports[0].module == "scripts.small_model_wkv"
                    node.body.remove(imports[0])
                exec(compile(ast.Module(body=[node], type_ignores=[]), path, "exec"), env)
        assert names <= env.keys()
    return env


def rounded(value, fmt="f"):
    return struct.unpack("<" + fmt, struct.pack("<" + fmt, value))[0]


def scalar(values):
    scale = rounded(min(65504., rounded(max(map(abs, values)) / 127)), "e") or 1.
    result = []
    for value in values:
        code = min(127, round(rounded(abs(value) / scale)))
        result.append(math.copysign(code * scale, value))
    return struct.pack("<64f", *result)


def vector(step, kind, slot, role):
    # Include exact half steps, unequal non-binary scales, zero and scale underflow.
    peak = (127., 1., 0., 2.0**-26, 13., 3.25)[step % 6]
    if kind != "answer":
        peak = 9. if kind == "live" else 11.
    values = [peak, -peak, peak * .5 / 127, -peak * 1.5 / 127, peak * 2.5 / 127]
    values += [peak * (((i + 11*step + slot + role) % 17) - 8) / 9 for i in range(59)]
    return struct.pack("<64f", *values)


def stream(slot, role, order):
    rows = []
    for step in range(12):
        # Alternating cards share one note. Card and note IDs overlap.
        for kind in (*order, "answer"):
            rows.append((7 + step % 2, kind, vector(step, kind, slot, role)))
    return rows


def oracle(rows, slot):
    expected = []
    for i, (card, _, own) in enumerate(rows):
        prior = next((raw for c, kind, raw in reversed(rows[:i])
                      if kind == "answer" and (slot == 2 or c == card)), None)
        expected.append(own if prior is None else scalar(struct.unpack("<64f", prior)))
    return expected


def chunk(torch, env, rows, slot, role, saved, fault=None):
    # The scorer gathers a raw previous vector then codes it on read. Prepend
    # one private context position per restored entity, never a self alias.
    state = saved.copy()
    positions = {key: i for i, key in enumerate(state)}
    vectors = list(state.values())
    indices = list(range(len(vectors)))
    prefix = len(indices)
    for card, kind, raw in rows:
        use_card = (slot == 0) != (fault == "owner")
        key = card if use_card else 7
        here = len(vectors)
        indices.append(positions.get(key, here))
        vectors.append(raw)
        if kind == "answer" or fault == "probe":
            positions[key] = here
            state[key] = raw
    x = torch.frombuffer(bytearray(b"".join(vectors)), dtype=torch.float32).reshape(1, -1, 64)
    select = torch.tensor([indices], dtype=torch.long)
    gathered = x.gather(1, select.unsqueeze(-1).expand(-1, -1, 64))
    before = gathered.numpy().tobytes()
    quant = env["int_row_quant"](8 if fault == "scale" else 264)

    def shift(data, mixer):
        assert mixer == ("t" if role == 0 else "c")
        return quant(data)

    env["SCORE"] = {slot: SimpleNamespace(shift=shift)}
    out = env["score_shift"](gathered, select, slot, role)
    if fault == "self":
        out = quant(gathered)
    assert gathered.numpy().tobytes() == before and select.tolist() == [indices]
    assert x.numpy().tobytes() == b"".join(vectors)
    return [v.numpy().tobytes() for v in out[0, prefix:]], state


def check():
    if not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU only, assertions required")
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert torch.empty(0).device.type == "cpu"
    env = isolate(torch)
    splits = reads = rejected = 0
    for slot in (0, 2):
        for role in (0, 1):
            baseline = oracle(stream(slot, role, ()), slot)
            for order in ORDERS:
                rows = stream(slot, role, order)
                expected = oracle(rows, slot)
                full, end = chunk(torch, env, rows, slot, role, {})
                assert full == expected
                assert [v for v, (_, kind, _) in zip(full, rows, strict=True)
                        if kind == "answer"] == baseline
                reads += len(full)
                for cut in range(1, len(rows)):
                    head, state = chunk(torch, env, rows[:cut], slot, role, {})
                    restored = {k: bytes(bytearray(v)) for k, v in state.items()}
                    tail, final = chunk(torch, env, rows[cut:], slot, role, restored)
                    assert restored == state and final == end and head + tail == full
                    splits += 1
            for fault in ("owner", "scale", "self", "probe"):
                wrong, _ = chunk(torch, env, rows, slot, role, {}, fault)
                assert any(a != b and row[1] == "answer"
                           for a, b, row in zip(wrong, full, rows, strict=True)), fault
                rejected += 1
    return dict(routes=4, streams=4*len(ORDERS), reads=reads, splits=splits, rejected=rejected)
