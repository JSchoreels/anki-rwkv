"""Synthetic identity checkpoint, rollback and branching under a fresh interpreter."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from check_session_evidence import reject, require
from check_session_identity import SOURCE, prefix_source

SEED = 29
BIG = (1 << 60) + 1
WARM = [(BIG, 9, 2, 1, 3), (BIG+1, 9, 2, 1, 4), (BIG, 9, 2, 1, 5)]
PREFIX = [(BIG+2, 10, 3, 1, 6), (BIG, 9, 2, 1, 7)]
UNDO = (BIG+3, 11, 4, 2, 8)
BRANCH = [(BIG+4, 12, 4, 2, 9), (BIG+1, 9, 2, 1, 10), (BIG+3, 11, 4, 2, 11)]


def encoder(tree):
    import numpy as np
    import torch
    from rwkv import config

    env = dict(src=tree, torch=torch, np=np, config=config, ast=ast, hashlib=hashlib)
    names = {"extract", "warmup", "row_encoding", "tensor_digest", "Prefix"}
    nodes = [node for node in ast.parse(prefix_source()).body if getattr(node, "name", "") in names]
    require(len(nodes) == len(names))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), SOURCE, "exec"), env)
    env["encode"] = env["extract"]("rwkv/prepare_batch.py", "add_encodings")
    return env["Prefix"]


def raw(tensor):
    return tensor.contiguous().numpy().tobytes().hex()


def dump(state, rows):
    tables, phases, first = state.frozen
    packet = dict(seed=state.seed, key=state.key, warm=state.digest, rows=rows,
                  phases=phases, days=list(first.items()),
                  tables=[[k, [[i, raw(v)] for i, v in table.items()]] for k, table in tables.items()])
    return json.dumps(packet, separators=(",", ":"), allow_nan=False).encode()


def restore(cls, blob, trusted, rows):
    import torch
    from rwkv import config

    require(hashlib.sha256(blob).hexdigest() == trusted)
    data = json.loads(blob)
    state = cls.__new__(cls)
    state.seed, state.key, state.digest = data["seed"], data["key"], data["warm"]
    require(state.seed == SEED and state.key == hashlib.sha256(str((SEED, WARM)).encode()).hexdigest())
    require(data["rows"] == [list(row) for row in rows] and len(data["phases"]) == 7)
    require([k for k, _ in data["tables"]] == list(config.ID_ENCODE_DIMS))
    tables = {}
    for j, (kind, entries) in enumerate(data["tables"]):
        keys = [k for k, _ in entries]
        require(all(type(k) is int for k in keys) and keys == list(dict.fromkeys(r[j] for r in rows)))
        tables[kind] = {}
        for k, code in entries:
            v = torch.frombuffer(bytearray.fromhex(code), dtype=torch.float32).clone()
            require(v.numel() == config.ID_ENCODE_DIMS[kind] and torch.isfinite(v).all())
            tables[kind][k] = v
    first = {}
    for row in rows:
        first.setdefault(row[0], row[-1])
    require(data["days"] == [[k, d] for k, d in first.items()])
    state.frozen = tables, tuple(data["phases"]), first
    require(dump(state, rows) == blob)
    return state


def replay(cls, updates):
    state = cls(SEED, WARM)
    for row in updates:
        state.vector(row, answer=True)
    return state


def child(tree, payload, before_pin, after_pin):
    cls = encoder(tree)
    before, after = [item.encode() for item in payload]
    rows = WARM + PREFIX
    def compare(state, suffix):
        seen = WARM + suffix
        ref = replay(cls, suffix)
        require(dump(state, seen) == dump(ref, seen))
        for row in seen:
            v = state.vector(row)
            require(v.numel() == 68 and raw(v) == raw(ref.vector(row)))
        require(state.snapshot() == ref.snapshot())
        return len(seen)

    state = restore(cls, after, after_pin, rows + [UNDO])
    probes = compare(state, PREFIX + [UNDO])
    require(state.frozen[2][UNDO[0]] == 8)
    state = restore(cls, before, before_pin, rows)
    require(UNDO[0] not in state.frozen[2])
    probes += compare(state, PREFIX)
    for i, row in enumerate(BRANCH, 1):
        previous = state.snapshot()
        probe = raw(state.vector(row))
        require(state.snapshot() == previous and probe == raw(state.vector(row, answer=True)))
        probes += compare(state, PREFIX + BRANCH[:i])
    require(state.frozen[2][UNDO[0]] == 11)

    reject(restore, cls, before[:-1], before_pin, rows)
    reject(restore, cls, after, before_pin, rows)
    reject(restore, cls, after, after_pin, rows)
    for fault in ("seed", "key", "order", "rounded", "first", "short"):
        data = json.loads(before)
        ids = data["tables"][0][1]
        if fault == "seed":
            data["seed"] += 1
        elif fault == "key":
            data["key"] = "0"*64
        elif fault == "order":
            ids.reverse()
        elif fault == "rounded":
            ids[0][0] = int(float(ids[0][0]))
        elif fault == "first":
            data["days"][0][1] += 1
        else:
            ids[0][1] = ids[0][1][:-8]
        bad = json.dumps(data, separators=(",", ":")).encode()
        reject(restore, cls, bad, hashlib.sha256(bad).hexdigest(), rows)
    return dict(probes=probes, columns=68, states=5, faults=9, first_day=11)


def check(tree):
    cls = encoder(tree)
    state = replay(cls, PREFIX)
    before = dump(state, WARM + PREFIX)
    state.vector(UNDO, answer=True)
    after = dump(state, WARM + PREFIX + [UNDO])
    pins = [hashlib.sha256(x).hexdigest() for x in (before, after)]
    proc = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), str(tree), *pins],
                          input=json.dumps([before.decode(), after.decode()]), capture_output=True,
                          text=True, timeout=160)
    if proc.returncode:
        raise RuntimeError(proc.stderr)
    return json.loads(proc.stdout)


if __name__ == "__main__":
    tree = Path(sys.argv[1])
    sys.path.insert(0, str(tree))
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from rwkv import config
    require(Path(config.__file__).resolve() == (tree / "rwkv/config.py").resolve())
    result = child(tree, json.load(sys.stdin), *sys.argv[2:])
    require(not torch.cuda.is_initialized() and torch.get_num_threads() == 1)
    print(json.dumps(result))
