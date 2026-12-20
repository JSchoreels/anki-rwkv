"""Tiny gap endpoint admission on invented two-pass trees only.

The isolated driver supplies the pinned session verifier and synthetic writer.
The historical verifier keeps its original mask table and launcher pins.
"""
import json
import tempfile
from pathlib import Path
from unittest.mock import patch


MASKS = {"SM239-GAP": [22, 25, 26, 27, 28, 29], "SM239-BOTH": [22, 25, 26, 27]}


def verified_endpoint(reader, args, expected):
    """Require the independent completion anchor as well as consistent pass files."""
    if args[1] not in MASKS or reader.MASKS != MASKS:
        raise ValueError("arm outside proposal")
    report = reader.verify(*args)
    if report != expected:
        raise ValueError("external completion anchor")
    return report


def exercise(reader, build, key, root):
    args, pins = build(key, root)
    folder = root / "artifacts/factory-page/codex/approved" / key
    history = root / "artifacts/coordination/queue/history.jsonl"
    complete = folder / "complete.json"
    passes = root.parent / "wt/sm226-run/artifacts/small-model"
    first, second = [passes / f"{key.lower()}-p{i}" for i in (1, 2)]
    start, end = [p / reader.CASE for p in (first, second)]
    expected = dict(arm=key, ticket=args[2], verified_passes=2, order_sha256=args[3],
                    receipt=reader.digest(complete))
    other = next(mask for arm, mask in MASKS.items() if arm != key)
    rejected = 0

    def change(path, keys, value):
        obj = node = reader.read(path)
        for k in keys[:-1]:
            node = node[k]
        node[keys[-1]] = value
        return path, json.dumps(obj).encode()

    def reject(reason, *changes):
        nonlocal rejected
        saved = {path: path.read_bytes() for path, _ in changes}
        try:
            for path, value in changes:
                path.write_bytes(value)
            verified_endpoint(reader, args, expected)
        except ValueError as exc:
            if str(exc) != reason:
                raise
            rejected += 1
        else:
            raise AssertionError((key, reason))
        finally:
            for path, data in saved.items():
                path.write_bytes(data)

    with patch.multiple(reader, **pins):
        verified_endpoint(reader, args, expected)
        reject("require exactly one finished ticket", (history, b"\n".join([history.read_bytes()] * 2)))
        reject("queue identity or budget", change(history, ["ran_seconds"], 380 * 60 + 1))
        reject("packet pins", (folder / "run.py", b"alternate"))
        reject("packet pins", (folder / "protocol.md", b"alternate"))
        reject("completion binding", change(folder / "inputs.json", ["key"], "SM239-NONE"))
        reject("arm options", change(folder / "inputs.json", ["options", "architecture", "zero_features"], other))
        reject("active mask", change(end / "result.json", ["expertium_catch_up", "architecture", "parameters"], 332279))
        reject("pass totals", change(start / "result.json", ["provenance", "git_dirty"], True))
        reject("continuation", change(second / "protocol.json", ["full_run", "init_optimizer"], "stale"))
        reject("continuation", change(second / "decay.json", ["start_master_sha256"], "stale"))
        reject("continuation", change(second / "protocol.json", ["full_run", "update_offset"], 0))
        reject("pass hashes", (start / "optimizer.pth", b"stale"))
        reject("pass hashes", (end / "master.pth", (start / "master.pth").read_bytes()))
        steps = end / "updates.jsonl"
        swapped = [json.loads(line) for line in steps.read_bytes().splitlines()]
        swapped[0]["user_id"], swapped[1]["user_id"] = swapped[1]["user_id"], swapped[0]["user_id"]
        reject("frozen order", (steps, b"\n".join(json.dumps(s).encode() for s in swapped)))

        # A self-consistent substitution survives local file and digest comparisons.
        stale = start / "master.pth"
        digest = reader.digest(stale)
        reject("external completion anchor", (end / "master.pth", stale.read_bytes()),
               change(folder / "pass-2.json", ["master"], digest),
               change(complete, ["evidence", "passes", 1, "master"], digest))
        verified_endpoint(reader, args, expected)
    return rejected


def check(reader, build):
    if set(MASKS).intersection(reader.MASKS):
        raise AssertionError("Reassess the historical reader")
    with tempfile.TemporaryDirectory() as temp, patch.object(reader, "MASKS", MASKS.copy()):
        counts = [exercise(reader, build, key, Path(temp) / key / "root") for key in MASKS]
    assert counts == [15, 15]
    return dict(arms=len(counts), passes=4, rejected=sum(counts), substitutions=2)
