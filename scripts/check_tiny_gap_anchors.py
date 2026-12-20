"""Join synthetic two-pass controls to simulated reserve credit. No dispatch."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from check_tiny_gap_anchors import CONTROLS, Trial, require, sha


def check(reader, build):
    if not __debug__:
        raise RuntimeError("Assertions required")
    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        trial = Trial(root)
        frozen = {}
        released = set()
        for key in CONTROLS:
            source = root / ("source-" + key) / "root"
            args, pins = build(key, source)
            ticket = args[2]
            assert args[:2] == (source, key) and ticket not in {v[0][2] for v in frozen.values()}
            folder = source / "artifacts/factory-page/codex/approved" / key
            target = root / key
            permit = json.loads((target / "approval.json").read_bytes())
            permit.update(launcher=pins["LAUNCH"], protocol=pins["DOC"])
            raw = json.dumps(permit).encode()
            (folder / "approval.json").write_bytes(raw)
            for name in ("approval.json", "run.py", "protocol.md"):
                (target / name).write_bytes((folder / name).read_bytes())
            trial.pins[key] = trial.tasks[key]["dispatch"] = trial.nodes[key]["dispatch"] = sha(raw)
            registry = source / "scripts/factory_programs.json"
            record = json.dumps(dict(tasks=[trial.tasks[key]])).encode()
            registry.write_bytes(record)
            history = source / "artifacts/coordination/queue/history.jsonl"
            trial.anchors[key] = (folder / "complete.json").read_bytes()
            frozen[key] = (args, pins, registry, record, history, history.read_bytes(),
                           sha(trial.anchors[key]))

        def evaluate(launch=False):
            for key, (args, pins, registry, record, history, row, digest) in frozen.items():
                state = trial.nodes[key]["state"]
                require(registry.read_bytes() == record, "registry snapshot")
                require(trial.nodes[key]["dispatch"] == trial.pins[key], "node snapshot")
                if state == "ready":
                    require((key, args[2]) not in released, "stale ready state")
                    continue
                require(state == "done", "ambiguous")
                require((key, args[2]) in released, "missing release")
                require(history.read_bytes() == row, "queue snapshot")
                with patch.multiple(reader, **pins):
                    report = reader.verify(*args)
                require(report == dict(arm=key, ticket=args[2], verified_passes=2,
                                       order_sha256=args[3], receipt=digest), "two-pass identity")
                require(sha((root / key / "complete.json").read_bytes()) == digest, "stale copy")
            return trial.gate(launch=launch)

        blocked = 0

        def reject(reason, launch=False):
            nonlocal blocked
            try:
                evaluate(launch)
            except ValueError as exc:
                assert reason in str(exc), (reason, str(exc))
                blocked += int(launch)
            else:
                raise AssertionError(reason)

        def fault(path, data, reason):
            previous = path.read_bytes()
            assert previous != data
            try:
                path.write_bytes(data)
                reject(reason)
                reject(reason, True)
            finally:
                path.write_bytes(previous)

        trace = []
        for key in CONTROLS:
            trace.append(evaluate())
            reject("incomplete control", True)
            trial.nodes[key]["state"] = "running"
            reject("ambiguous")
            reject("ambiguous", True)
            trace.append(0)
            trial.finish(key)
            reject("missing release")
            reject("missing release", True)
            released.add((key, frozen[key][0][2]))
        trace.append(evaluate())
        assert trace == [592, 0, 592, 0, 592] and evaluate(True) == 592

        for key, (args, pins, registry, record, history, row, digest) in frozen.items():
            source = args[0]
            folder = source / "artifacts/factory-page/codex/approved" / key
            fault(registry, b'{"tasks":[]}', "registry snapshot")
            fault(history, row + b"\n" + row, "queue snapshot")
            fault(history, json.dumps(dict(json.loads(row), exit_code=1)).encode(), "queue snapshot")
            fault(folder / "executed", b"888888-sm239", "admission mismatch")
            fault(root / key / "complete.json", b"{}", "stale copy")
            for n in (1, 2):
                run = source.parent / "wt/sm226-run/artifacts/small-model" / f"{key.lower()}-p{n}"
                fault(run / reader.CASE / "master.pth", b"changed", "pass hashes")
            trial.nodes[key]["state"] = "ready"
            reject("stale ready state")
            reject("stale ready state", True)
            trial.nodes[key]["state"] = "done"
            assert evaluate(True) == 592
        return dict(controls=2, passes=4, credit=trace, blocked=blocked, verified=1)
