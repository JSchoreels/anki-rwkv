"""Exercise one read-only control snapshot on two invented Tiny pass trees."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch


KEYS = ("SM239-NONE", "SM239-HISTORY")
TICKETS = ("999991-sm239", "999992-sm239")
CLAIMS = ("gpu", "training-source")


@dataclass(frozen=True)
class Trust:
    registry: str
    history: str
    releases: str
    completions: tuple
    generation: int


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def paths(root):
    coord = root / "artifacts/coordination"
    return (root / "scripts/factory_programs.json", coord / "queue/history.jsonl",
            coord / "releases.json", root / "artifacts/factory-page/codex/approved")


def inventory(root):
    # This fixture owns the entire temporary tree. Never scan an actual checkout.
    files = []
    for p in sorted(root.parent.rglob("*")):
        require(not p.is_symlink(), "linked entry")
        if p.is_file():
            files.append((p.relative_to(root.parent), sha256(p.read_bytes()).digest()))
    return tuple(files)


def read_pair(reader, root, arguments, trust, between=lambda: None):
    before = inventory(root)
    registry, history, releases, approved = paths(root)
    rows = [reader.parse(line) for line in history.read_bytes().splitlines()]
    tickets = [row["ticket"] for row in rows]
    require(all(tickets.count(t) == 1 for t in TICKETS), "conflicting ticket")
    release = reader.read(releases)
    require(release["generation"] == trust.generation, "stale generation")
    require(release["entries"] == [
        dict(task=k, ticket=t, released=list(CLAIMS)) for k, t in zip(KEYS, TICKETS, strict=True)
    ], "release identity")
    for p, expected in zip((registry, history, releases),
                           (trust.registry, trust.history, trust.releases), strict=True):
        require(reader.digest(p) == expected, "source changed")
    result = []
    for i, (key, ticket, args) in enumerate(zip(KEYS, TICKETS, arguments, strict=True)):
        require(args[:3] == (root, key, ticket), "control identity")
        require(reader.digest(approved / key / "complete.json") == trust.completions[i],
                "completion identity")
        report = reader.verify(*args)
        require(report == dict(arm=key, ticket=ticket, verified_passes=2,
                               order_sha256=args[3], receipt=trust.completions[i]), "endpoint")
        result.append(report)
        if i == 0:
            between()
            require(inventory(root) == before, "changed during read")
    require(result[0]["order_sha256"] == result[1]["order_sha256"], "order")
    require(inventory(root) == before, "changed during read")
    return tuple(result)


def check(reader, build):
    if not __debug__:
        raise RuntimeError("Assertions required")
    with TemporaryDirectory() as temp:
        root = Path(temp) / "root"
        registry, history, releases, approved = paths(root)
        tasks, rows, arguments, completions, configs = [], [], [], [], []
        for key in KEYS:
            args, config = build(key, root)
            arguments.append(args)
            configs.append(config)
            tasks.extend(reader.read(registry)["tasks"])
            rows.append(history.read_bytes())
            completions.append(reader.digest(approved / key / "complete.json"))
        assert configs[0] == configs[1] and arguments[0][3:] == arguments[1][3:]
        assert len(set(completions)) == len({t["dispatch"] for t in tasks}) == 2
        registry.write_bytes(json.dumps(dict(tasks=tasks)).encode())
        history.write_bytes(b"\n".join(rows))
        entries = [dict(task=k, ticket=t, released=list(CLAIMS))
                   for k, t in zip(KEYS, TICKETS, strict=True)]
        releases.write_bytes(json.dumps(dict(generation=7, entries=entries)).encode())
        trust = Trust(reader.digest(registry), reader.digest(history), reader.digest(releases),
                      tuple(completions), 7)
        baseline = inventory(root)
        rejected = 0

        def fault(path, data, reason, mid=False):
            nonlocal rejected
            original = path.read_bytes()
            assert original != data

            def change():
                path.write_bytes(data)

            try:
                if mid:
                    read_pair(reader, root, arguments, trust, change)
                else:
                    change()
                    read_pair(reader, root, arguments, trust)
            except ValueError as exc:
                assert str(exc) == reason, (reason, str(exc))
                rejected += 1
            else:
                raise AssertionError(reason)
            finally:
                path.write_bytes(original)

        # One synthetic training configuration covers both arms. Never change
        # mask, verifier or expected identity between the two reads.
        with patch.multiple(reader, **configs[0]):
            good = read_pair(reader, root, arguments, trust)
            fault(registry, json.dumps(dict(tasks=tasks[::-1])).encode(), "source changed")
            fault(releases, json.dumps(dict(generation=6, entries=entries)).encode(), "stale generation")
            for i, key in enumerate(KEYS):
                fault(history, history.read_bytes() + b"\n" + rows[i], "conflicting ticket")
                partial = entries.copy()
                partial[i] = dict(entries[i], released=["gpu"])
                fault(releases, json.dumps(dict(generation=7, entries=partial)).encode(), "release identity")
                wrong = entries.copy()
                wrong[i] = dict(entries[i], ticket=TICKETS[1-i])
                fault(releases, json.dumps(dict(generation=7, entries=wrong)).encode(), "release identity")
                other = approved / KEYS[1-i]
                fault(approved / key / "complete.json", (other / "complete.json").read_bytes(),
                      "completion identity")
                fault(approved / key / "pass-2.json", (other / "pass-2.json").read_bytes(),
                      "pass hashes")
            for path in (releases, registry, approved / KEYS[0] / "pass-1.json"):
                fault(path, b"{}", "changed during read", mid=True)
            assert good == read_pair(reader, root, arguments, trust) and inventory(root) == baseline
        return dict(controls=len(good), passes=sum(r["verified_passes"] for r in good),
                    rejected=rejected, mid_read=3)
