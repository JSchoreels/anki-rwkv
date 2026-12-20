"""Scratch prototype for the two Tiny controls. No production queue or service."""
from contextlib import closing
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import factory_dispatch as dispatch
from factory_dag import identity, require
from factory_reserve import approved, read_packet, reserve, sha


CONTROLS = ("SM239-NONE", "SM239-HISTORY")
PROPOSALS = ("SM239-GAP", "SM239-BOTH")
NOW = datetime(2026, 12, 20, tzinfo=timezone.utc)
TICKET = "999990-sm239"


class Trial:
    def __init__(self, base, expiry=None):
        self.base = base
        self.nodes = {}
        self.tasks = {}
        self.pins = {}
        self.anchors = {}
        self.trace = []
        self.current = None
        self.windows = []
        for i, key in enumerate(CONTROLS + PROPOSALS, 1):
            folder = base / key
            folder.mkdir()
            task = dict(id=key, title="Invented", needs=[], lane="GPU", priority=i, minutes=380)
            program = b"fixture only: " + key.encode()
            (folder / "run.py").write_bytes(program)
            (folder / "protocol.md").write_bytes(b"fixture")
            life = (expiry or {}).get(key, 5000)
            permit = dict(task=identity(task), work_id=key, owner="sm239", authority="fixture",
                          estimate_basis="fixture", minutes=296, training_source=True,
                          expires=(NOW + timedelta(minutes=life)).isoformat(),
                          launcher=sha(program), protocol=sha(b"fixture"))
            raw = json.dumps(permit).encode()
            (folder / "approval.json").write_bytes(raw)
            self.pins[key] = task["dispatch"] = sha(raw)
            self.tasks[key] = task
            self.nodes[key] = dict(task, effective=i, path_minutes=380, state="ready")
            # Stand-in for a separately verified two-pass record, outside the mutable tree.
            anchor = dict(key=key, ticket=f"{900000+i}-sm239", exit=0, released=True,
                          lineage="frozen", passes=["first-" + key, "second-" + key],
                          approval=self.pins[key])
            self.anchors[key] = json.dumps(anchor, sort_keys=True).encode()

    def finish(self, key):
        self.nodes[key]["state"] = "done"
        (self.base / key / "complete.json").write_bytes(self.anchors[key])

    def gate(self, launch=False):
        nodes = list(self.nodes.values())
        packets, errors = approved(self.tasks, nodes, self.base, NOW)
        projected = reserve(dict(nodes=nodes), packets, NOW, self.windows)["gpu_jobs"]
        for key in CONTROLS + PROPOSALS:
            folder = self.base / key
            state = self.nodes[key]["state"]
            receipt = folder / "complete.json"
            require(self.tasks[key]["dispatch"] == self.pins[key] and key not in errors, "identity")
            require(not (folder / "STOP").exists(), "stop")
            require(sha((folder / "approval.json").read_bytes()) == self.pins[key], "pin")
            if key == self.current:
                require(key in PROPOSALS and state == "running", "current task")
                permit = read_packet(self.base, self.tasks[key], NOW)
                require(permit["work_id"] == key and not receipt.exists(), "work changed")
            elif state == "done":
                require(receipt.is_file() and receipt.read_bytes() == self.anchors[key], "receipt")
            elif state == "ready":
                require(not receipt.exists() and not (folder / "output").exists(), "collision")
                require(key in projected and packets[key]["work_id"] == key, "slot")
                if key in CONTROLS:
                    require(all(projected.index(key) < projected.index(k)
                                for k in PROPOSALS if k in projected), "order")
                    require(not launch, "incomplete control")
            else:
                raise ValueError("unresolved task")
        return sum(packets[k]["minutes"] for k in PROPOSALS if k in projected)

    def credit(self):
        try:
            return self.gate()
        except (ValueError, OSError):
            return 0

    def attempt(self, key, fail_at=None):
        """Use the original transaction sequence with fake reservation and submission."""
        def probe(stage):
            if stage == fail_at:
                self.nodes[CONTROLS[1]]["state"] = "failed"
            self.gate(launch=True)
            require(self.nodes[key]["state"] == ("running" if self.current else "ready"), "duplicate")
            return True

        def transaction(action, *args, **kwargs):
            self.trace.append(action)
            return {"token": "synthetic"}

        def book(args):
            probe("reservation")
            self.trace.append("reserved")
            return TICKET

        def submit(task, permit, ticket, args):
            probe("submission")
            self.trace.append("submitted")
            self.current = key
            self.nodes[key]["state"] = "running"
            self.entry(key, task, permit, ticket, probe)

        probe("admission")
        packets, _ = approved(self.tasks, list(self.nodes.values()), self.base, NOW)
        dispatch.launch(self.tasks[key], packets[key], transact=transaction, reserve=book,
                        start=submit, active=lambda: probe("active"))

    def entry(self, key, task, permit, ticket, probe):
        # Exercise check_ticket against a temporary binding and a fabricated environment.
        db = self.base / "scratch.sqlite"
        record = dict(state="bound", ticket=ticket, dispatch=task["dispatch"])
        with closing(sqlite3.connect(db)) as conn:
            conn.execute("CREATE TABLE tasks (id TEXT, payload TEXT)")
            conn.execute("INSERT INTO tasks VALUES (?, ?)", (key, json.dumps(record)))
            conn.commit()
        row = dict(state="running", owner=permit["owner"], held=["gpu", "training-source"])
        env = dict(live={ticket: row}, now=NOW, windows=[], paused=False)
        jobs = SimpleNamespace(DB=db, environment=lambda: env)
        entry = (task, permit, self.nodes[key])
        with patch.multiple(dispatch, jobs=jobs, enabled=lambda: True, registered=lambda k: entry):
            for stage in ("ticket", "consume"):
                assert dispatch.check_ticket(key, ticket) == (task, permit)
                probe(stage)
        self.trace.append("would-run")


def check():
    if not __debug__:
        raise RuntimeError("Assertions required")
    # No subprocess, service environment, production packet or queue access.
    blocked = interrupted = clean = 0
    for control in CONTROLS:
        for fault in ("expiry", "stop", "missing", "lineage", "ticket", "approval", "failure",
                      "attempted", "running", "collision", "reordered", "quiet"):
            with TemporaryDirectory() as temp:
                root = Path(temp)
                trial = Trial(root, {control: 760} if fault == "expiry" else {})
                trial.finish(next(k for k in CONTROLS if k != control))
                folder = root / control
                if fault == "expiry":
                    # Current reservation plus one remaining control exactly reaches expiry.
                    trial.nodes["active"] = dict(id="active", state="running", lane="GPU", minutes=380)
                    trial.tasks["active"] = dict(id="active")
                elif fault == "stop":
                    (folder / "STOP").touch()
                elif fault in ("missing", "lineage", "ticket"):
                    trial.finish(control)
                    receipt = folder / "complete.json"
                    if fault == "missing":
                        receipt.unlink()
                    else:
                        changed = dict(json.loads(receipt.read_bytes()), **{fault: "other"})
                        receipt.write_text(json.dumps(changed, sort_keys=True))
                elif fault == "approval":
                    (folder / "approval.json").write_bytes(b"{}")
                elif fault in ("failure", "running"):
                    trial.nodes[control]["state"] = "failed" if fault == "failure" else "running"
                elif fault == "attempted":
                    (root / "started").mkdir()
                    (root / "started" / control).touch()
                elif fault == "collision":
                    (folder / "output").touch()
                elif fault == "reordered":
                    trial.nodes[control]["effective"] = 10
                elif fault == "quiet":
                    local = NOW.astimezone().replace(tzinfo=None)
                    trial.windows = [(local, local + timedelta(hours=1), "all")]
                assert trial.credit() == 0
                for candidate in PROPOSALS:
                    try:
                        trial.attempt(candidate)
                    except ValueError as exc:
                        reason = {"expiry": "slot", "stop": "identity", "missing": "receipt",
                                  "lineage": "receipt", "ticket": "receipt", "approval": "identity",
                                  "failure": "unresolved task", "attempted": "identity",
                                  "running": "unresolved task", "collision": "collision",
                                  "reordered": "order", "quiet": "slot"}
                        assert str(exc) == reason[fault] and not trial.trace
                        blocked += 1
                    else:
                        raise AssertionError(fault)

    for candidate in PROPOSALS:
        for fail_at in (None, "reservation", "submission", "ticket", "consume"):
            with TemporaryDirectory() as temp:
                trial = Trial(Path(temp))
                assert trial.credit() == 592
                try:
                    trial.attempt(candidate)
                except ValueError as exc:
                    assert str(exc) == "incomplete control" and not trial.trace
                else:
                    raise AssertionError("unstarted control")
                for control in CONTROLS:
                    trial.finish(control)
                    assert trial.credit() == 592
                try:
                    trial.attempt(candidate, fail_at)
                except ValueError as exc:
                    assert fail_at and str(exc) == "unresolved task"
                    assert trial.credit() == 0 and "would-run" not in trial.trace
                    assert trial.trace[-1] == {"reservation": "dispatch", "submission": "attach",
                                               "ticket": "submitted", "consume": "submitted"}[fail_at]
                    interrupted += 1
                else:
                    assert fail_at is None and trial.trace.count("would-run") == 1
                    clean += 1
    return dict(blocked=blocked, interrupted=interrupted, clean=clean, provisional=592)
