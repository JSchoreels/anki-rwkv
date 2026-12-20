"""Synthetic handoff from one Tiny candidate to its sibling. No actual dispatch."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from check_tiny_gap_guard import CONTROLS, PROPOSALS, Trial
from factory_dag import require
from factory_reserve import sha


class Handover(Trial):
    """Test the second slot with the first outcome independently pinned."""

    def __init__(self, base, first, second, life):
        super().__init__(base, {second: life})
        self.first, self.second = first, second
        for key in CONTROLS:
            self.finish(key)
        self.finish(first)
        self.expected = self.anchors[first]
        self.ticket = json.loads(self.expected)["ticket"]
        self.releases = {(first, self.ticket)}
        self.marker = base / "started" / first
        self.marker.parent.mkdir()
        self.marker.write_text(self.ticket, encoding="ascii")
        self.sequence = self.observed = 1

    def gate(self, launch=False):
        require(self.observed == self.sequence, "stale snapshot")
        require(self.nodes[self.first]["state"] == "done", "first unfinished")
        require(self.marker.read_text(encoding="ascii") == self.ticket, "attempt identity")
        require((self.first, self.ticket) in self.releases, "unreleased")
        require(self.anchors[self.first] == self.expected, "replaced anchor")
        require(self.current is None or self.current == self.second, "second only")
        return super().gate(launch)

    def attempt(self, key, fail_at=None):
        require(key == self.second and self.current is None, "duplicate dispatch")
        super().attempt(key, fail_at)


def inject(trial, fault):
    first, second = trial.first, trial.second
    path = trial.base / first / "complete.json"
    target = trial.base / second
    if fault == "partial":
        old = json.loads(path.read_bytes())
        old["passes"].pop()
        path.write_text(json.dumps(old), encoding="ascii")
        return "receipt"
    if fault == "changed":
        altered = dict(json.loads(path.read_bytes()), ticket="999998-sm239")
        trial.anchors[first] = json.dumps(altered).encode()
        path.write_bytes(trial.anchors[first])
        return "replaced anchor"
    if fault == "failed":
        trial.nodes[first]["state"] = "failed"
        return "first unfinished"
    if fault == "unreleased":
        trial.releases.clear()
        return "unreleased"
    if fault == "output":
        (target / "output").mkdir()
        return "collision"
    if fault == "work":
        # Even a consistently re-pinned second permit cannot reuse attempted work.
        permit = target / "approval.json"
        raw = json.dumps(dict(json.loads(permit.read_bytes()), work_id=first)).encode()
        permit.write_bytes(raw)
        trial.pins[second] = trial.tasks[second]["dispatch"] = trial.nodes[second]["dispatch"] = sha(raw)
        return "identity"
    if fault == "duplicate":
        (trial.marker.parent / second).write_text("999999-sm239", encoding="ascii")
        return "identity"
    if fault == "stale":
        trial.sequence += 1
        return "stale snapshot"
    if fault == "marker":
        trial.marker.write_text("999999-sm239", encoding="ascii")
        return "attempt identity"
    if fault == "expiry":
        # Equality with the latest allowed finish is already too late.
        return "identity"
    raise AssertionError(fault)


def rejected(trial, key, reason):
    before = list(trial.trace)
    try:
        trial.attempt(key)
    except ValueError as exc:
        assert str(exc) == reason, (reason, str(exc))
    else:
        raise AssertionError(reason)
    assert trial.trace == before


def check():
    if not __debug__:
        raise RuntimeError("Assertions required")
    blocked = duplicates = completed = 0
    faults = ("partial", "changed", "failed", "unreleased", "output", "work",
              "duplicate", "stale", "marker", "expiry")
    for first, second in (PROPOSALS, PROPOSALS[::-1]):
        for fault in faults:
            with TemporaryDirectory() as temp:
                trial = Handover(Path(temp), first, second, 380 if fault == "expiry" else 381)
                if fault != "expiry":
                    assert trial.credit() == 296
                reason = inject(trial, fault)
                assert trial.credit() == 0
                rejected(trial, second, reason)
                assert not trial.trace
                blocked += 1

        with TemporaryDirectory() as temp:
            trial = Handover(Path(temp), first, second, 381)
            assert trial.credit() == 296
            rejected(trial, first, "duplicate dispatch")
            trial.attempt(second)
            assert trial.current == second and trial.credit() == 0
            assert trial.trace == ["dispatch", "reserved", "attach", "submitted", "would-run"]
            rejected(trial, second, "duplicate dispatch")
            duplicates += 2
            completed += 1
    return dict(orders=completed, invalid=blocked, duplicate=duplicates, remaining=296)
