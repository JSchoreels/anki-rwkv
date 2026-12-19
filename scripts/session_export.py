"""Ordered Instant evidence before aggregation. No model or dataset dependency."""

import json
import math
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import chain
from tempfile import TemporaryFile


@dataclass(frozen=True)
class Event:
    history: int
    review: int  # one-based source ordinal, before packing
    grade: int   # Again=1 through Easy=4
    instant: bool  # is_query AND has_label
    benchmark: bool

    def __post_init__(self):
        if (any(type(x) is not int for x in (self.history, self.review, self.grade))
                or self.history < 0 or self.review < 1 or not 1 <= self.grade <= 4
                or type(self.instant) is not bool or type(self.benchmark) is not bool):
            raise ValueError("invalid event")


def costs(logits, grade):
    """Scalar reference for the four-grade and clamped binary Instant losses."""
    if len(logits) != 4 or not all(math.isfinite(x) for x in logits):
        raise ValueError("invalid logits")
    peak = max(logits)
    shifted = [x - peak for x in logits]
    log_z = math.log(math.fsum(map(math.exp, shifted)))
    ce = log_z - shifted[grade - 1]
    recall = min(1 - 1e-5, max(1e-5, -math.expm1(shifted[0] - log_z)))
    binary = -math.log(recall) if grade != 1 else -math.log1p(-recall)
    return ce, binary


def write_events(reference, chunks, target, *, labels, passes, intersection):
    """Stream ordered (Event, logits or None) pairs against a trusted input manifest.

    Each source review appears once, including masked rows. Supply a new binary
    target. No rows reach it before coverage and denominator checks pass.
    """
    counts = (labels, passes, intersection)
    if any(type(n) is not int or n < 0 for n in counts) or not labels:
        raise ValueError("invalid denominators")
    seen = set()
    previous = None
    total = passed = matched = 0
    digest = sha256()
    with TemporaryFile() as staging:
        for expected, (event, logits) in zip(reference, chain.from_iterable(chunks), strict=True):
            if not isinstance(event, Event) or event != expected:
                raise ValueError("ordered reference mismatch")
            if previous is None or previous.history != event.history:
                if event.history in seen:
                    raise ValueError("history reopened")
                seen.add(event.history)
            elif event.review <= previous.review:
                raise ValueError("duplicate or unordered review")
            previous = event
            ce = binary = None
            if event.instant:
                if logits is None:
                    raise ValueError("missing Instant prediction")
                ce, binary = costs(logits, event.grade)
                total += 1
                passed += event.grade != 1
                matched += event.benchmark
            elif logits is not None:
                raise ValueError("prediction on masked row")
            row = dict(asdict(event), ce4=ce, binary=binary)
            line = (json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n").encode()
            staging.write(line)
            digest.update(line)
        if counts != (total, passed, matched):
            raise ValueError("denominator mismatch")
        staging.seek(0)
        for line in staging:
            if target.write(line) != len(line):
                raise OSError("short evidence write")
    return digest.hexdigest()
