"""Preserve original FP32 Instant evidence independently of clamped losses."""

import math
import struct
from itertools import zip_longest


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def recall_rows(expected, observations, endpoint):
    """Yield only to a staged sink. Discard all rows if validation fails."""
    if endpoint not in ("live", "boundary"):
        raise ValueError("endpoint")
    seen = set()
    for key, record in zip_longest(expected, observations):
        if key is None or record is None or record[:4] != key or len(record) != 6:
            raise ValueError("ordered identities")
        history, review, clock, grade, again, reported = record
        if (clock != endpoint or any(type(i) is not int for i in (history, review, grade))
                or history < 0 or review < 1 or grade not in range(1, 5)
                or (history, review) in seen):
            raise ValueError("key")
        seen.add((history, review))
        if not all(math.isfinite(x) and 0 <= x <= 1 and x == f32(x) for x in (again, reported)):
            raise ValueError("expected FP32 probabilities")
        raw = f32(1.0 - again)
        if reported != f32(min(1-1e-5, max(1e-5, raw))):
            raise ValueError("inconsistent clamp")
        yield (*key, again, raw, reported)
    if not seen:
        raise ValueError("empty evidence")
