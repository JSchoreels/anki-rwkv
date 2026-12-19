"""Join trusted original events to two independently ordered probability streams."""
from collections import Counter
import hashlib
import json
from tempfile import TemporaryFile
from shutil import copyfileobj

from session_recall import recall_rows


def encode(row):
    return json.dumps(row, separators=(",", ":"), allow_nan=False).encode("ascii") + b"\n"


def join(manifest, live, boundary, expected, target):
    """Validate all identities and external pins before publishing staged rows.

    The caller provides one source history per contiguous block. Live covers every
    labeled query. Boundary covers the known-card benchmark subset with valid clocks.
    """
    seen, previous, current, last = set(), {}, None, None
    counts = Counter()
    streams = dict(live=iter(live), boundary=iter(boundary))
    pins = {k: hashlib.sha256() for k in ("manifest", *streams)}
    output = hashlib.sha256()

    def take(name, event):
        row = next(streams[name], None)
        if row is None:
            raise ValueError("missing probability")
        key = event.history, event.review, name, event.grade
        checked, = recall_rows([key], [row], name)
        pins[name].update(encode(row))
        return checked[4:]  # Again, unclamped recall, reported recall

    with TemporaryFile() as staging:
        for event, meta in manifest:
            if event.history != current:
                if event.history in seen:
                    raise ValueError("repeated history")
                current, ordinal, previous, last = event.history, 0, {}, None
                seen.add(current)
            ordinal += 1
            if (ordinal != event.review or (event.instant, event.benchmark) != (meta.instant, meta.benchmark)
                    or type(meta.card) is not int or type(meta.answer) is not int
                    or type(meta.substituted) is not bool
                    or (meta.duration is not None and type(meta.duration) is not int)
                    or (last is not None and meta.answer < last)):
                raise ValueError("manifest mismatch")
            pins["manifest"].update(encode([*vars(event).values(), *vars(meta).values()]))
            counts["events"] += 1
            counts["substituted"] += meta.substituted
            a = b = None
            if event.instant:
                counts["labels"] += 1
                counts["passes"] += event.grade > 1
                counts["benchmark_labels"] += event.benchmark
                a = take("live", event)
            if meta.card not in previous:
                reason = "new"
            elif not event.instant:
                reason = "no Instant label"
            elif not event.benchmark:
                reason = "outside benchmark"
            elif meta.duration is None or meta.duration < 0:
                reason = "unknown show"
            elif meta.answer - meta.duration < last:
                reason = "overlap"
            else:
                reason = "paired"
                counts["paired_original_metadata"] += not meta.substituted
                b = take("boundary", event)
            counts[reason] += 1
            line = encode([current, ordinal, meta.card, previous.get(meta.card), event.grade,
                           meta.substituted, reason, a, b])
            staging.write(line)
            output.update(line)
            previous[meta.card], last = ordinal, meta.answer
        end = object()
        if any(next(stream, end) is not end for stream in streams.values()):
            raise ValueError("extra probability")
        actual = dict(counts=dict(counts), pins={k: v.hexdigest() for k, v in pins.items()})
        if not counts["paired"] or actual != expected:
            raise ValueError("unverified coverage or content")
        staging.seek(0)
        copyfileobj(staging, target)
    return output.hexdigest()
