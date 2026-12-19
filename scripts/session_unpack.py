"""Reassemble Instant evidence from prepared CPU batches and their source samples."""

from dataclasses import dataclass

from session_export import write_events


@dataclass(frozen=True)
class PackedRow:
    history: int
    review: int | None
    label_key: int
    labels: tuple
    token: tuple | None  # (history, source ordinal, four logits)


def unpack(samples, batch, tokens):
    """Keep the original sample list. The prepared tensor alone has no user IDs."""
    if batch.labels.shape[:2] != batch.label_review_th.shape or len(samples) != len(batch.labels):
        raise ValueError("batch layout")
    for sample, labels, keys, predictions in zip(
        samples, batch.labels, batch.label_review_th, tokens, strict=True
    ):
        ordinals = sample.review_ths.tolist()
        if len(ordinals) > len(keys):
            raise ValueError("truncated sample")
        for i, (row, key, token) in enumerate(zip(labels.tolist(), keys.tolist(), predictions, strict=True)):
            review = ordinals[i] if i < len(ordinals) else None
            yield PackedRow(sample.user_id, review, key, tuple(row), token)


def restore(manifest, rows):
    expected = {(e.history, e.review): e for e in manifest}
    if len(expected) != len(manifest):
        raise ValueError("duplicate manifest")
    updates = set()
    queries = {}
    for row in rows:
        if len(row.labels) != 7:
            raise ValueError("label layout")
        if row.review is None:
            if row.label_key != -1 or any(row.labels) or row.token is not None:
                raise ValueError("padding")
            continue
        key = (row.history, row.review)
        if key not in expected:
            raise ValueError("unknown source")
        _, _, outcome, grade, labeled, _, query = row.labels
        if labeled not in (0, 1) or query not in (0, 1):
            raise ValueError("mask")
        if not query:
            # A true update may carry a later review's grade. Never consume it here.
            if row.token is not None or key in updates:
                raise ValueError("update")
            updates.add(key)
            continue
        event = expected[key]
        if not labeled or not event.instant or key in queries:
            raise ValueError("query mask or duplicate")
        if row.label_key != row.review or grade != event.grade or outcome != (grade > 1):
            raise ValueError("label identity")
        if row.token is None or row.token[:2] != key or len(row.token) != 3:
            raise ValueError("prediction identity")
        queries[key] = row.token[2]
    if updates != set(expected) or queries.keys() != {k for k, e in expected.items() if e.instant}:
        raise ValueError("missing evidence")
    return [(e, queries.get(k)) for k, e in expected.items()]


def write_packed(manifest, rows, target, **counts):
    return write_events(manifest, [restore(manifest, rows)], target, **counts)
