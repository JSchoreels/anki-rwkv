"""Descriptive attribution of a matched scheduling penalty on invented rows only."""
from collections import Counter, defaultdict
from dataclasses import astuple, replace
from hashlib import sha256
from io import BytesIO
import json
from math import fsum, isclose, log, log1p

from check_session_endpoints import Review
from session_export import Event
from session_join import encode, join

# Milliseconds from the last completed answer to this show. Missing and overlapping
# clocks are never assumed to mark a session boundary.
GAPS = {9: [0, 1800000, None, -1, 1799999, 1800001],
        3: [1000, 500, 3000], 7: [1800000, 3600000]}
EXPECTED = {9: {2: "within", 3: "reset", 6: "within", 7: "reset"},
            3: {2: "within", 3: "within", 4: "within"},
            7: {2: "reset", 3: "reset"}}


def pin(rows):
    return sha256(b"".join(map(encode, rows))).hexdigest()


def manifest_pin(manifest):
    return pin([*astuple(e), *astuple(m)] for e, m in manifest)


def source():
    events = []
    for user, gaps in GAPS.items():
        answer = 0
        for i, gap in enumerate([0, *gaps], 1):
            answer += 100 + (0 if gap is None else gap)
            grade = 1 if i % 2 else 3
            events.append((Event(user, i, grade, True, True),
                           Review(user + 100, answer, None if gap is None else 100)))
    return events


def probability(user, ordinal, arm, clock):
    # No timing, grade or subsequent membership input.
    if arm == "control":
        return .5
    return (5 + (user + ordinal) % 4 + (2 if clock == "live" else 0)) / 16


def evidence(events, arm):
    live, boundary = [], []
    for e, _ in events:
        for clock, target in (("live", live), ("boundary", boundary)):
            if clock == "boundary" and e.review not in EXPECTED[e.history]:
                continue
            p = probability(e.history, e.review, arm, clock)
            target.append((e.history, e.review, clock, e.grade, 1.-p, p))
    counts = dict(events=14, substituted=0, labels=14, passes=6, benchmark_labels=14,
                  new=3, paired=9, paired_original_metadata=9, overlap=1)
    counts["unknown show"] = 1
    control = dict(counts=counts, pins=dict(manifest=manifest_pin(events),
                                          live=pin(live), boundary=pin(boundary)))
    stream = BytesIO()
    digest = join(events, live, boundary, control, stream)
    assert digest == sha256(stream.getvalue()).hexdigest()
    return [json.loads(row) for row in stream.getvalue().splitlines()]


def reduce_rows(events, expected_pin, control, history):
    if manifest_pin(events) != expected_pin:
        raise ValueError("clock provenance")
    last, seen, sums = {}, {}, defaultdict(list)
    exclusions = Counter()
    for (e, m), a, b in zip(events, control, history, strict=True):
        u, i = e.history, e.review
        prior = seen.get((u, m.card))
        if prior is None:
            reason = "new"
        elif m.duration is None or m.duration < 0:
            reason = "unknown show"
        elif m.answer - m.duration < last[u]:
            reason = "overlap"
        else:
            reason = "paired"
        identity = [u, i, m.card, prior, e.grade, m.substituted, reason]
        if a[:7] != identity or b[:7] != identity:
            raise ValueError("unmatched evidence")
        if reason == "paired":
            scope = "reset" if m.answer - m.duration - last[u] >= 1800000 else "within"
            for arm, row in (("control", a), ("history", b)):
                for clock, evidence_row in zip(("live", "boundary"), row[7:], strict=True):
                    p = evidence_row[2]
                    loss = -log(p) if e.grade > 1 else -log1p(-p)
                    sums[u, arm, clock, scope].append(loss)
        else:
            exclusions[reason] += 1
        # The previous answer is global within the history, even on an excluded row.
        last[u] = m.answer
        seen[u, m.card] = i
    return sums, exclusions


def check():
    if not __debug__:
        raise RuntimeError("Assertions required")
    events = source()
    witness = manifest_pin(events)
    arms = [evidence(events, arm) for arm in ("control", "history")]
    sums, skipped = reduce_rows(events, witness, *arms)
    assert skipped == {"new": 3, "unknown show": 1, "overlap": 1}
    missing = 0
    contributions = defaultdict(list)
    direct = defaultdict(list)
    for user, selected in EXPECTED.items():
        n = len(selected)
        for scope in ("reset", "within"):
            indices = [i for i in selected if selected[i] == scope]
            missing += not indices
            for arm in ("control", "history"):
                for clock in ("live", "boundary"):
                    values = sums[user, arm, clock, scope]
                    assert len(values) == len(indices)
                    # Independent grade probabilities from the predetermined event schedule.
                    observed = [probability(user, i, arm, clock) for i in indices]
                    oracle = [-log(1-p if i % 2 else p) for i, p in zip(indices, observed)]
                    assert all(isclose(v, w, abs_tol=1e-14)
                               for v, w in zip(values, oracle, strict=True))
                    mean = fsum(values) / len(values) if values else None
                    assert (mean is None) == (not indices)
                    contributions[arm, clock, scope].append(fsum(values) / n)
        for arm in ("control", "history"):
            for clock in ("live", "boundary"):
                values = [probability(user, i, arm, clock) for i in selected]
                losses = [-log(p if not i % 2 else 1-p) for i, p in zip(selected, values)]
                direct[arm, clock].append(fsum(losses) / n)
    assert missing == 2

    def mean(rows):
        assert len(rows) == len(EXPECTED)
        return fsum(rows) / len(rows)

    def contrast(table, suffix):
        return {clock: mean(table[("history", clock, *suffix)]) -
                       mean(table[("control", clock, *suffix)]) for clock in ("live", "boundary")}

    total = contrast(direct, ())
    parts = {s: contrast(contributions, (s,)) for s in ("within", "reset")}
    for clock in total:
        assert isclose(total[clock], fsum(p[clock] for p in parts.values()), abs_tol=1e-14)
    penalty = {k: v["boundary"] - v["live"] for k, v in parts.items()}
    assert isclose(fsum(penalty.values()), total["boundary"]-total["live"], abs_tol=1e-14)
    # Reject swapped timestamps even where classifications and aggregates survive.
    swapped = events.copy()
    for i, j in ((9, 10), (10, 9)):
        swapped[i] = (events[i][0], replace(events[i][1], answer=events[j][1].answer))
    drift = events.copy()
    drift[8] = (events[8][0], replace(events[8][1], duration=99))
    changed = arms[1].copy()
    changed[1], changed[2] = changed[2], changed[1]
    faults = 0
    for times, other in [(swapped, arms[1]), (drift, arms[1]), (events, changed), (events, arms[1][:-1])]:
        try:
            reduce_rows(times, witness, arms[0], other)
        except ValueError:
            faults += 1
        else:
            raise RuntimeError("Missed altered identity")
    sizes = {k: sum(len(v) for (u, a, c, s), v in sums.items()
                    if s == k and a == "control" and c == "live") for k in parts}
    return dict(paired=sum(sizes.values()), **sizes, absent=missing, rejected=faults,
                excluded=dict(skipped), contrast=total, contributions=penalty, real_verdict=None)
