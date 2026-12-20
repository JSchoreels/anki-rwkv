"""Audit one Tiny pilot row against independent event and slice evidence.

Pure Python, in-memory only. The self-check uses a fabricated prefix.
"""
from collections import Counter, defaultdict
from hashlib import sha256
import json


def outcome_digest(uid, events, grades):
    payload = json.dumps([uid, events, grades], allow_nan=False).encode("ascii")
    return sha256(payload).hexdigest()


def reconstruct(uid, prefix):
    """Use ordered (card, note, state, days, grade, show_ms, duration_ms) tuples."""
    if len(prefix) != 16384:
        raise ValueError("incomplete prefix")
    events, grades = [], []
    slices = {key: [] for key in ("all", "strict_clock", "difficult", "leech", "sibling")}
    note_by_card = {}
    reviewed = defaultdict(set)
    failures = Counter()
    flagged = set()
    latest = None
    for i, (card, note, state, days, grade, show, duration) in enumerate(prefix):
        if grade not in (1, 2, 3, 4) or card is None or duration < 0:
            raise ValueError("invalid event")
        owner = ("card", card) if note is None else ("note", note)
        if note_by_card.setdefault(card, owner) != owner:
            raise ValueError("changed note")
        # In the pinned loader elapsed_days == -1 marks first reviews.
        if days != -1:
            events.append(i)
            grades.append(grade)
            if i >= 1000:
                slices["all"].append(i)
                if 0 < duration < 60000 and (latest is None or show >= latest):
                    slices["strict_clock"].append(i)
                if failures[card] >= 3:
                    slices["difficult"].append(i)
                if owner in flagged:
                    slices["leech"].append(i)
                if any(other != card for other in reviewed[owner]):
                    slices["sibling"].append(i)
        if state == 2 and days > 0:
            reviewed[owner].add(card)
            if grade == 1:
                failures[card] += 1
                if failures[card] >= 8:
                    flagged.add(owner)
        end = show + duration
        latest = end if latest is None else max(latest, end)
    return events, grades, slices


def verify_coverage(uid, prefix, row):
    """Supplement the internal receipt checks with independently supplied source rows."""
    events, grades, slices = reconstruct(uid, prefix)
    if row["phase"] != "pilot" or row["labels"] != len(events):
        raise ValueError("phase or labels")
    if row["outcomes"] != outcome_digest(uid, events, grades):
        raise ValueError("outcome identity")
    if set(row["metrics"]) != set(slices):
        raise ValueError("slice keys")
    for key, positions in slices.items():
        stats = row["metrics"][key]
        recalled = sum(prefix[i][4] != 1 for i in positions)
        if len(stats) != 4 or any(len(v) != 15 or v[0] != len(positions) or v[3] != recalled
                                  for v in stats):
            raise ValueError("slice counts")
    return slices


def check():
    # Fixed independent expectations, including a same-day retry, a delayed
    # query after a capped interval, and two cards with unknown note IDs.
    uid = 37
    shared = 2**54 + 1
    prefix = []
    for i in range(16384):
        show = i * 2000 + (60000 if i >= 1003 else 0)
        note = shared if i in (0, 1) else None
        prefix.append((i, note, 0, -1, 3, show, 1000))

    def put(i, card, grade, state=2, days=1, duration=1000):
        prefix[i] = (card, prefix[card][1], state, days, grade, prefix[i][5], duration)

    for i in range(990, 997):
        put(i, 0, 1)
    put(997, 1, 3)
    put(998, 0, 1, days=0)
    put(999, 0, 1, state=3)
    put(1000, 0, 1)  # Eighth failure becomes visible only after this query.
    put(1001, 1, 2, duration=60000)
    put(1002, 0, 4, state=3, days=0)
    put(1003, 2, 1)
    put(1004, 3, 1, days=0, duration=0)
    put(1005, 2, 1)
    put(1006, 2, 1)
    put(1007, 2, 4)
    expected = dict(all=list(range(1000, 1008)), strict_clock=[1000, 1003, 1005, 1006, 1007],
                    difficult=[1000, 1002, 1007], leech=[1001, 1002], sibling=[1000, 1001, 1002])
    counts = dict(all=(8, 3), strict_clock=(5, 1), difficult=(3, 2), leech=(2, 2), sibling=(3, 2))
    labels = [1] * 7 + [3, 1, 1, 1, 2, 4, 1, 1, 1, 1, 4]
    events = list(range(990, 1008))
    # Only totals and recall counts are tested here. Other fields are placeholders.
    def metrics(values):
        return {key: [[n, n, n, y, y, *([0] * 10)] for _ in range(4)]
                for key, (n, y) in values.items()}

    row = dict(phase="pilot", labels=18, outcomes=outcome_digest(uid, events, labels),
               metrics=metrics(counts))
    if verify_coverage(uid, prefix, row) != expected:
        raise AssertionError("incorrect event membership")

    rejected = []
    def reject(name, source=prefix, **edits):
        try:
            verify_coverage(uid, source, dict(row, **edits))
        except ValueError:
            rejected.append(name)
        else:
            raise AssertionError(name)

    reject("truncated", prefix[:-1])
    reject("wrong history", outcomes=outcome_digest(uid + 1, events, labels))
    reject("shifted repeats", outcomes=outcome_digest(uid, [i + 1 for i in events], labels))
    reject("swapped grades", outcomes=outcome_digest(uid, events, labels[:-2] + labels[-2:][::-1]))
    reject("wrong repeat total", labels=17)
    reject("wrong phase", phase="train")
    for key, (n, y) in counts.items():
        reject(key + " events", metrics=metrics(dict(counts, **{key: (n + 1, y)})))
        reject(key + " recalls", metrics=metrics(dict(counts, **{key: (n, y - 1)})))
    # An equal-count substitution cannot be detected from the archived totals.
    # Shift strict eligibility from one failed review to another, preserving grades.
    shifted = prefix.copy()
    for i, duration in [(1003, 0), (1004, 1000)]:
        shifted[i] = (*shifted[i][:-1], duration)
    alternate = verify_coverage(uid, shifted, row)
    if alternate["strict_clock"] != [1000, 1004, 1005, 1006, 1007]:
        raise AssertionError("missing ambiguity control")
    return dict(synthetic=True, reviews=len(prefix), labels=len(events), primary=len(expected["all"]),
                slices=len(expected), rejected=rejected, equal_count_ambiguity=True)
