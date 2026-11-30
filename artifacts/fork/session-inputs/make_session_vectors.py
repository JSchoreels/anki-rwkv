"""Synthetic parity vectors for the fork's session inputs (SM179).

Builds synthetic review histories (no dataset row, no donation: every timestamp, card id, rating and duration comes
from the rules and the seeded generator below), computes the six session inputs with the training code itself
(`rwkv/extra_inputs.py` of the training tree, SM179_INPUTS=session) and writes them, raw and z-scored, as the fork's
test vectors `rslib/src/rwkv/testdata/session-inputs-vectors.json.gz`.

Usage: python make_session_vectors.py <training tree> <output .json.gz>
  e.g. python make_session_vectors.py C:/Users/jonat/workspace/wt/sm179-run session-inputs-vectors.json.gz
"""
import gzip
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

MINUTE = 60_000
HOUR = 60 * MINUTE
DAY = 24 * HOUR
T0 = 1_700_000_000_000  # an arbitrary synthetic epoch (ms)


class History:
    """Reviews in answer order: (card id, show ms, duration ms, rating). `gap` = ms from the previous answer to the
    next show (may be negative: a show before the previous answer)."""

    def __init__(self, name):
        self.name = name
        self.rows = []
        self.answer = None

    def add(self, card, gap_ms, duration_ms, rating):
        show = T0 if self.answer is None else self.answer + gap_ms
        self.rows.append((int(card), int(show), int(duration_ms), int(rating)))
        self.answer = show + duration_ms
        return self


def boundaries():
    """Session starts at gaps just below, at and above 30 minutes, and 10 / 60 minute window edges."""
    h = History("boundaries")
    h.add(1, 0, 5_000, 3)
    for gap in [29 * MINUTE, 30 * MINUTE, 31 * MINUTE, 30 * MINUTE - 1, 30 * MINUTE + 1, 30 * MINUTE - 1000,
                29 * MINUTE + 59_999, 0, 1, 999, 1000, 1001]:
        h.add(2, gap, 4_000, 3)
        h.add(3, 2_000, 6_000, 1)
    # 10-minute and 60-minute windows: answers exactly W, W - 1 and W + 1 ms before a show
    for window in [10 * MINUTE, 60 * MINUTE]:
        h.add(4, 0, 0, 3)  # answer a
        h.add(5, window - 1_000, 1_000, 3)  # show = a + W - 1000, answer = a + W
        h.add(6, 0, 0, 2)  # show = a + W: the answer a is exactly W before this show (counted)
        h.add(7, 1, 0, 4)  # show = a + W + 1: a falls out
        h.add(8, 29 * MINUTE, 0, 3)
    return h


def again_streak():
    h = History("again-streak")
    for i in range(15):
        h.add(10 + i % 3, 20_000, 8_000, 1)
    for i in range(12):
        h.add(10 + i % 3, 15_000, 7_000, 3 if i % 4 else 1)
    h.add(11, 45 * MINUTE, 9_000, 1)  # new session after an Again streak: share restarts at 0
    for i in range(14):
        h.add(12 + i % 2, 10_000, 3_000, 1 if i < 11 else 2)
    return h


def long_gaps():
    h = History("long-gaps")
    h.add(20, 0, 12_000, 3)
    for gap in [DAY, 3 * DAY, 30 * DAY, 400 * DAY, 2 * HOUR, 59 * MINUTE, 61 * MINUTE, 10 * MINUTE, 9 * MINUTE,
                11 * MINUTE, 7 * DAY + 13 * MINUTE]:
        for j in range(3):
            h.add(20 + j, gap if j == 0 else 30_000, 10_000 + 1000 * j, 1 + (j % 4))
    return h


def first_review():
    return History("first-review").add(30, 0, 7_000, 2)


def overlap():
    """Shows before the previous answer (negative gap, clamped to 0), zero durations, equal timestamps."""
    h = History("overlap")
    h.add(40, 0, 60_000, 3)
    for gap, duration in [(-5_000, 10_000), (-60_000, 60_000), (0, 0), (0, 0), (-1, 1), (5, 0), (-30_000, 20_000)]:
        h.add(41, gap, duration, 3)
    return h


def interleaved(seed, cards, reviews, name):
    """Many cards interleaved: random sessions over weeks, random ratings and durations (some 0, some 60 s)."""
    rng = np.random.default_rng(seed)
    h = History(name)
    for i in range(reviews):
        if i == 0:
            gap = 0
        elif rng.random() < 0.04:  # a new session (or a near miss around 30 minutes)
            gap = int(rng.choice([rng.integers(25 * MINUTE, 35 * MINUTE), rng.integers(1, 10) * DAY // 3,
                                  rng.integers(31 * MINUTE, 20 * HOUR)]))
        elif rng.random() < 0.02:
            gap = int(-rng.integers(0, 20_000))  # shown before the previous answer
        else:
            gap = int(rng.exponential(25_000))
        duration = int(rng.choice([0, 60_000, int(rng.integers(500, 45_000))], p=[0.02, 0.03, 0.95]))
        rating = int(rng.choice([1, 2, 3, 4], p=[0.18, 0.07, 0.68, 0.07]))
        h.add(int(rng.integers(1, cards + 1)) * 1_000 + 7, gap, duration, rating)
    return h


def main():
    tree, out = Path(sys.argv[1]), Path(sys.argv[2])
    os.environ["SM179_INPUTS"] = "session"
    sys.path.insert(0, str(tree))
    from rwkv import extra_inputs as ei  # the training code (SM179)
    assert ei.MODE == "session" and ei.COLUMNS == ei.SESSION
    commit = subprocess.run(["git", "-C", str(tree), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()

    histories = [first_review(), boundaries(), again_streak(), long_gaps(), overlap(),
                 interleaved(179, 40, 1_500, "interleaved-40"), interleaved(1790, 400, 3_000, "interleaved-400")]
    users = []
    for h in histories:
        card, show, duration, rating = (np.array(c, dtype=np.int64) for c in zip(*h.rows))
        gap, n10, n60, minutes, position, _first = ei.session_raw(show, duration)
        values = ei.session_values(show, duration, rating)
        z = np.stack([(values[name] - ei.SCALE[name][0]) / ei.SCALE[name][1] for name in ei.SESSION], axis=1)
        users.append({
            "name": h.name,
            # card id, show ms, duration ms, rating
            "reviews": [list(r) for r in h.rows],
            # raw: gap s, n10, n60, minutes, position, Again share (training values before log1p and scaling)
            "raw": [[float(gap[i]), int(n10[i]), int(n60[i]), float(minutes[i]), int(position[i]),
                     float(values["sm179_sess_again"][i])] for i in range(len(h.rows))],
            "z": [[float(v) for v in row] for row in z],
        })
    doc = {
        "about": "Synthetic session-input (SM179) parity vectors: no dataset row. Generated by anki-rwkv "
                 "artifacts/fork/session-inputs/make_session_vectors.py from rwkv/extra_inputs.py",
        "training_tree_commit": commit,
        "columns": ei.SESSION,
        "scale": [list(ei.SCALE[name]) for name in ei.SESSION],
        "session_gap_seconds": ei.SESSION_GAP_SECONDS,
        "again_window": ei.AGAIN_WINDOW,
        "users": users,
    }
    data = json.dumps(doc, separators=(",", ":")).encode()
    with open(out, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as f:
        f.write(data)
    print(f"{out}: {sum(len(u['reviews']) for u in users)} reviews in {len(users)} histories, tree {commit}")


if __name__ == "__main__":
    main()
