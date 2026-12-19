"""Synthetic, standard-library checks for ordered Instant evidence."""

import io
import json
import math
import unittest
from hashlib import sha256

from session_export import Event, write_events


class ExportChecks(unittest.TestCase):
    reference = [
        Event(3, 1, 3, False, True),
        Event(3, 2, 1, True, False),
        Event(3, 8, 2, True, True),
        Event(3, 9, 3, True, True),
        Event(1, 1, 4, True, False),
    ]
    weights = [None, (1, 2, 3, 4), (2, 3, 4, 1), (2, 4, 1, 3), (3, 2, 1, 4)]
    counts = dict(labels=4, passes=3, intersection=2)

    def setUp(self):
        self.rows = [(e, list(map(math.log, w)) if w else None)
                     for e, w in zip(self.reference, self.weights, strict=True)]

    def test_pool_and_chunks(self):
        data = io.BytesIO()
        digest = write_events(self.reference, [self.rows], data, **self.counts)
        self.assertEqual(digest, sha256(data.getvalue()).hexdigest())
        for cut in range(6):
            stream = io.BytesIO()
            chunks = (self.rows[:cut], [], self.rows[cut:])
            self.assertEqual(write_events(iter(self.reference), chunks, stream, **self.counts), digest)
            self.assertEqual(stream.getvalue(), data.getvalue())
        rows = list(map(json.loads, data.getvalue().splitlines()))
        self.assertIsNone(rows[0]["ce4"])
        self.assertIsNone(rows[0]["binary"])
        ce = math.fsum(r["ce4"] for r in rows[1:])
        binary = math.fsum(r["binary"] for r in rows[1:])
        self.assertAlmostEqual(ce, -math.log(.1 * .3 * .1 * .4))
        self.assertAlmostEqual(binary, -math.log(.1 * .8 * .8 * .7))
        self.assertAlmostEqual(ce - binary, -math.log(3/8 * 1/8 * 4/7))

    def test_clipping(self):
        data = io.BytesIO()
        self.rows[1] = self.reference[1], [-1000, 0, 0, 0]
        self.rows[2] = self.reference[2], [1000, 0, 0, 0]
        write_events(self.reference, [self.rows], data, **self.counts)
        for row in list(map(json.loads, data.getvalue().splitlines()))[1:3]:
            self.assertAlmostEqual(row["binary"], -math.log(1e-5))
            self.assertGreaterEqual(row["ce4"], 1000)

    def test_fail_closed(self):
        def reject(rows, ref=self.reference, **changes):
            sink = io.BytesIO()
            with self.assertRaises(ValueError):
                write_events(ref, [rows[:2], rows[2:]], sink, **(self.counts | changes))
            self.assertEqual(sink.getvalue(), b"")

        r = self.rows
        reject(r[:-1])
        reject(r + [r[-1]])
        reject(r[:2] + r[3:4] + r[2:3] + r[4:])
        for bad in (r + [r[-1]], r + [r[1]]):
            reject(bad, [event for event, _ in bad], labels=5, passes=4, intersection=2)
        for event in (Event(3, 8, 4, True, True), Event(3, 8, 2, False, True),
                      Event(3, 8, 2, True, False), Event(3, 7, 2, True, True)):
            reject(r[:2] + [(event, r[2][1])] + r[3:])
        for logits in (None, [1, 2, 3], [0, 1, 2, math.nan]):
            reject(r[:2] + [(self.reference[2], logits)] + r[3:])
        reject([(self.reference[0], [0]*4)] + r[1:])
        for key in self.counts:
            reject(r, **{key: self.counts[key] - 1})


if __name__ == "__main__":
    unittest.main()
