"""Check session boundaries, backup grouping and the public aggregate (DQ10)."""
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import review_sessions as s, review_dedup as rd  # noqa: E402
from scripts import publish_review_relations as publish  # noqa: E402


class SessionChecks(unittest.TestCase):
    def test_exact_break_measured_from_answer_to_show(self):
        answer = np.array([100, 30*s.MINUTE + 199, 60*s.MINUTE + 299])
        duration = np.array([100, 100, 100])
        self.assertEqual(s.session_spans(answer, duration, 30).tolist(), [30*s.MINUTE + 199, 100])
        self.assertEqual(s.session_spans(answer, duration, 10).tolist(), [100, 100, 100])

    def test_four_hours_inclusive_and_short_breaks(self):
        answer = np.arange(25) * 10 * s.MINUTE
        timing = s.measure(answer[::-1], np.zeros(25, int), np.full(25, 3), set())
        self.assertEqual(timing[30], dict(longest=4, sessions=1, frequency=1))
        self.assertEqual(timing[10]["frequency"], 0)
        answer[-1] -= 1
        self.assertEqual(s.measure(answer, np.zeros(25), np.full(25, 3), set())[30]["frequency"], 0)

    def test_long_day_broken_into_short_sessions(self):
        spans = s.session_spans(np.arange(18) * s.HOUR, np.full(18, 30_000), 30)
        self.assertEqual(len(spans), 18)
        self.assertEqual(spans.max(), 30_000)
        self.assertEqual(s.session_spans(np.array([10*s.HOUR]), np.array([8*s.HOUR]), 30).tolist(), [0])

    def test_no_double_count_for_a_repeated_backup(self):
        with TemporaryDirectory() as tmp:
            cache = Path(tmp)
            for name in ("left", "right"):
                path = cache / "files" / name
                path.mkdir(parents=True)
                events = np.array([(12000, 1, 3, 10, True), (42000, 1, 4, 50, True)], dtype=rd.EVENT_DT)
                np.save(path / "0.ev.npy", events)
            cols = [{"ckey": name + ":0", "n": 2} for name in ("left", "right")]
            out = s.campaign_events(cache, cols, [0, 1])
            self.assertEqual(out["id"].tolist(), [12000, 42000])
            self.assertEqual(out.dtype.names, ("id", "ease", "time"))

    def test_fold_sparse_tail_and_no_exact_small_cells(self):
        result = s.private_counts([[0]*9+[1]*7+[2], [0]*10+[1]*8+[2]*6], [0, 1, 2])
        self.assertEqual(result["lower"], [0, 1])
        self.assertEqual(result["public"], [9, 8])
        self.assertEqual(result["campaign"], [10, 14])
        self.assertIsNone(s.safe(4, 1000))
        self.assertIsNone(s.safe(999, 1000))
        self.assertEqual(s.safe(5, 1000), 5)

    def test_public_page_contains_only_aggregate_patterns(self):
        root = publish.ROOT / "docs/data-quality"
        data = json.loads((root / "patterns.json").read_text(encoding="utf-8"))
        publish.check_patterns(data)
        page = (root / "index.html").read_text(encoding="utf-8")
        self.assertIn(publish.pattern_panel(), page)
        self.assertNotIn('id="local-flags"', page)
        self.assertNotIn('"publicFlags":', page)
        self.assertEqual(page.count('id="scope"'), 1)

    def test_reject_unsafe_and_inconsistent_aggregates(self):
        path = publish.ROOT / "docs/data-quality/patterns.json"
        for field in ("extra", "window", "total", "sparse", "threshold"):
            data = json.loads(path.read_text(encoding="utf-8"))
            if field == "extra":
                data["campaign"]["users"] = [23]
            elif field == "window":
                data["campaign"]["windows"][0][2] = 2
            elif field == "total":
                data["bins"]["speed"]["campaign"][0] += 1
            elif field == "sparse":
                counts = data["bins"]["dominance"]["campaign"]
                counts[0] += counts[-1] - 4
                counts[-1] = 4
            else:
                data["public"]["breaks"]["5"]["long"] += 1
            with self.subTest(field=field), self.assertRaises(ValueError):
                publish.check_patterns(data)


if __name__ == "__main__":
    unittest.main()
