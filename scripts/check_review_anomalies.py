"""Synthetic checks of the public review screen (DQ09). No history files needed."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import review_anomalies as review  # noqa: E402


class ReviewTests(unittest.TestCase):
    def test_exact_thresholds_and_no_mutation(self):
        grade = np.full(10000, 3)
        grade[:10] = 4
        grade[0] = 1
        times = np.r_[np.full(5001, 1000), np.full(4999, np.nan)]
        original = grade.copy(), times.copy()
        flags = review.scan(grade, times)[10000]
        self.assertEqual(flags["intervals"], [(0, 10000)])
        self.assertFalse(flags["fast_90"])
        np.testing.assert_array_equal(grade, original[0])
        np.testing.assert_array_equal(times, original[1])
        times[0] = 0
        self.assertFalse(review.scan(grade, times)[10000]["intervals"])
        times[0] = 100
        grade[1] = 1
        self.assertFalse(review.scan(grade, times)[10000]["intervals"])
        grade[1] = 4
        grade[10] = 4
        self.assertFalse(review.scan(grade, times)[10000]["intervals"])

    def test_controls(self):
        self.assertFalse(review.scan([3] * 9999, [100] * 9999))
        for duration in (0, 1001, None, np.nan, -1):
            result = review.scan([3] * 10000, [duration] * 10000)[10000]
            self.assertTrue(result["rating_only"])
            self.assertFalse(result["intervals"])
        for grades in ([1] * 10000, [2, 3] * 5000):
            self.assertFalse(review.scan(grades, [200] * 10000)[10000]["intervals"])
        for invalid in ([0], [5], [np.nan], [1, 2]):
            with self.assertRaises(ValueError):
                review.scan(invalid, [200])

    def test_last_window_and_recovery(self):
        grades = np.r_[np.ones(513, int), np.full(10000, 4)]
        self.assertEqual(review.scan(grades, np.full(len(grades), 400))[10000]["intervals"], [(513, 10513)])
        grades = np.repeat([2, 1, 3, 1], [12000, 6000, 10000, 2000])
        times = np.full(len(grades), 300)
        flags = review.scan(grades, times)
        self.assertEqual(flags[10000]["intervals"], [(0, 12000), (18000, 28000)])
        items = review.evidence(grades, times, np.arange(len(grades)) // 100, flags)
        self.assertIsNone(items[0]["before"])
        self.assertEqual(items[1]["flag"]["first"], 18001)
        self.assertEqual(items[1]["flag"]["last"], 28000)
        self.assertEqual(items[1]["after"]["reviews"], 2000)

    def test_overlap_across_window_sizes(self):
        grades, times = np.full(113333, 3), np.full(113333, 200)
        flags = review.scan(grades, times)
        items = review.evidence(grades, times, np.zeros(len(grades)), flags)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["flag"]["reviews"], len(grades))
        self.assertEqual(items[0]["windows"], list(review.WINDOWS))
        self.assertIsNone(items[0]["after"])

    def test_no_access_on_split_drift_or_overlap(self):
        with patch.object(review.dq, "sha256", return_value="changed"), \
                patch.object(review.dq, "read_json") as read:
            with self.assertRaises(ValueError):
                review.public_inputs()
            read.assert_not_called()
        overlap = dict(train_users=list(range(2000, 10000)), validation_users=[1], final_test_users=[2222])
        with patch.object(review.dq, "sha256", return_value=review.SPLIT_SHA256), \
                patch.object(review.dq, "read_json", return_value=overlap), \
                patch.object(review.dq, "verify_view") as access:
            with self.assertRaises(ValueError):
                review.public_inputs()
            access.assert_not_called()

    def test_timestamp_alignment(self):
        timed = pa.table(dict(__index_level_0__=[10, 11, 12], rating=[3, 3, 4], duration=[100, 110, 150],
                              review_time=[0, 190, 350]))
        original = timed.take([1, 0, 2])
        self.assertEqual(review.gap_stats(original, timed, 0, 3)["gap_ms_p25_p50_p75"], [200, 200, 200])
        self.assertIsNone(review.gap_stats(original, timed, 1, 3))
        self.assertIsNone(review.gap_stats(timed, timed.take([1, 1, 2]), 0, 3))


if __name__ == "__main__":
    unittest.main()
