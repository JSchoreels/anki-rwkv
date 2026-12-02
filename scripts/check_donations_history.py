"""History-by-upload-time rules of the campaign page on synthetic arrivals; CPU only, no real data.

  python scripts/check_donations_history.py

Cases: points sit on the 15-minute grid and each adds 5+ donors (bins merged forward), the last point holds every
file before the cutoff, published points stay frozen (a late file counts in the next point), and the privacy check
of publish_donations_page refuses a history whose step is one donor, an off-grid time or extra fields.
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import donations_incremental as inc  # noqa: E402
import publish_donations_page as pub  # noqa: E402

MIN = 60_000
T0 = inc.parse_iso("2026-11-26T00:00Z") + 2 * MIN  # first upload at 00:02


def data(donor_times, reviews_per_donor=1_000):
    """compute()-like arrival data: one file per donor, each with its own reviews."""
    arrivals = {}
    for t in donor_times:
        arrivals[t] = arrivals.get(t, 0) + reviews_per_donor
    return {"arrivals": arrivals, "donors": list(donor_times), "collections": list(donor_times)}


class History(unittest.TestCase):
    def test_points_merge_until_five_donors(self):
        times = [T0] * 6 + [T0 + k * 7 * MIN for k in range(1, 13)]  # 6 at once, then one every 7 minutes
        pts = inc.history_points(data(times), T0, [], inc.parse_iso("2026-11-26T03:00Z"))
        self.assertEqual(pts[0]["t"], "2026-11-26T00:15Z")
        self.assertEqual(pts[0]["donors"], 7)  # the 6 first ones and the one at 00:09
        for a, b in zip(pts, pts[1:]):
            self.assertGreaterEqual(b["donors"] - a["donors"], 5)
        self.assertEqual(pub.history_problems(pts), [])
        self.assertEqual([p["donors"] for p in pts], [7, 12, 18])  # 00:15, 00:45, 01:30
        self.assertEqual(pts[-1]["reviews"], 18_000)

    def test_frozen_points_and_late_file(self):
        times = [T0 + k * MIN for k in range(10)]
        cut = inc.parse_iso("2026-11-26T00:15Z")
        first = inc.history_points(data(times), T0, [], cut)
        self.assertEqual([p["t"] for p in first], ["2026-11-26T00:15Z"])
        # a late file (arrival before the published point) and 5 new donors: counted in the next point only
        later = times + [T0 + 3 * MIN] + [cut + k * MIN for k in range(1, 5)]
        pts = inc.history_points(data(later), T0, first, inc.parse_iso("2026-11-26T00:30Z"))
        self.assertEqual(len(pts), 1)
        self.assertEqual(pts[0]["donors"] - first[-1]["donors"], 5)
        self.assertEqual(pub.history_problems(first + pts), [])

    def test_privacy_check_refuses_single_donor_steps(self):
        ok = [{"t": "2026-11-26T00:15Z", "donors": 10, "reviews": 5, "collections": 10},
              {"t": "2026-11-26T00:45Z", "donors": 15, "reviews": 9, "collections": 16}]
        self.assertEqual(pub.history_problems(ok), [])
        one = ok + [{"t": "2026-11-26T01:00Z", "donors": 16, "reviews": 12, "collections": 17}]
        self.assertTrue(any("fewer than 5" in p for p in pub.history_problems(one)))
        off_grid = [dict(ok[0], t="2026-11-26T00:17Z")]
        self.assertTrue(any("grid" in p for p in pub.history_problems(off_grid)))
        extra = [dict(ok[0], file="x")]
        self.assertTrue(any("keys" in p for p in pub.history_problems(extra)))
        doc = {"inventory_run": "2026-11-26T00:45Z",
               "donations": {"donors_with_reviews": 15, "reviews_unique": 9, "collections": 16}}
        self.assertEqual(pub.history_problems(ok, doc), [])
        doc["donations"]["reviews_unique"] = 10
        self.assertTrue(any("last point" in p for p in pub.history_problems(ok, doc)))


if __name__ == "__main__":
    unittest.main()
