"""History-by-upload-time rules of the campaign page on synthetic arrivals; CPU only, no real data.

  python scripts/check_donations_history.py

Cases: points sit on the 15-minute grid and each adds 5+ donors (bins merged forward), the last point holds every
file before the cutoff, published points stay frozen (a late file counts in the next point), and the privacy check
of publish_donations_page refuses a history whose step is one donor, an off-grid time or extra fields. The donor-size
histogram: exact half-decade bins, sparse tail and inner bins merged until each holds 5+ donors, an open last bin, a
rounded median, and the privacy check refusing small bins, unknown keys, bins that miss donors and the old buckets.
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


class DonorSizeHistogram(unittest.TestCase):
    def test_log_bins_exact_on_integer_edges(self):
        self.assertEqual([inc.log_edge(k) for k in range(9)], [1, 3, 10, 32, 100, 316, 1000, 3162, 10000])
        for c, k in ((1, 0), (2, 0), (3, 1), (9, 1), (10, 2), (31, 2), (32, 3), (3161, 6), (3162, 7), (9999, 7),
                     (10_000, 8), (999_999, 11), (1_000_000, 12)):
            self.assertEqual(inc.log_bin_index(c), k, c)
        self.assertEqual(inc.log_bin_counts([0, 1, 5, 5, 12, 0]), [1, 2, 1])
        self.assertEqual(inc.median_positive([0, 4, 1, 10, 7]), 5.5)

    def test_sparse_bins_merged_and_open_ends(self):
        counts = [1, 0, 0, 2, 4, 30, 3, 40, 80, 9, 2, 1]  # sparse low tail, one sparse inner bin, sparse high tail
        h = pub.donor_size_hist(counts, 31_234.5)
        bins = h["bins"]
        self.assertTrue(all(b["donors"] >= 5 for b in bins))
        self.assertEqual(sum(b["donors"] for b in bins), sum(counts))
        self.assertEqual((bins[0]["lo"], bins[-1]["hi"]), (1, None))
        self.assertEqual(bins[0], {"lo": 1, "hi": 316, "donors": 7})  # 1 + 2 + 4 below 316 reviews
        self.assertEqual(bins[1], {"lo": 316, "hi": 3162, "donors": 33})  # the sparse 3 joined its smaller neighbour
        self.assertEqual(bins[-1], {"lo": 31623, "hi": None, "donors": 12})  # 9 + 2 + 1 from 31,623 up
        self.assertEqual(h["median_reviews"], 31_000)
        self.assertEqual(pub.hist_problems(h, sum(counts)), [])

    def test_privacy_check_refuses_unsafe_histograms(self):
        h = pub.donor_size_hist([10, 20, 30], 40)
        self.assertEqual(pub.hist_problems(h, 60), [])
        small = {**h, "bins": [dict(h["bins"][0], donors=4), *h["bins"][1:]]}
        self.assertTrue(any("fewer than 5" in p for p in pub.hist_problems(small, 54)))
        self.assertTrue(any("sum" in p for p in pub.hist_problems(h, 61)))
        self.assertTrue(any("keys" in p for p in pub.hist_problems({**h, "max_reviews": 9}, 60)))
        extra_bin = {**h, "bins": [dict(h["bins"][0], max=9), *h["bins"][1:]]}
        self.assertTrue(any("keys" in p for p in pub.hist_problems(extra_bin, 60)))
        closed = {**h, "bins": [*h["bins"][:-1], dict(h["bins"][-1], hi=1000)]}
        self.assertTrue(any("open" in p for p in pub.hist_problems(closed, 60)))
        exact_min = {**h, "bins": [dict(h["bins"][0], lo=3), *h["bins"][1:]]}
        self.assertTrue(pub.hist_problems(exact_min, 60))
        self.assertTrue(any("median" in p for p in pub.hist_problems({**h, "median_reviews": 41_234}, 60)))
        # through the document check: the old 5-bucket field and unknown fields are refused
        doc = {"donations": {"donors_with_reviews": 60, "donors_by_reviews_hist": h}}
        self.assertEqual(pub.privacy_problems(doc, None), [])
        self.assertTrue(pub.privacy_problems({"donations": {"donors_with_reviews": 60, "donors_by_reviews_hist": small}},
                                             None))
        self.assertTrue(pub.privacy_problems({"donations": {**doc["donations"], "donors_by_reviews": {"1M+": 1}}},
                                             None))

    def test_build_publishes_the_histogram_only(self):
        agg = {"reviews_unique": 100_000, "donors_with_reviews": 12, "donors_by_reviews_log": [0, 0, 0, 0, 2, 5, 5],
               "reviews_per_donor_median": 512.5}
        d = pub.build(agg, "fp", "2026-11-26T00:15Z")["donations"]
        self.assertNotIn("donors_by_reviews_log", d)
        self.assertNotIn("reviews_per_donor_median", d)
        self.assertEqual(d["donors_by_reviews_hist"]["bins"],
                         [{"lo": 1, "hi": 1000, "donors": 7}, {"lo": 1000, "hi": None, "donors": 5}])
        self.assertEqual(d["donors_by_reviews_hist"]["median_reviews"], 510)


if __name__ == "__main__":
    unittest.main()
