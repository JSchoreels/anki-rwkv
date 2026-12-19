"""Synthetic recall identity, saturation and order checks."""

import json
import unittest

from check_session_auc import auc
from session_recall import f32, recall_rows


class Recall(unittest.TestCase):
    def test_saturated_pairs(self):
        for endpoint in ("live", "boundary"):
            for a, b in ((1.0, f32(1-2e-6)), (f32(2e-6), 0.0)):
                keys = [(0, 1, endpoint, 1), (0, 2, endpoint, 4)]
                clamp = f32(1e-5 if a == 1 else 1-1e-5)
                obs = [(*keys[0], a, clamp), (*keys[1], b, clamp)]
                rows = list(recall_rows(keys, obs, endpoint))
                saved = json.loads(json.dumps(rows, allow_nan=False))
                self.assertEqual(list(map(tuple, saved)), rows)
                self.assertEqual(auc([r[:4]+[r[5]] for r in saved]), (1, 0, 1))
                self.assertEqual(auc([r[:4]+[r[6]] for r in saved]), (.5, 1, 1))
                self.assertNotEqual(sum(r[5] for r in saved), sum(r[6] for r in saved))

    def test_tie_and_faults(self):
        keys = [(0, 1, "live", 1), (0, 2, "live", 3)]
        obs = [(*k, .5, .5) for k in keys]
        rows = list(recall_rows(keys, obs, "live"))
        self.assertEqual(auc([r[:4]+(r[5],) for r in rows]), (.5, 1, 1))
        for bad in (obs[::-1], obs[:-1], obs+obs, [(*keys[0], .25, .5), obs[1]],
                    [(*keys[0], float("nan"), .5), obs[1]]):
            with self.assertRaises(ValueError):
                list(recall_rows(keys, bad, "live"))
        with self.assertRaises(ValueError):
            list(recall_rows(keys, obs, "boundary"))
        with self.assertRaises(ValueError):
            list(recall_rows(keys+keys, obs+obs, "live"))


if __name__ == "__main__":
    unittest.main()
