"""Reproduce the historical ordering rule on invented records only."""

import unittest


def historical_order(members, counts, excluded):
    users = list(members)
    if not users or len(set(users)) != len(users) or not set(users).isdisjoint(excluded):
        raise ValueError("ambiguous or protected roster")
    if any(type(u) is not int or type(counts.get(u)) is not int or counts[u] <= 0
           for u in users):
        raise ValueError("unverified count")
    users.sort(key=lambda u: (counts[u], u))
    bounds = [len(users) * i // 10 for i in range(11)]
    return [users[a + rank] for rank in range((len(users) + 9) // 10)
            for a, b in zip(bounds, bounds[1:]) if a + rank < b]


class Roster(unittest.TestCase):
    def test_deciles(self):
        counts = {i: 20 - i // 2 for i in range(21)}
        expected = [20, 19, 17, 15, 13, 11, 9, 7, 5, 3,
                    18, 16, 14, 12, 10, 8, 6, 4, 2, 0, 1]
        for users in (list(counts), reversed(counts)):
            self.assertEqual(historical_order(users, counts, {99}), expected)

    def test_subset_and_rejections(self):
        self.assertEqual(historical_order([9, 4, 3], {3: 7, 4: 7, 9: 2, 5: 1}, {5}), [9, 3, 4])
        for users in ([], [1, 1], [1, 2], [1, 3], [1, 4]):
            with self.assertRaises(ValueError):
                historical_order(users, {1: 2, 2: 3, 3: 0}, {2})


if __name__ == "__main__":
    unittest.main()
