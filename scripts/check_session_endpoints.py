"""Synthetic reference for pairing answer-boundary and live Instant evidence."""

from dataclasses import dataclass, replace
import unittest


@dataclass(frozen=True)
class Review:
    card: int
    answer: int
    duration: int | None
    benchmark: bool = True
    instant: bool = True
    substituted: bool = False


def pool(prefix):
    """Original card ID and last one-based source review, before observing the query."""
    return {row.card: i for i, row in enumerate(prefix, 1)}


def include(prefix, query):
    known = pool(prefix)
    if query.card not in known:
        return "new"
    if not query.instant:
        return "no Instant label"
    if not query.benchmark:
        return "outside benchmark"
    if query.duration is None or query.duration < 0:
        return "unknown show"
    if query.answer - query.duration < prefix[-1].answer:
        return "overlap"
    return "paired"


def table(rows):
    """Small fixtures only. True updates survive exclusion from the paired metric."""
    out = []
    for i, row in enumerate(rows):
        prefix = rows[:i]
        if prefix and row.answer < prefix[-1].answer:
            raise ValueError("answer order")
        out.append((i+1, row.card, pool(prefix).get(row.card),
                    row.substituted, include(prefix, row)))
    return out


def pair(left, right):
    if left != right:
        raise ValueError("incompatible endpoint manifests")
    return [row[0] for row in left if row[-1] == "paired"]


class EndpointChecks(unittest.TestCase):
    events = [Review(1, 200, 30), Review(2, 400, 50), Review(1, 500, 140),
              Review(1, 500, 0), Review(2, 600, 50, instant=False),
              Review(1, 700, 20, benchmark=False), Review(2, 800, None),
              Review(2, 900, 20, substituted=True)]

    def test_denominators(self):
        evidence = table(self.events)
        self.assertEqual([row[-1] for row in evidence], [
            "new", "new", "overlap", "paired", "no Instant label",
            "outside benchmark", "unknown show", "paired"])
        self.assertEqual(pair(evidence, evidence), [4, 8])
        self.assertEqual(evidence[3][2], 3)
        self.assertEqual(evidence[7][2:4], (7, True))

    def test_suffix_and_mismatches(self):
        records = table(self.events)
        for i in range(len(records)):
            altered = self.events[:i] + [Review(100, 2000, 1, substituted=True)]
            self.assertEqual(table(altered)[:i], records[:i])
            self.assertEqual(pool(altered[:i]), pool(self.events[:i]))
        for change in (dict(substituted=False), dict(duration=110), dict(card=1)):
            altered = self.events[:-1] + [replace(self.events[-1], **change)]
            with self.assertRaises(ValueError):
                pair(records, table(altered))
        with self.assertRaises(ValueError):
            table(self.events[::-1])


if __name__ == "__main__":
    unittest.main()
