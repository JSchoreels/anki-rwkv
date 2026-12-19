"""Synthetic event contract for build 126. No application imports or scheduling."""

from dataclasses import dataclass, replace
import unittest


@dataclass(frozen=True)
class Request:
    deck: int = 1
    queue_generation: int = 7
    backend_generation: int = 13
    card: int = 1
    card_generation: int = 10
    state: str = "question"


def redraw(request, current):
    return (request.card, request.card_generation) == (
        current.card, current.card_generation
    ) and current.state == "question"


def rank(scores):
    return sorted((c for c in scores if scores[c] < .82), key=lambda c: (scores[c], c))


def choices(request, current, scores, *, precompute=True, required=False, last=False):
    """Model a completion before the second choice. Hold other invalidators fixed."""
    old = rank({1: .6, 2: .7, 3: .8, 4: .9})
    if (current.deck, current.queue_generation, current.backend_generation) != (
        request.deck, request.queue_generation, request.backend_generation
    ):
        return old
    new = rank(scores)
    if required or last or not precompute:
        return new
    return old[:1] + [c for c in new if c != old[0]]


class RefreshEvents(unittest.TestCase):
    request = Request()
    changed = {1: .7, 2: .9, 3: .8, 4: .6}

    def test_equal_counts_hide_replacement(self):
        self.assertEqual(choices(self.request, self.request, self.changed), [1, 4, 3])

    def test_order_only_and_ties(self):
        scores = {1: .7, 2: .7, 3: .6, 4: .9}
        self.assertEqual(rank(scores), [3, 1, 2])
        self.assertEqual(choices(self.request, self.request, scores), [1, 3, 2])

    def test_before_next(self):
        for condition in (dict(required=True), dict(last=True), dict(precompute=False)):
            self.assertEqual(choices(self.request, self.request, self.changed, **condition),
                             [4, 1, 3])

    def test_stale_membership_and_rank(self):
        for change in (dict(deck=2), dict(queue_generation=8), dict(backend_generation=14),
                       dict(card_generation=12, queue_generation=9)):
            with self.subTest(change=change):
                current = replace(self.request, **change)
                self.assertEqual(choices(self.request, current, self.changed), [1, 2, 3])

    def test_count_redraw_has_a_separate_guard(self):
        for change in (dict(card=2), dict(card_generation=12), dict(state="answer")):
            self.assertFalse(redraw(self.request, replace(self.request, **change)))
        self.assertTrue(redraw(self.request, replace(self.request, deck=2)))

    def test_undo_same_card(self):
        # begin_undo blocks actions but does not advance the display generation.
        original = self.request
        pending = replace(original)
        self.assertTrue(redraw(original, pending))
        # A handled undo can bypass the generic queue invalidation increment.
        restored = replace(pending, card_generation=pending.card_generation + 1)
        self.assertEqual(restored.queue_generation, original.queue_generation)
        self.assertFalse(redraw(original, restored))
        self.assertTrue(redraw(restored, restored))

    def test_exit_and_reenter_after_deck_switch(self):
        original = self.request
        cleanup = replace(original, card_generation=original.card_generation+1, card=None)
        shown = replace(cleanup, deck=2, card_generation=cleanup.card_generation+1)
        same_id = replace(shown, card=original.card, card_generation=shown.card_generation+1)
        for stage in (cleanup, shown, same_id):
            self.assertFalse(redraw(original, stage))
        self.assertTrue(redraw(same_id, same_id))


if __name__ == "__main__":
    unittest.main()
