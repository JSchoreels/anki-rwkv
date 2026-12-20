"""One invented answer/undo/reopen sequence. No model or desktop access."""
from dataclasses import dataclass, replace
from itertools import permutations, product

from check_due_publication import Anchor, Refresh
from check_due_roster import ORIGINAL, REPLACED, identity


@dataclass(frozen=True)
class Request:
    anchor: Anchor
    prefix: tuple
    roster: tuple


@dataclass(frozen=True)
class Prediction:
    owner: Request
    card: int
    role: str
    time: int
    value: int


def request(generation, prefix, cards=ORIGINAL):
    return Request(Anchor(prefix[-1], generation, 5, 4000), prefix, identity(cards))


def batches(owner, values):
    scores, targets = values
    rows = owner.roster
    return tuple((field, tuple((c, data[c]) for c in part))
                 for field, data in enumerate((scores, targets))
                 for part in (rows[::2], rows[::-2]))


class Queue:
    """Consume only complete snapshots, with separate access to the live writer."""

    def __init__(self):
        self.log = []

    def reset(self, owner, shown=None):
        self.owner = owner
        self.pipe = Refresh(owner.anchor)
        self.shown = shown
        self.fallback = None

    def offer(self, source, batch, origin=4000, show=4000):
        if source != self.owner:
            return False
        field, rows = batch
        ids = source.roster
        if field not in (0, 1) or not rows or len(set(c for c, _ in rows)) != len(rows):
            return False
        if any(c not in ids for c, _ in rows):
            return False
        cells = [(ids.index(c) + 4 * field, v) for c, v in rows]
        return not any(k in self.pipe.stage for k, _ in cells) and self.pipe.accept(
            source.anchor, origin, show, cells)

    def read(self, consumer, clock, remaining, limit):
        ordered = self.pipe.read(clock)
        if ordered is None:
            return None
        cards = [self.owner.roster[i-1] for i in ordered if not (i == 1 and remaining)]
        cap = limit
        if self.shown:
            cards = [91] + [c for c in cards if c != 91]
            cap += int(self.shown == "exempt")
        available = tuple(cards[:cap])
        counts = len(available), len(cards)
        return (available, counts) if consumer == "reviewer" else counts

    def live(self, prediction, now):
        return (prediction.owner == self.owner and prediction.role == "live"
                and prediction.card == 91 and prediction.time == now)

    def restore(self, prediction, now):
        if not self.live(prediction, now):
            return False
        self.fallback = prediction
        return True

    def write(self, prediction, now):
        if not self.live(prediction, now):
            return False
        self.log.append(prediction)
        return True


def rebuild(cards, values, now, remaining, shown, limit):
    # Independent full rebuild from raw IDs, without staged positions or cached rank.
    score, target = values
    ordered = []
    charged = 0
    if shown:
        ordered.append(91)
        charged = int(shown == "ordinary")
    for c in sorted(cards, key=lambda x: (score[x], x)):
        if c in ordered or score[c] > target[c]:
            continue
        if c == 17 and (now // 1000 < 5 or remaining > 0):
            continue
        ordered.append(c)
    n = min(len(ordered), int(bool(shown)) + limit - charged)
    return tuple(ordered[:n]), (n, len(ordered))


def trace(order, shown, limit, remaining, reverse, dynamic):
    before = request(1, (11, 71))
    abandoned = request(2, (11, 71, 72))
    restored = request(3, (11, 71))
    reopened = request(4, (13, 71), REPLACED)
    values = ({17: 63, 23: 82, 42: 82, 91: 87},
              {17: 82, 23: 81 if dynamic else 82, 42: 82, 91: 82})
    changed = ({17: 62, 23: 81, 65: 81, 91: 84},
               {17: 82, 23: 82, 65: 81, 91: 85 if dynamic else 82})
    q = Queue()
    q.reset(before)
    for batch in batches(before, values):
        assert q.offer(before, batch)
    assert q.read("reviewer", 4000, remaining, limit) == rebuild(
        ORIGINAL, values, 4000, remaining, None, limit)
    previous = Prediction(before, 91, "live", 4000, 74)
    assert q.write(previous, 4000)
    q.reset(abandoned)
    assert q.offer(abandoned, batches(abandoned, values)[0])
    assert q.read("browser", 4000, remaining, limit) is None
    q.log.pop()  # undo the write without advancing the clock
    consumers = ("browser", "reviewer") if reverse else ("reviewer", "browser")
    rejected = withheld = reads = changed_count = changed_first = 0
    for owner, cards, data, pin, old, older in (
        (restored, ORIGINAL, values, shown, abandoned, before),
        (reopened, REPLACED, changed, None, restored, abandoned),
    ):
        q.reset(owner, pin)
        assert q.fallback is None
        parts = batches(owner, data)
        wrong_roster = identity(REPLACED if cards == ORIGINAL else ORIGINAL)
        bad = (old, older, replace(owner, prefix=(14, 71)), replace(owner, roster=wrong_roster),
               replace(owner, anchor=replace(owner.anchor, deck=6)))
        for j in range(5):
            snapshot, stage = q.pipe.snapshot, q.pipe.stage.copy()
            # Shared IDs with altered values. Include arrivals after final publication.
            late = (0, ((23, 99), (91, 61)))
            for stale in bad:
                assert not q.offer(stale, late)
                rejected += 1
            for origin, show in ((4001, 4000), (4000, 4001)):
                assert not q.offer(owner, late, origin, show)
                rejected += 1
            assert snapshot == q.pipe.snapshot and stage == q.pipe.stage
            if j < 4:
                for view in consumers:
                    assert q.read(view, 4999, remaining, limit) is None
                    withheld += 1
                assert q.offer(owner, parts[order[j]])
        installed = q.pipe.snapshot
        prior = None
        for now in (4999, 5000, 6200):
            expected = rebuild(cards, data, now, remaining, pin, limit)
            for view in consumers:
                observed = q.read(view, now, remaining, limit)
                assert observed == (expected if view == "reviewer" else expected[1])
                reads += 1
            if prior is not None:
                changed_count += prior[1][0] != expected[1][0]
                changed_first += prior[0][:1] != expected[0][:1]
            prior = expected
            assert q.pipe.snapshot is installed
        assert (expected[0][0] == 17) == (not remaining and not pin)
        live = Prediction(owner, 91, "live", 6200, 76)
        assert q.restore(live, 6200)
        for wrong in (replace(live, role="schedule", value=data[0][91]),
                      replace(live, owner=old), replace(live, time=4000), replace(live, card=23)):
            assert not q.restore(wrong, 6200) and q.fallback == live
            assert not q.write(wrong, 6200) and not q.log
            rejected += 2
        if owner == reopened:
            assert q.write(live, 6200) and q.log == [live]
    return rejected, withheld, reads, changed_count, changed_first


def check():
    if not __debug__:
        raise RuntimeError("Assertions required")
    results = [trace(*args) for args in product(permutations(range(4)), (None, "ordinary", "exempt"),
                                                (1, 3), (0, 1), (False, True), (False, True))]
    rejected, withheld, reads, counts, first = map(sum, zip(*results))
    n = len(results)
    assert n == 1152 and (rejected, withheld, reads) == (86*n, 16*n, 12*n)
    # With no intervening-answer requirement, reopening always changes first
    # choice and restoration does so only without a pin. Count changes require
    # cap 3. Five of six pin/target pairs change on undo and three on reopen.
    assert first == 4*n//6 and counts == 8*n//24
    return dict(traces=n, rejected=rejected, withheld=withheld, reads=reads,
                count_changes=counts, first_changes=first, verdict=None)
