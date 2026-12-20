"""Compare exact card signatures against an index join. Return aggregate evidence only."""
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO

FIELDS = ("card_id", "day_offset", "state", "rating", "duration", "__index_level_0__")
DIGESTS = (
    "dfa43152911a3415338bede77cfbeebfb1e557ca6fb922031a61489d39751416",
    "3f335eda065fb1b4e98a879aea2f98ba55b08f044eef1673902479937b922782",
)


def inventory(rows):
    by_card = defaultdict(list)
    by_index = {}
    last = {}
    previous = None
    for card, day, state, grade, duration, index in rows:
        event = day, state, grade, duration
        if index in by_index or None in (card, index, *event):
            raise ValueError("Missing field or duplicate source index")
        by_card[card].append(event)
        by_index[index] = (card, event, last.get(card), previous)
        previous = last[card] = index

    signatures = defaultdict(list)
    collisions = 0
    for card, events in by_card.items():
        signatures[tuple(sorted(events))].append(card)
        collisions += sum(n for n in Counter(events).values() if n > 1)
    return signatures, by_index, collisions


def direction(source, target):
    signatures, events, collisions = source
    other, paired, _ = target
    if events.keys() != paired.keys():
        raise ValueError("Source index coverage differs")
    # Require uniqueness in BOTH views. No positional or index fallback.
    mapping = {}
    ambiguous = unmatched = 0
    for signature, cards in signatures.items():
        candidates = other.get(signature, ())
        if not candidates:
            unmatched += len(cards)
        elif len(cards) != 1 or len(candidates) != 1:
            ambiguous += len(cards)
        else:
            mapping[cards[0]] = candidates[0]
    targets = {}
    split = set()
    conflicts = set()
    changed = card_order = stream_order = covered = 0
    for index, (card, event, prior, previous) in events.items():
        dest, counterpart, before, earlier = paired[index]
        if targets.setdefault(card, dest) != dest:
            split.add(card)
        changed += event != counterpart
        card_order += prior != before
        stream_order += previous != earlier
        if card in mapping:
            covered += 1
            if mapping[card] != dest:
                conflicts.add(card)
    return dict(cards=len(targets), unique=len(mapping), covered_rows=covered,
                ambiguous=ambiguous, unmatched=unmatched, collision_rows=collisions,
                split_cards=len(split), conflicts=len(conflicts), changed_rows=changed,
                card_predecessors_changed=card_order, stream_predecessors_changed=stream_order)


def compare(left, right):
    a, b = inventory(left), inventory(right)
    forward, reverse = direction(a, b), direction(b, a)
    if forward["unique"] != reverse["unique"] or forward["covered_rows"] != reverse["covered_rows"]:
        raise ValueError("Asymmetric signature match")
    return dict(rows=len(a[1]), forward=forward, reverse=reverse, admitted=False)


def controls():
    a = (1, 0, 2, 3, 10, 5)
    b = (1, 1, 2, 3, 10, 7)
    c = (2, 1, 2, 3, 10, 9)
    x, y, z = [(card, *r[1:]) for card, r in zip((6, 6, 8), (a, b, c))]
    clean = compare([a, b, c], [y, x, z])["forward"]
    assert clean["unique"] == 2 and clean["conflicts"] == 0
    assert clean["card_predecessors_changed"] == 2 and clean["stream_predecessors_changed"] == 3
    assert compare([b, c], [y, z])["forward"]["ambiguous"] == 2
    assert compare([a, b, c], [x, (*y[:-1], 9), (*z[:-1], 7)])["forward"]["conflicts"] == 2
    assert compare([b, c], [y, (6, *z[1:])])["reverse"]["collision_rows"] == 2
    for bad in ([a, a], [(*a[:-1], None)]):
        try:
            inventory(bad)
        except ValueError:
            continue
        raise AssertionError("Invalid source accepted")


def check(payloads):
    import pyarrow as pa
    import pyarrow.parquet as pq

    if not __debug__ or tuple(sha256(data).hexdigest() for data in payloads) != DIGESTS:
        raise ValueError("Unpinned input or disabled checks")
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    controls()

    def rows(raw):
        table = pq.ParquetFile(BytesIO(raw)).read(columns=list(FIELDS), use_threads=False)
        if (table.num_rows != 478000 or tuple(table.column_names) != FIELDS
                or any(c.null_count or c.type != pa.int64() for c in table.columns)):
            raise ValueError("Invalid retained partition")
        for batch in table.to_batches(max_chunksize=8192):
            yield from zip(*(c.to_pylist() for c in batch.columns), strict=True)

    return compare(*(rows(raw) for raw in payloads))
