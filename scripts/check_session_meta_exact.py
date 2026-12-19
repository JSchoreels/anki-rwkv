"""Reference for exact metadata joins on invented integer keys. No training or file readers."""
from itertools import permutations
from numbers import Integral

PLACEHOLDER = 314159265358979323
MAX_ID = 2**63 - 1
COLUMNS = ("card", "note", "deck", "preset")


def exact_join(order, cards, decks):
    """Preserve signed 64-bit keys and keep the three missing flags before substitution."""
    import pandas as pd

    def frame(rows, columns):
        rows = list(rows)
        for row in rows:
            if len(row) != len(columns):
                raise ValueError("Malformed row")
            for key in row:
                if isinstance(key, bool) or not isinstance(key, Integral) or not 0 <= int(key) <= MAX_ID:
                    raise ValueError("Unsafe key")
        # Never construct a mixed float column before asking for nullable integers.
        return pd.DataFrame(rows, columns=columns, dtype="Int64")

    reviews = frame(((card,) for card in order), ["card"])
    meta = frame(cards, ["card", "note", "deck"])
    config = frame(decks, ["deck", "preset"])
    if meta.card.duplicated().any() or config.deck.duplicated().any():
        raise ValueError("Ambiguous join key")
    if any(PLACEHOLDER in set(col) for col in (meta.deck, config.deck, config.preset)):
        raise ValueError("Reserved deck or preset")
    joined = reviews.merge(meta, how="left", on="card", validate="many_to_one", sort=False)
    joined = joined.merge(config, how="left", on="deck", validate="many_to_one", sort=False)
    missing = joined[["note", "deck", "preset"]].isna()
    absent = joined.loc[missing.note, "card"]
    if (absent > MAX_ID - PLACEHOLDER).any():
        raise ValueError("Note overflow")
    replacement = absent + PLACEHOLDER
    if replacement.isin(meta.note).any():
        raise ValueError("Reserved note collides with real note")
    joined.loc[missing.note, "note"] = replacement
    joined = joined.fillna({"deck": PLACEHOLDER, "preset": PLACEHOLDER})
    if any(str(joined[c].dtype) != "Int64" for c in COLUMNS):
        raise ValueError("Lost integer storage")
    return joined.astype("int64"), missing


def check():
    if not __debug__:
        raise RuntimeError("Assertions required")
    # Independent literal truth. Two missing cards have different notes and shared fallback groups.
    high = 9007199254740993
    edge = MAX_ID - PLACEHOLDER
    cards = [(100, 1, 10), (200, 1, 20), (high, high, 30)]
    decks = [(10, 11), (20, 11)]
    truth = {
        100: (1, 10, 11, False, False, False),
        200: (1, 20, 11, False, False, False),
        high: (9007199254740993, 30, 314159265358979323, False, False, True),
        150: (314159265358979473, 314159265358979323, 314159265358979323, True, True, True),
        151: (314159265358979474, 314159265358979323, 314159265358979323, True, True, True),
        edge: (9223372036854775807, 314159265358979323, 314159265358979323, True, True, True),
    }
    count = 0
    for perm in permutations(truth):
        order = (*perm, 150, 151)
        rows, flags = exact_join(order, cards, decks)
        expected = [(key, *truth[key]) for key in order]
        assert list(rows.itertuples(index=False, name=None)) == [r[:4] for r in expected]
        assert list(flags.itertuples(index=False, name=None)) == [r[4:] for r in expected]
        for pos, column in enumerate(COLUMNS):
            groups = rows.groupby(column, sort=False).indices
            assert len(groups) == len({row[pos] for row in expected})
            for row in expected:
                assert groups[row[pos]].tolist() == [j for j, r in enumerate(expected) if r[pos] == row[pos]]
        count += 1
    bad = [
        ([edge + 1], cards, decks),
        ([150], cards + [(300, PLACEHOLDER + 150, 10)], decks),
        ([150], cards + [(300, 2, PLACEHOLDER)], decks),
        ([150], cards, decks + [(PLACEHOLDER, 9)]),
        ([150], cards, decks + [(30, PLACEHOLDER)]),
        ([150], cards + [cards[0]], decks),
        ([150], cards, decks + [decks[0]]),
        ([float(high)], cards, decks),
        ([150], [(100, float(high), 10)], decks),
        ([150], cards, [(10, 11.0)]),
        ([True], cards, decks),
        ([-1], cards, decks),
        ([MAX_ID + 1], cards, decks),
    ]
    for args in bad:
        try:
            exact_join(*args)
        except ValueError:
            continue
        raise AssertionError("Unsafe keys accepted")
    return dict(orders=count, rows=count*8, rejected=len(bad))


if __name__ == "__main__":
    print(check())
