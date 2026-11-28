"""Minimal decoder of Anki's research export (".revlog" file = protobuf anki.stats.Dataset), pure Python.

Anki's "export dataset for research" (rslib scheduler/fsrs/params.rs export_dataset) writes an uncompressed
protobuf (proto/anki/stats.proto):

  Dataset     { repeated RevlogEntry revlogs = 1; repeated CardEntry cards = 2; repeated DeckEntry decks = 3;
                int64 next_day_at = 4; }
  RevlogEntry { int64 id = 1; int64 cid = 2; int32 usn = 3; uint32 button_chosen = 4; int32 interval = 5;
                int32 last_interval = 6; uint32 ease_factor = 7; uint32 taken_millis = 8; ReviewKind review_kind = 9; }
  CardEntry   { int64 id = 1; int64 note_id = 2; int64 deck_id = 3; }
  DeckEntry   { int64 id = 1; int64 parent_id = 2; int64 preset_id = 3; }

The export keeps Anki's own ids (no remapping or hashing; usn is written as 0): review id = answer time in ms,
card / note / deck / preset ids as in the collection. It holds no card text and no deck names. Rows: revlog entries
with ease 1-4 plus ease 0 with factor 0, in (card id, review id) order; every card (deck = original deck for cards
in a filtered deck); normal decks only; next_day_at = Anki's timing_today().next_day_at at export time (seconds).

Only varints (wire type 0) and length-delimited fields (wire type 2) are used by these messages; fixed 32/64-bit
fields (wire types 5 and 1) are skipped too, so unknown fields of any of those types are ignored. Missing fields
take the proto3 default 0.

  read_dataset(path) -> {"revlogs": {col: array('q')}, "cards": {...}, "decks": {...}, "next_day_at": int}
  python scripts/anki_dataset_proto.py --self-test
"""

import sys
from array import array

REVLOG_FIELDS = ("id", "cid", "usn", "button_chosen", "interval", "last_interval", "ease_factor", "taken_millis",
                 "review_kind")
CARD_FIELDS = ("id", "note_id", "deck_id")
DECK_FIELDS = ("id", "parent_id", "preset_id")
_SIGNED = 1 << 63


def _varint(buf, pos):
    b = buf[pos]
    if b < 0x80:
        return b, pos + 1
    value, shift = b & 0x7F, 7
    while True:
        pos += 1
        b = buf[pos]
        value |= (b & 0x7F) << shift
        if b < 0x80:
            return value, pos + 1
        shift += 7
        if shift > 63:
            raise ValueError("varint longer than 10 bytes")


def iter_fields(buf, start=0, end=None):
    """Yield (field number, wire type, value) of one message: value = int (varint) or (start, end) (other types)."""
    pos, end = start, len(buf) if end is None else end
    while pos < end:
        key, pos = _varint(buf, pos)
        number, wire = key >> 3, key & 7
        if wire == 0:
            value, pos = _varint(buf, pos)
        elif wire == 2:
            size, pos = _varint(buf, pos)
            value = (pos, pos + size)
            pos += size
        elif wire == 1:
            value = (pos, pos + 8)
            pos += 8
        elif wire == 5:
            value = (pos, pos + 4)
            pos += 4
        else:
            raise ValueError(f"unsupported wire type {wire} (field {number})")
        if pos > end:
            raise ValueError("truncated message")
        yield number, wire, value


def _signed(v):
    """int64 / int32 / enum varints: negative values are sign-extended to 64 bits."""
    return v - (1 << 64) if v >= _SIGNED else v


def _decode_into(buf, start, end, columns, names):
    row = [0] * len(names)
    for number, wire, value in iter_fields(buf, start, end):
        if wire == 0 and 1 <= number <= len(names):
            row[number - 1] = value
    for col, v in zip(columns, row):
        col.append(_signed(v))


def decode_dataset(buf):
    buf = memoryview(buf)
    out = {"revlogs": {k: array("q") for k in REVLOG_FIELDS}, "cards": {k: array("q") for k in CARD_FIELDS},
           "decks": {k: array("q") for k in DECK_FIELDS}, "next_day_at": 0}
    tables = {1: ("revlogs", REVLOG_FIELDS), 2: ("cards", CARD_FIELDS), 3: ("decks", DECK_FIELDS)}
    cols = {t: [out[t][k] for k in names] for t, names in tables.values()}
    for number, wire, value in iter_fields(buf):
        if wire == 2 and number in tables:
            table, names = tables[number]
            _decode_into(buf, value[0], value[1], cols[table], names)
        elif wire == 0 and number == 4:
            out["next_day_at"] = _signed(value)
    return out


def read_dataset(path):
    with open(path, "rb") as f:
        return decode_dataset(f.read())


# ---------------------------------------------------------------------------------------------------------------
# self-test: encode a synthetic message (with unknown fields), decode it back

def _enc_varint(v):
    if v < 0:
        v += 1 << 64
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _enc_field(number, wire, payload):
    key = _enc_varint(number << 3 | wire)
    if wire == 0:
        return key + _enc_varint(payload)
    if wire == 2:
        return key + _enc_varint(len(payload)) + payload
    return key + payload  # fixed 32/64-bit


def _enc_message(values, extra=b""):
    # proto3 leaves zero fields out
    return b"".join(_enc_field(i + 1, 0, v) for i, v in enumerate(values) if v) + extra


def self_test():
    revlogs = [(1_700_000_000_123, 1_600_000_000_000, 0, 3, -600, 0, 2500, 8_123, 0),
               (1_700_086_400_456, 1_600_000_000_000, 0, 1, 4, -600, 2300, 4_294_967_295, 1),
               (1_700_100_000_000, 1_600_000_000_001, 0, 0, 0, 0, 0, 0, 4)]
    cards = [(1_600_000_000_000, 1_599_999_999_999, 1), (1_600_000_000_001, 1_599_999_999_998, -5)]
    decks = [(1, 0, 1), (1_650_000_000_000, 1, 1_650_000_000_001)]
    unknown = (_enc_field(15, 0, 7) + _enc_field(16, 2, b"\x01\x02") + _enc_field(17, 5, b"\0\0\0\0")
               + _enc_field(18, 1, b"\0" * 8))
    msg = (b"".join(_enc_field(1, 2, _enc_message(r, unknown if i == 0 else b"")) for i, r in enumerate(revlogs))
           + _enc_field(9, 2, b"unknown top-level field")
           + b"".join(_enc_field(2, 2, _enc_message(c)) for c in cards)
           + b"".join(_enc_field(3, 2, _enc_message(d)) for d in decks)
           + _enc_field(4, 0, 1_700_200_000) + _enc_field(30, 0, 1))
    got = decode_dataset(msg)
    as_rows = lambda t, names: list(zip(*(got[t][k] for k in names)))  # noqa: E731
    assert as_rows("revlogs", REVLOG_FIELDS) == revlogs, as_rows("revlogs", REVLOG_FIELDS)
    assert as_rows("cards", CARD_FIELDS) == cards
    assert as_rows("decks", DECK_FIELDS) == decks
    assert got["next_day_at"] == 1_700_200_000
    assert decode_dataset(b"") == {**decode_dataset(b""), "next_day_at": 0}
    try:
        decode_dataset(_enc_field(1, 2, _enc_message(revlogs[0]))[:-2])
    except (ValueError, IndexError):
        pass
    else:
        raise AssertionError("truncated message not detected")
    print("anki_dataset_proto self-test: OK")


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        self_test()
    else:
        sys.exit(__doc__)
