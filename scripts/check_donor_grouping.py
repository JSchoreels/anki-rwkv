"""Same-donor and duplicate rules of scripts/donor_inventory.py on synthetic collections; CPU only, no real data.

  python scripts/check_donor_grouping.py

Cases: a deck export inside its collection (subset), an older and a newer backup (partial overlap), a .revlog
research export next to a .colpkg of the same collection (read through iter_sources), two people sharing a deck
exported with its history (apart, copied reviews counted once), two evening studiers (apart), one person with two
profiles studied in the same sessions (together) and a short file that must not chain heavy users together.
"""

import sqlite3
import sys
import unittest
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import anki_dataset_proto as proto  # noqa: E402
import donor_inventory as inv  # noqa: E402

DAY = 86_400_000
MIN = 60_000
T0 = 1_700_006_400_000  # 2023-11-15 00:00 UTC


def reviews(rng, days, start_minute, minutes, per_day, first_day=0, cards=400, card_base=1_600_000_000_000,
            jitter_minutes=0):
    """Review rows (id, cid, ease, time) of one person: each day a session of `minutes` starting at `start_minute`
    (UTC), shifted by up to +-jitter_minutes per day."""
    out = []
    for d in range(first_day, first_day + days):
        start = start_minute + (int(rng.integers(-jitter_minutes, jitter_minutes + 1)) if jitter_minutes else 0)
        t = rng.choice(minutes * MIN, size=per_day, replace=False)
        for x in np.sort(t):
            out.append((T0 + d * DAY + start * MIN + int(x), card_base + int(rng.integers(cards)),
                        int(rng.integers(1, 5)), int(rng.integers(1_000, 20_000))))
    return out


def write_collection(path, rows):
    """Minimal collection SQLite with the tables donor_inventory.read_collection queries."""
    con = sqlite3.connect(path)
    con.executescript("""
        create table revlog (id integer primary key, cid integer, usn integer, ease integer, ivl integer,
                             lastIvl integer, factor integer, time integer, type integer);
        create table cards (id integer primary key, nid integer, did integer, odid integer);
        create table notes (id integer primary key, mid integer, flds text);
        create table decks (id integer primary key, name text);
        create table notetypes (id integer primary key, name text);
        insert into decks values (1, 'Default');
        insert into notetypes values (1, 'Basic');
    """)
    con.executemany("insert into revlog values (?,?,0,?,1,0,2500,?,1)", rows)
    cids = sorted({r[1] for r in rows})
    con.executemany("insert into cards values (?,?,1,0)", [(c, c - 1) for c in cids])
    con.executemany("insert into notes values (?,1,'word')", [(c - 1,) for c in cids])
    con.commit()
    con.close()
    return path


def write_revlog(path, rows):
    """.revlog research export (protobuf anki.stats.Dataset) of the same rows."""
    enc, msg = proto._enc_field, proto._enc_message
    cids = sorted({r[1] for r in rows})
    data = (b"".join(enc(1, 2, msg((i, c, 0, e, 1, 0, 2500, t, 1))) for i, c, e, t in sorted(rows, key=lambda r: (r[1], r[0])))
            + b"".join(enc(2, 2, msg((c, c - 1, 1))) for c in cids)
            + enc(3, 2, msg((1, 0, 1))) + enc(4, 0, (T0 + 400 * DAY) // 1000))
    Path(path).write_bytes(data)
    return path


def ids_of(rows):
    return np.unique(np.array([r[0] for r in rows], np.int64))


def keys_of(rows):
    """Row keys as donor_inventory computes them in SQL, aligned with ids_of."""
    d = {r[0]: (r[2] * 1000003 + r[3]) & inv.KEY_MASK for r in rows}
    return np.array([d[i] for i in ids_of(rows)], np.uint32)


def group(*files):
    rows = [{"label": f"f{k}", "file_sha256": f"sha{k}"} for k in range(len(files))]
    idsets = [ids_of(f) for f in files]
    n, size, groups = inv.group_donors(rows, idsets)
    return rows, groups, idsets


def donors(rows):
    return len({r["donor_group"] for r in rows})


class Rules(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7)

    def test_subset_deck_export(self):
        full = reviews(self.rng, 200, 18 * 60, 40, 60)
        deck = [r for r in full if r[1] % 10 == 0]  # the reviews of one deck's cards
        rows, groups, idsets = group(full, deck)
        self.assertEqual(donors(rows), 1)
        self.assertEqual(rows[1]["contained_in"]["share"], 1.0)
        self.assertEqual(inv.merge_group(idsets, [np.zeros(a.size, np.uint8) for a in idsets])[0], len(full))

    def test_older_and_newer_backup(self):
        life = reviews(self.rng, 300, 7 * 60, 30, 50)
        cut = T0 + 200 * DAY
        old = [r for r in life if r[0] < cut]
        new = [r for r in life if r[0] >= T0 + 20 * DAY]  # newer backup: early cards deleted with their history
        rows, groups, idsets = group(old, new)
        self.assertEqual(donors(rows), 1)
        union = inv.merge_group(idsets, [np.zeros(a.size, np.uint8) for a in idsets])[0]
        self.assertEqual(union, len(ids_of(life)))  # each review once

    def test_revlog_and_colpkg_of_one_collection(self):
        life = reviews(self.rng, 120, 20 * 60, 30, 40)
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            folder, scratch = tmp / "donations", tmp / "scratch"
            folder.mkdir()
            scratch.mkdir()
            col = write_collection(tmp / "collection.anki21", life)
            with zipfile.ZipFile(folder / "a.colpkg", "w") as zf:
                zf.write(col, "collection.anki21")
            write_revlog(folder / "b.revlog", life)
            rows, idsets, keysets = [], [], []
            for label, path, kind, sha in inv.iter_sources(folder, scratch):
                row, ids, cats, keys = inv.read_collection(path, keys=True)
                row.update(label=label, kind=kind, file_sha256=sha)
                rows.append(row)
                idsets.append(ids)
                keysets.append(keys)
            self.assertEqual(sorted(r["kind"] for r in rows), ["collection.anki21", "revlog"])
            _, _, groups = inv.group_donors(rows, idsets)
            self.assertEqual(len(groups), 1)
            self.assertIsNotNone(rows[1]["duplicate_of"])  # identical review-id sets
            np.testing.assert_array_equal(keysets[0], keysets[1])
            np.testing.assert_array_equal(keysets[0], keys_of(life))
            self.assertEqual(inv.cross_donor_copies(groups, idsets, keysets), 0)

    def test_shared_deck_history_two_people(self):
        author = reviews(self.rng, 300, 9 * 60, 40, 30)
        shared_deck = [r for r in author if r[1] % 20 == 0 and r[0] < T0 + 60 * DAY]  # exported with history
        receiver = reviews(self.rng, 200, 21 * 60, 30, 25, first_day=100, card_base=1_650_000_000_000)
        self.assertLess(len(shared_deck), 0.1 * len(receiver))
        rows, groups, idsets = group(author, receiver + shared_deck)
        self.assertEqual(donors(rows), 2)
        keysets = [keys_of(author), keys_of(receiver + shared_deck)]
        copies = inv.cross_donor_copies(groups, idsets, keysets)
        self.assertEqual(copies, len(shared_deck))
        total = sum(inv.merge_group([idsets[i] for i in m], [np.zeros(idsets[i].size, np.uint8) for i in m])[0]
                    for m in groups.values()) - copies
        self.assertEqual(total, len(author) + len(receiver))  # the copied reviews counted once

    def test_same_ms_by_chance_is_not_a_copy(self):
        a = reviews(self.rng, 50, 10 * 60, 30, 20)
        b = reviews(self.rng, 50, 15 * 60, 30, 20, card_base=1_650_000_000_000)
        clash = [(a[k][0], b[k][1], a[k][2] % 4 + 1, b[k][3]) for k in range(5)]  # same id, different row
        rows, groups, idsets = group(a, b + clash)
        self.assertEqual(donors(rows), 2)
        self.assertEqual(inv.cross_donor_copies(groups, idsets, [keys_of(a), keys_of(b + clash)]), 0)

    def test_two_evening_studiers(self):
        # both study every evening 20:00-20:50 UTC: every window shared, but just as much with a day shift
        a = reviews(self.rng, 120, 20 * 60, 50, 80)
        b = reviews(self.rng, 120, 20 * 60, 50, 60, card_base=1_650_000_000_000)
        wa, wb = (np.unique(ids_of(x) // inv.WINDOW_MS) for x in (a, b))
        self.assertGreaterEqual(inv.count_shared(wa, wb), 0.9 * min(wa.size, wb.size))
        rows, groups, idsets = group(a, b)
        self.assertEqual(donors(rows), 2)

    def test_two_profiles_same_sessions(self):
        # one person, two profiles, session time varying day to day: profile 2 right after profile 1
        rng = self.rng
        p1, p2 = [], []
        for d in range(90):
            start = int(rng.integers(6 * 60, 22 * 60))
            for block in range(0, 40, 10):  # 5 minutes in one profile, then 5 in the other
                p1 += reviews(rng, 1, start + block, 5, 8, first_day=d)
                p2 += reviews(rng, 1, start + block + 5, 5, 6, first_day=d, card_base=1_650_000_000_000)
        rows, groups, idsets = group(p1, p2)
        self.assertEqual(donors(rows), 1)
        self.assertTrue(rows[1].get("window_links"))

    def test_short_file_does_not_chain_heavy_users(self):
        # two heavy users (06:00-12:30 and 11:30-18:00 every day: few common windows) and a 2-day file at
        # 12:00-12:20 whose few windows both of them cover: the old rule (50% of the smaller file's windows) chained
        # all three into one donor
        heavy_a = reviews(self.rng, 60, 6 * 60, 390, 300)
        heavy_b = reviews(self.rng, 60, 11 * 60 + 30, 390, 300, card_base=1_650_000_000_000)
        short = reviews(self.rng, 2, 12 * 60, 20, 40, first_day=30, card_base=1_700_000_000_000)
        wa, wb, ws = (np.unique(ids_of(x) // inv.WINDOW_MS) for x in (heavy_a, heavy_b, short))
        self.assertLess(inv.count_shared(wa, wb), 0.5 * min(wa.size, wb.size))
        self.assertGreaterEqual(inv.count_shared(ws, wa), 0.5 * ws.size)
        self.assertGreaterEqual(inv.count_shared(ws, wb), 0.5 * ws.size)
        rows, groups, idsets = group(heavy_a, heavy_b, short)
        self.assertEqual(donors(rows), 3)


if __name__ == "__main__":
    unittest.main()
