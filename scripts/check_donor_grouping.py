"""Same-donor and duplicate rules of scripts/donor_inventory.py on synthetic collections; CPU only, no real data.

  python scripts/check_donor_grouping.py

Cases: a deck export inside its collection (subset), an older and a newer backup (partial overlap), a .revlog
research export next to a .colpkg of the same collection (read through iter_sources), two people sharing a deck
exported with its history (apart, copied reviews counted once), people studying at the same time (always apart), one
donor ID on two files (together) and whole-second review ids that are equal by accident (apart).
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


def cids_of(rows):
    d = {r[0]: r[1] for r in rows}
    return np.array([d[i] for i in ids_of(rows)], np.int64)


def group(*files, labels=None):
    rows = [{"label": labels[k] if labels else f"f{k}", "file_sha256": f"sha{k}"} for k in range(len(files))]
    idsets = [ids_of(f) for f in files]
    n, size, groups = inv.group_donors(rows, idsets, lambda i: cids_of(files[i]))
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
        new = [r for r in life if r[0] >= T0 + 5 * DAY]  # newer backup: a few early cards deleted with their history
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

    def test_partial_overlap_is_not_one_person(self):
        a = reviews(self.rng, 200, 18 * 60, 40, 60)
        b = reviews(self.rng, 100, 9 * 60, 40, 60, card_base=1_650_000_000_000)
        rows, _, _ = group(a, b + a[:len(b)])  # half of the second file is the first person's history
        self.assertEqual(donors(rows), 2)

    def test_same_time_is_not_one_person(self):
        # two people in the same 10-minute periods every day, at varying hours: only the clock agrees
        a, b = [], []
        for d in range(90):
            start = int(self.rng.integers(6 * 60, 22 * 60))
            a += reviews(self.rng, 1, start, 40, 32, first_day=d)
            b += reviews(self.rng, 1, start, 40, 24, first_day=d, card_base=1_650_000_000_000)
        rows, _, _ = group(a, b)
        self.assertEqual(donors(rows), 2)

    def test_one_donor_id_two_files(self):
        uid = "aaaaaaaa-0000-4000-8000-00000000000"
        a = reviews(self.rng, 60, 8 * 60, 40, 32)
        b = reviews(self.rng, 60, 20 * 60, 40, 24, card_base=1_650_000_000_000)
        name = lambda k, day: f"f0/anki-{uid}{k}-2026-12-{day}T10-00-00.000Z.revlog"  # noqa: E731
        self.assertEqual(donors(group(a, b, labels=[name(1, 10), name(1, 20)])[0]), 1)
        self.assertEqual(donors(group(a, b, labels=[name(1, 10), name(2, 20)])[0]), 2)

    def test_whole_second_ids_equal_by_accident(self):
        # one review per second in a busy history covers every whole-second id of a small converted one
        busy = [(T0 + 1000 * k, 1_600_000_000_000 + k % 90, 3, 900) for k in range(4000)]
        small = [(T0 + 7000 * k, 1_650_000_000_000 + k % 40, 2, 3000) for k in range(300)]
        rows, _, _ = group(busy, small)
        self.assertEqual(donors(rows), 2)
        self.assertIsNone(rows[1]["contained_in"])
        self.assertEqual(donors(group(busy, busy[:300])[0]), 1)  # the same cards: a real part of the history


if __name__ == "__main__":
    unittest.main()
