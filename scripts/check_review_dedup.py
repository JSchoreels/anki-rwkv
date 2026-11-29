"""Review-level duplicate rules of scripts/review_dedup.py on synthetic donors; CPU only, no real data.

  python scripts/check_review_dedup.py

Cases: (b) the same card answered twice with the same rating within 1 s (dropped once; a different rating or a
5 s gap stays); (c) whole-second copies with remapped card ids, in a second file of the donor and inside one
collection (each review once), and a few whole-second ids at chance level among rounded durations (kept); (a) a
shared deck exported with its history into other donors, with exact ids, with whole-second ids and with three
holders (counted once, kept by the author), two unrelated donors with chance matches and no common block (nothing
dropped) and an exact-id copy without a block (counted once). The last case runs the inventory's own
review_dedup_total on collections read with read_collection.
"""

import sqlite3
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import donor_inventory as inv  # noqa: E402
import review_dedup as rd  # noqa: E402

DAY = 86_400_000
MIN = 60_000
T0 = 1_700_006_400_000  # 2023-11-15 00:00 UTC


def person(rng, days, start_minute, per_day, first_day=0, cards=300, card_base=1_600_000_000_000):
    """EVENT_DT rows of one person: a 40-minute session per day, at most one review per second, ms ids."""
    rows = []
    for d in range(first_day, first_day + days):
        seconds = np.sort(rng.choice(40 * 60, size=per_day, replace=False))
        for x in seconds * 1000 + rng.integers(1, 1000, size=per_day):
            rows.append((T0 + d * DAY + start_minute * MIN + int(x), card_base + int(rng.integers(cards)),
                         int(rng.integers(1, 5)), int(rng.integers(1_000, 20_000)), True))
    return np.array(rows, dtype=rd.EVENT_DT)


def union(*files):
    """Exact-id union of several files of one donor (priority = argument order) and each row's file."""
    return rd.donor_union(list(files))


class WithinDonor(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(11)

    def test_b_near_duplicate_same_card(self):
        ev = person(self.rng, 30, 9 * 60, 20)
        k = ev.size // 2
        twin = ev[k:k + 1].copy()
        twin["id"] += 300  # the same answer logged again 0.3 s later
        later = ev[k + 1:k + 2].copy()
        later["id"] += 5_000  # same card and rating 5 s later: a real second review
        other = ev[k + 2:k + 3].copy()
        other["id"] += 400
        other["ease"] = other["ease"] % 4 + 1  # different rating within 1 s: kept
        ev2 = np.sort(np.concatenate([ev, twin, later, other]), order="id")
        drop_c, drop_b = rd.within_donor(ev2)
        self.assertEqual(int(drop_b.sum()), 1)
        self.assertEqual(int(drop_c.sum()), 0)
        self.assertEqual(int(ev2["id"][drop_b][0]), int(twin["id"][0]))  # the earlier row stays

    def test_c_second_precision_copy_other_file(self):
        ev = person(self.rng, 60, 20 * 60, 25)
        ev = ev[ev["id"] % 1000 != 0]
        copy = ev[: ev.size // 2].copy()
        copy["id"] = copy["id"] // 1000 * 1000  # whole-second ids
        copy["cid"] += 7  # remapped card ids
        u, f = union(ev, copy)
        self.assertEqual(u.size, ev.size + copy.size)  # the exact-id union keeps both copies
        drop_c, drop_b = rd.within_donor(u)
        self.assertEqual(int(drop_c.sum()), copy.size)
        self.assertTrue((u["id"][drop_c] % 1000 == 0).all())
        self.assertEqual(int(drop_b.sum()), 0)
        self.assertEqual(u.size - int(drop_c.sum()) - int(drop_b.sum()), ev.size)  # each review once

    def test_c_whole_second_copy_inside_one_file(self):
        # one collection holding both copies (a whole-second export imported back, new card ids)
        ev = person(self.rng, 60, 8 * 60, 25)
        copy = ev[::3].copy()
        copy["id"] = copy["id"] // 1000 * 1000
        copy["cid"] += 7
        both = np.sort(np.concatenate([ev, copy]), order="id")
        drop_c, drop_b = rd.within_donor(both)
        self.assertEqual(int(drop_c.sum()), copy.size)
        self.assertEqual(int(drop_b.sum()), 0)

    def test_c_chance_whole_second_ids_stay(self):
        # durations rounded to whole seconds: many pairs of different reviews < 1 s apart with the same rating and
        # duration; about 1 in 1,000 has a whole-second id by chance: below the systematic-copy bar, nothing goes
        ev = person(self.rng, 200, 8 * 60, 60)
        ev["time"] = 3_000
        ev["ease"] = 3
        sec = ev[:10].copy()
        sec["id"] = sec["id"] // 1000 * 1000
        sec["cid"] += 7
        both = np.sort(np.concatenate([ev, sec]), order="id")
        drop_c, _ = rd.within_donor(both)
        self.assertEqual(int(drop_c.sum()), 0)


class CrossDonor(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(5)

    def _shared_deck(self, whole_seconds):
        author = person(self.rng, 300, 9 * 60, 30)
        deck = author[(author["cid"] % 20 == 0) & (author["id"] < T0 + 60 * DAY)].copy()  # exported with history
        receiver = person(self.rng, 200, 21 * 60, 25, first_day=100, card_base=1_650_000_000_000)
        if whole_seconds:
            deck["id"] = deck["id"] // 1000 * 1000
        deck["cid"] += 3  # the import remapped the card ids
        recv = np.sort(np.concatenate([receiver, deck]), order="id")
        drops, stats = rd.cross_donor([author, recv])
        self.assertGreaterEqual(stats["related_pairs"], 1)
        self.assertEqual(int(drops[0].sum()), 0)  # the author keeps the reviews
        self.assertEqual(int(drops[1].sum()), deck.size)  # the receiver's copies go
        self.assertTrue(np.isin(recv["id"][drops[1]], deck["id"]).all())

    def test_a_shared_deck_exact_ids(self):
        self._shared_deck(whole_seconds=False)

    def test_a_shared_deck_whole_second_ids(self):
        self._shared_deck(whole_seconds=True)

    def test_a_three_holders_one_kept(self):
        author = person(self.rng, 200, 9 * 60, 30)
        deck = author[(author["cid"] % 15 == 0) & (author["id"] < T0 + 50 * DAY)].copy()
        r1 = np.sort(np.concatenate([person(self.rng, 100, 21 * 60, 20, first_day=80, card_base=1_650_000_000_000),
                                     deck]), order="id")
        r2 = np.sort(np.concatenate([person(self.rng, 100, 6 * 60, 20, first_day=90, card_base=1_660_000_000_000),
                                     deck]), order="id")
        drops, stats = rd.cross_donor([author, r1, r2])
        self.assertEqual([int(d.sum()) for d in drops], [0, deck.size, deck.size])
        self.assertEqual(stats["copies_dropped"], 2 * deck.size)

    def test_a_chance_matches_without_block_stay(self):
        a = person(self.rng, 100, 10 * 60, 20)
        b = person(self.rng, 100, 15 * 60, 20, card_base=1_650_000_000_000)
        # 25 isolated events of a also in b at the same second with the same rating, duration and interval (above
        # the 20-event candidate bar), never consecutive in b: no common block, so not inherited history
        picks = a[::50][:25].copy()
        picks["id"] += 1  # another ms in the same second: not an exact-id copy
        b2 = np.sort(np.concatenate([b, picks]), order="id")
        drops, stats = rd.cross_donor([a, b2])
        self.assertEqual(stats["related_pairs"], 0)
        self.assertEqual(sum(int(d.sum()) for d in drops), 0)

    def test_a_exact_id_copy_without_block_counts(self):
        # same ms id, rating and duration in two unrelated donors (the inventory's earlier copy rule): one copy
        a = person(self.rng, 100, 10 * 60, 20)
        b = person(self.rng, 100, 15 * 60, 20, card_base=1_650_000_000_000)
        picks = a[::50][:5].copy()
        b2 = np.sort(np.concatenate([b, picks]), order="id")
        drops, stats = rd.cross_donor([a, b2])
        self.assertEqual(stats["copy_pairs_exact_id"], 5)
        self.assertEqual(sum(int(d.sum()) for d in drops), 5)


def write_collection(path, ev):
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
    con.executemany("insert into revlog values (?,?,0,?,?,0,2500,?,1)",
                    [(int(r["id"]), int(r["cid"]), int(r["ease"]), 1, int(r["time"])) for r in ev])
    cids = sorted({int(c) for c in ev["cid"]})
    con.executemany("insert into cards values (?,?,1,0)", [(c, c - 1) for c in cids])
    con.executemany("insert into notes values (?,1,'word')", [(c - 1,) for c in cids])
    con.commit()
    con.close()


class Inventory(unittest.TestCase):
    def test_review_dedup_total_on_files(self):
        rng = np.random.default_rng(3)
        author = person(rng, 200, 9 * 60, 30)
        author = author[author["id"] % 1000 != 0]
        deck = author[(author["cid"] % 20 == 0) & (author["id"] < T0 + 50 * DAY)].copy()
        receiver = person(rng, 150, 21 * 60, 25, first_day=80, card_base=1_650_000_000_000)
        receiver = receiver[receiver["id"] % 1000 != 0]
        recv = np.sort(np.concatenate([receiver, deck]), order="id")
        sec = author[:200].copy()
        sec["id"] = sec["id"] // 1000 * 1000  # the author's second file, whole-second ids
        twin = receiver[50:51].copy()
        twin["id"] += 200
        recv = np.sort(np.concatenate([recv, twin]), order="id")
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            events = []
            for k, ev in enumerate((author, sec, recv)):
                write_collection(tmp / f"f{k}.anki21", ev)
                row, ids, cats, keys, rows = inv.read_collection(tmp / f"f{k}.anki21", keys=True, events=True)
                np.testing.assert_array_equal(rows["id"], ids)
                events.append(rows)
            # donors as group_donors would give them for a real donor's two files (the window rule); this file is too
            # short for it, so the groups are set here
            groups = {0: [0, 1], 2: [2]}
            size = [e.size for e in events]
            total, stats = inv.review_dedup_total(groups, size, lambda i: events[i])
            self.assertEqual(stats["near_duplicates"], 1)
            self.assertEqual(stats["second_precision_copies"], sec.size)
            self.assertEqual(stats["cross_donor_copies_dropped"], deck.size)
            self.assertEqual(total, author.size + receiver.size)


if __name__ == "__main__":
    unittest.main()
