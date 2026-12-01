"""Self-test of the Tier A export (DX01) on synthetic collections only (no real data, no network, CPU).

Builds small synthetic Anki collections in a temp folder (two campaign folders' worth of donors with campaign donor
IDs in their file names, plus one donor in a research-share folder), runs the real converter
(scripts/donations_to_dataset.py --donor-map), writes a consent ledger, runs scripts/dx_export.py and checks:

  - empty ledger -> empty export that passes the scanner (the dry run of today);
  - consent for some donors -> exactly those users (by donor ID or file hash), research share never, withdrawal wins;
  - re-keyed ids, no review_time, the review rows equal to the converter's apart from the id permutation;
  - k-anonymity suppression; the scanner passes on the real export;
  - every tampering the scanner must catch (raw ids, extra column, string column, extra file, absolute timestamps,
    a manifest string outside the allowlist, a hash mismatch, too few users, pretend consent for publication).

  python scripts/check_dx_export.py        (unittest; about a minute)
"""

import json
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dx_export as dx  # noqa: E402
import dx_scan  # noqa: E402

DAY = 86_400_000
T0 = 1_640_995_200_000  # 2022-01-01 UTC
NORMAL_DECK = bytes([0x0A, 0x02, 0x08, 0x01])  # Deck.kind = Normal {config_id = 1}


def write_collection(path, rng, hour, n_cards, days, card_base, sessions_skip=0):
    """A small modern-schema collection: one review session per day at `hour` UTC, cards learned then reviewed."""
    con = sqlite3.connect(path)
    con.executescript("""
        create table revlog (id integer primary key, cid integer, usn integer, ease integer, ivl integer,
                             lastIvl integer, factor integer, time integer, type integer);
        create table cards (id integer primary key, nid integer, did integer, odid integer);
        create table notes (id integer primary key, guid text, mid integer, tags text, flds text);
        create table decks (id integer primary key, name text, kind blob);
        create table notetypes (id integer primary key, name text);
        create table config (key text primary key, val blob);
        create table col (crt integer);
    """)
    deck_a, deck_b = card_base + 7, card_base + 8
    con.execute("insert into decks values (1, 'Default', ?)", (NORMAL_DECK,))
    con.execute("insert into decks values (?, 'Synthetic', ?)", (deck_a, NORMAL_DECK))
    con.execute("insert into decks values (?, 'Synthetic\x1fPart', ?)", (deck_b, NORMAL_DECK))
    con.execute("insert into notetypes values (1, 'Basic')")
    con.execute("insert into config values ('rollover', '4')")
    con.execute("insert into config values ('localOffset', '-60')")
    con.execute("insert into col values (?)", (T0 // 1000 - DAY // 1000,))
    rows, cards = [], []
    for c in range(n_cards):
        cid = card_base + 1000 + c
        cards.append((cid, cid - 500, deck_a if c % 2 else deck_b))
        start = int(rng.integers(0, max(1, days // 2)))
        day, ivl, kind = start, 0, 0
        while day < days:
            if (day + sessions_skip) % 7 != 6:
                t = T0 + day * DAY + hour * 3_600_000 + int(rng.integers(0, 1_800_000))
                ease = int(rng.choice([1, 3, 3, 3, 4]))
                rows.append((t, cid, ease, int(rng.integers(1500, 20000)), kind))
                kind = 1
                ivl = max(1, int(ivl * 2.5) if ease > 1 else 1)
            day += max(ivl, 1)
    seen = set()
    rows = [r for r in rows if not (r[0] in seen or seen.add(r[0]))]
    con.executemany("insert into revlog values (?,?,0,?,1,0,2500,?,?)", rows)
    con.executemany("insert into cards values (?,?,?,0)", cards)
    con.executemany("insert into notes values (?,?,1,'',?)", [(n, f"g{n}", "front\x1fback") for _, n, _ in cards])
    con.commit()
    con.close()


class TierA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="dx-selftest-"))
        rng = np.random.default_rng(11)
        camp, research = cls.tmp / "campaign", cls.tmp / "research"
        camp.mkdir()
        research.mkdir()
        cls.uuids = [str(uuid.UUID(int=int(rng.integers(1, 2**62)) << 64 | 7, version=4)) for _ in range(8)]
        for i, u in enumerate(cls.uuids):  # 8 campaign donors, distinct study hours and id ranges
            write_collection(camp / f"anki-{u}-20261201T0000{i:02d}Z.anki21", rng, hour=i * 2 + 1, n_cards=25,
                             days=120, card_base=1_600_000_000_000 + i * 10_000_000)
        write_collection(research / "share-1.anki21", rng, hour=20, n_cards=25, days=120,
                         card_base=1_700_000_000_000)
        cls.build = cls.tmp / "build"
        cls.map = cls.tmp / "donor-map.json"
        cmd = [sys.executable, "-X", "utf8", str(HERE / "donations_to_dataset.py"), "--folder", str(camp),
               "--folder", str(research), "--source-labels", "campaign,LMSherlock", "--out", str(cls.build),
               "--donor-map", str(cls.map), "--validate", "0"]
        done = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
        if done.returncode:
            raise RuntimeError(done.stderr[-2000:])
        cls.donor_map = json.loads(cls.map.read_text(encoding="utf-8"))
        cls.n = 0

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def out(self):
        TierA.n += 1
        return self.tmp / f"export-{TierA.n}"

    def ledger(self, entries):
        path = self.tmp / f"ledger-{TierA.n}.json"
        path.write_text(json.dumps({"schema": dx.LEDGER_SCHEMA, "entries": entries}), encoding="utf-8")
        return path

    def entry(self, i, scopes=(dx.SCOPE_TIER_A,), withdrawn=None, by="uuid"):
        e = {"entry_id": f"c{i:04d}", "scopes": list(scopes), "text_version": "dx-consent-v1",
             "given_utc": "2026-12-01", "withdrawn_utc": withdrawn}
        if by == "uuid":
            e["donor_uuids"] = [self.uuids[i]]
        else:
            user = next(u for u, fs in self.donor_map["users"].items() if fs[0]["donor_uuid"] == self.uuids[i])
            e["file_sha256"] = [f["sha256"] for f in self.donor_map["users"][user]]
        return e

    def test_00_build(self):
        self.assertEqual(len(self.donor_map["users"]), 9)
        found = {f["donor_uuid"] for fs in self.donor_map["users"].values() for f in fs}
        self.assertEqual(found, set(self.uuids) | {None})
        text = self.map.read_text(encoding="utf-8")
        self.assertNotIn("anki-", text)  # hashes and donor IDs only, no file names
        self.assertNotIn("share-1", text)

    def test_empty_ledger_is_empty_and_passes(self):
        out = self.out()
        manifest, report = dx.export(self.build, self.map, out, self.tmp / "no-ledger.json", seed=1)
        self.assertEqual(manifest["users"], 0)
        self.assertEqual(report["excluded_no_consent"], 8)
        self.assertEqual(report["excluded_research_source"], 1)
        self.assertEqual(dx_scan.scan(out), [])
        self.assertFalse((out / f"{out.name}.local-report.json").exists())  # the report sits next to the export

    def test_consent_withdrawal_and_research_share(self):
        entries = [self.entry(i) for i in range(5)] + [self.entry(5, by="sha")]
        entries.append(self.entry(6, scopes=(dx.SCOPE_TIER_B,)))  # content only: not Tier A
        entries.append(self.entry(1, withdrawn="2026-12-02"))     # donor 1 withdrew: excluded
        research_user = next(u for u, fs in self.donor_map["users"].items() if fs[0]["source"] == "LMSherlock")
        entries.append({"entry_id": "c0099", "scopes": [dx.SCOPE_TIER_A], "text_version": "dx-consent-v1",
                        "given_utc": "2026-12-01",
                        "file_sha256": [f["sha256"] for f in self.donor_map["users"][research_user]]})
        out = self.out()
        manifest, report = dx.export(self.build, self.map, out, self.ledger(entries), k=1, seed=2)
        self.assertEqual(report["eligible"], 5)  # donors 0, 2, 3, 4 (uuid) and 5 (file hash)
        self.assertEqual(report["excluded_research_source"], 1)
        self.assertEqual(manifest["users"], 5)
        self.assertEqual(dx_scan.scan(out, k=1, source_dataset=self.build), [])
        self.assertTrue(dx_scan.scan(out, k=5))  # the default k fails on 5 users in different cells

    def test_rekey_keeps_the_rows(self):
        out = self.out()
        manifest, _ = dx.export(self.build, self.map, out, self.tmp / "none.json", pretend=True, k=1, seed=3)
        self.assertEqual(manifest["users"], 8)
        self.assertTrue(manifest["consent"]["pretend_all_consented"])
        self.assertFalse(manifest["publishable"])
        # each source user is found by its duration sequence (random per review): row order must be unchanged
        src = {}
        for p in (self.build / "revlogs").glob("user_id=*"):
            frame = pd.read_parquet(p)
            src[tuple(frame["duration"])] = frame
        for p in (out / "revlogs").glob("user_id=*"):
            got = pd.read_parquet(p)
            self.assertNotIn("review_time", got.columns)
            ref = src[tuple(got["duration"])]
            cols = [c for c in dx.SCHEMA["revlogs"] if c != "card_id"]
            np.testing.assert_array_equal(got[cols].to_numpy(), ref[cols].to_numpy())
            # same card structure: the i-th review of each card lines up under the permutation
            pairs = set(zip(ref["card_id"], got["card_id"]))
            self.assertEqual(len(pairs), ref["card_id"].nunique())
            self.assertLessEqual(got["card_id"].max(), ref["card_id"].nunique() + 1000)
        self.assertEqual(dx_scan.scan(out, k=1, source_dataset=self.build), [])
        self.assertEqual(dx_scan.scan(out, k=1, for_publication=True)[:1], ["G9 the manifest is not a publishable release candidate"])

    def test_k_anonymity_suppression(self):
        out = self.out()
        manifest, report = dx.export(self.build, self.map, out, self.tmp / "none.json", pretend=True, k=9, seed=4)
        self.assertEqual(manifest["users"], 0)  # 8 eligible users < k: nothing is written
        self.assertEqual(report["suppressed_k_anonymity"], 8)
        self.assertEqual(dx_scan.scan(out, k=9), [])

    def test_relative_time_column(self):
        out = self.out()
        dx.export(self.build, self.map, out, self.tmp / "none.json", pretend=True, k=1, relative_time=True, seed=5)
        got = pd.read_parquet(out / "revlogs" / "user_id=1")
        self.assertEqual(got[dx.RELATIVE_TIME_COLUMN].min(), 0)
        self.assertEqual(dx_scan.scan(out, k=1), [])

    def tamper(self, change):
        out = self.out()
        dx.export(self.build, self.map, out, self.tmp / "none.json", pretend=True, k=1, seed=6)
        self.assertEqual(dx_scan.scan(out, k=1), [])
        change(out)
        return dx_scan.scan(out, k=1, source_dataset=self.build)

    def rewrite(self, path, frame, metadata=None):
        table = pa.Table.from_pandas(frame, preserve_index=False).replace_schema_metadata(metadata)
        pq.write_table(table, path)

    def test_scanner_catches_tampering(self):
        u1 = lambda o, t: o / t / "user_id=1" / "data.parquet"  # noqa: E731

        def raw_card_ids(o):
            src = pd.read_parquet(next((self.build / "revlogs").glob("user_id=*")))
            rev = pd.read_parquet(u1(o, "revlogs"))
            rev["card_id"] = src["card_id"].iloc[0]
            self.rewrite(u1(o, "revlogs"), rev)

        def extra_column(o):
            self.rewrite(u1(o, "cards"), pd.read_parquet(u1(o, "cards")).assign(extra=1))

        def string_column(o):
            self.rewrite(u1(o, "decks"), pd.read_parquet(u1(o, "decks")).assign(deck_id="Japanese"))

        def extra_file(o):
            (o / "notes.txt").write_text("hello", encoding="utf-8")

        def timestamps(o):
            rev = pd.read_parquet(u1(o, "revlogs"))
            rev["elapsed_seconds"] = T0
            self.rewrite(u1(o, "revlogs"), rev)

        def manifest_string(o):
            m = json.loads((o / "manifest.json").read_text(encoding="utf-8"))
            m["version"] = "my collection from Anki Data"
            (o / "manifest.json").write_text(json.dumps(m), encoding="utf-8")

        def metadata(o):
            self.rewrite(u1(o, "cards"), pd.read_parquet(u1(o, "cards")), {b"pandas": b"{}"})

        def missing_user(o):
            for t in dx_scan.TABLES:
                shutil.rmtree(o / t / "user_id=1")

        cases = {"raw_card_ids": (raw_card_ids, ("G3", "G4", "G5")), "extra_column": (extra_column, ("G2",)),
                 "string_column": (string_column, ("G2",)), "extra_file": (extra_file, ("G1",)),
                 "timestamps": (timestamps, ("G3",)), "manifest_string": (manifest_string, ("G6",)),
                 "metadata": (metadata, ("G2",)), "missing_user": (missing_user, ("G1",))}
        for name, (change, gates) in cases.items():
            with self.subTest(name):
                problems = self.tamper(change)
                self.assertTrue(problems, name)
                for g in gates:
                    self.assertTrue(any(p.startswith(g) for p in problems), (name, g, problems))

    def test_output_path_guards(self):
        with self.assertRaises(SystemExit):
            dx.check_output_path(dx.REPO / "docs" / "dx-test")
        with self.assertRaises(SystemExit):
            dx.check_output_path("D:/Dropbox/Anki Data/dx-test")


if __name__ == "__main__":
    unittest.main(verbosity=1)
