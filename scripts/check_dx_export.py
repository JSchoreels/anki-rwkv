"""Self-test of the Tier A export (DX01) on synthetic collections only (no real data, no network, CPU).

Builds small synthetic Anki collections in a temp folder (campaign donors named as the donation Worker names uploads,
anki-<donor ID>-<UTC time>.<ext>, plus one donor in a research-share folder), runs the real converter
(scripts/donations_to_dataset.py --donor-map), writes the Worker's consents rows (wrangler --json shape) and a
withdrawal ledger, runs scripts/dx_export.py and checks:

  - no consents -> empty export that passes the scanner (the dry run of today);
  - per-upload consent (yes with dx-consent-v1 or v2) -> exactly those users; an unknown or missing text version, a
    later `no`, a ledger withdrawal (donor ID or file hash) exclude; the research share never; a v1 ledger is refused;
  - the per-upload rule itself (yes, no, yes -> only the last upload; a no at the same time withdraws; Dropbox
    renames never parse);
  - the cross-client case (fsrs4anki-helper#666): a Helper upload without the header never becomes releasable through
    a later yes; --stage-to copies only the releasable files, the export of the staged build holds only them, and a
    later `no` or a ledger withdrawal leaves nothing;
  - migration 0003 on the old schema: the backfill gives each consents row its file and adds the deduplicated
    answers, the result matches schema.sql, and dx_export's rule applies to it;
  - re-keyed ids, no review_time, the review rows equal to the converter's apart from the id permutation;
  - k-anonymity suppression; the scanner passes on the real export;
  - every tampering the scanner must catch (raw ids, extra column, string column, extra file, absolute timestamps,
    a manifest string outside the allowlist, a hash mismatch, too few users, pretend consent for publication).

  python scripts/check_dx_export.py        (unittest; a few seconds)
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
WORKER = HERE.parent / "donation-worker"
sys.path.insert(0, str(HERE))
import dx_export as dx  # noqa: E402
import dx_scan  # noqa: E402

DAY = 86_400_000
T0 = 1_640_995_200_000  # 2022-01-01 UTC
NORMAL_DECK = bytes([0x0A, 0x02, 0x08, 0x01])  # Deck.kind = Normal {config_id = 1}


def upload_name(u, time, ext="anki21"):
    """The donation Worker's name for an upload of donor ID u at the UTC time string `time`."""
    return f"anki-{u}-{time}.{ext}"


def time_ms(time):
    """ms since epoch of a Worker time string (2026-12-01T00-00-01.000Z)."""
    day, clock = time.split("T")
    return int(pd.Timestamp(f"{day}T{clock[:8].replace('-', ':')}{clock[8:-1]}", tz="UTC").value // 1_000_000)


def consent_row(u, time, sharing=1, text="dx-consent-v1", destination=True):
    """One consents row as wrangler --json prints it; destination=True names the upload at `time`."""
    return {"collection_id": u, "public_sharing": sharing, "recorded_at": time_ms(time), "text_version": text,
            "destination": f"/Anki Data/{upload_name(u, time, 'colpkg')}" if destination else None}


def write_consents(path, rows):
    """The consents rows in the shape of `wrangler d1 execute --json`."""
    path.write_text(json.dumps([{"results": rows, "success": True, "meta": {"rows_read": len(rows)}}]),
                    encoding="utf-8")
    return path


def convert(folder, out, donor_map):
    """Run the real converter on one campaign folder and return its donor map."""
    cmd = [sys.executable, "-X", "utf8", str(HERE / "donations_to_dataset.py"), "--folder", str(folder),
           "--source-labels", "campaign", "--out", str(out), "--donor-map", str(donor_map), "--validate", "0"]
    done = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    if done.returncode:
        raise RuntimeError(done.stderr[-2000:])
    return json.loads(donor_map.read_text(encoding="utf-8"))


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
        cls.times = [f"2026-12-01T00-00-{i:02d}.000Z" for i in range(8)]
        for i, u in enumerate(cls.uuids):  # 8 campaign donors, distinct study hours and id ranges
            write_collection(camp / upload_name(u, cls.times[i]), rng, hour=i * 2 + 1, n_cards=25,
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

    def ledger(self, entries, schema=dx.LEDGER_SCHEMA):
        path = self.tmp / f"ledger-{TierA.n}.json"
        path.write_text(json.dumps({"schema": schema, "entries": entries}), encoding="utf-8")
        return path

    def consents(self, rows):
        return write_consents(self.tmp / f"consents-{TierA.n}.json", rows)

    def withdrawal(self, i, by="uuid"):
        e = {"entry_id": f"w{i:04d}", "withdrawn_utc": "2026-12-02", "evidence": "synthetic"}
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
        times = {(f["donor_uuid"], f["upload_time"]) for fs in self.donor_map["users"].values() for f in fs}
        self.assertEqual(times, set(zip(self.uuids, self.times)) | {(None, None)})
        text = self.map.read_text(encoding="utf-8")
        self.assertNotIn("anki-", text)  # hashes and donor IDs only, no file names
        self.assertNotIn("share-1", text)

    def test_no_consents_is_empty_and_passes(self):
        out = self.out()
        manifest, report = dx.export(self.build, self.map, out, self.tmp / "no-ledger.json", seed=1,
                                     consents_path=self.tmp / "no-consents.json")
        self.assertEqual(manifest["users"], 0)
        self.assertEqual(report["excluded_no_consent"], 8)
        self.assertEqual(report["excluded_research_source"], 1)
        self.assertEqual(dx_scan.scan(out), [])
        self.assertFalse((out / f"{out.name}.local-report.json").exists())  # the report sits next to the export

    def test_consent_withdrawal_and_research_share(self):
        u, t = self.uuids, self.times
        rows = [consent_row(u[0], "2026-11-30T00-00-00.000Z", sharing=0),  # an earlier no: the later yes counts
                consent_row(u[0], t[0]), consent_row(u[1], t[1]), consent_row(u[2], t[2]), consent_row(u[3], t[3]),
                consent_row(u[4], t[4], text="dx-consent-v2"),
                consent_row(u[5], t[5], text="dx-consent-v9"),             # unknown wording: excluded
                consent_row(u[6], t[6], text=None),                        # no wording: excluded
                consent_row(u[7], t[7], text="dx-consent-v3"),
                consent_row(u[2], "2026-12-02T00-00-00.000Z", sharing=0)]  # donor 2 said no later: excluded
        # a yes naming the research share's donor can never cover it (no donor ID, research source)
        rows.append(consent_row(str(uuid.UUID(int=99, version=4)), t[0]))
        ledger = self.ledger([self.withdrawal(1), self.withdrawal(3, by="sha")])  # donors 1 and 3 withdrew
        out = self.out()
        manifest, report = dx.export(self.build, self.map, out, ledger, k=1, seed=2,
                                     consents_path=self.consents(rows))
        self.assertEqual(report["eligible"], 3)  # donors 0 (v1), 4 (v2) and 7 (v3)
        self.assertEqual(report["excluded_no_consent"], 5)
        self.assertEqual(report["excluded_research_source"], 1)
        self.assertEqual(manifest["users"], 3)
        self.assertEqual(manifest["consent"]["ledger_entries_used"], 3)
        self.assertEqual(manifest["consent"]["text_versions"], ["dx-consent-v1", "dx-consent-v2", "dx-consent-v3"])
        self.assertEqual(dx_scan.scan(out, k=1, source_dataset=self.build), [])
        self.assertTrue(dx_scan.scan(out, k=5))  # the default k fails on 3 users
        # bare rows are read as well; a v1 ledger (positive consent entries) is refused
        bare = self.tmp / "bare-consents.json"
        bare.write_text(json.dumps(rows), encoding="utf-8")
        self.assertEqual(dx.load_consents(bare), rows)
        with self.assertRaises(SystemExit):
            dx.load_ledger(self.ledger([], schema="anki-rwkv-consent-ledger/1"))

    def test_releasable_rule(self):
        x = self.uuids[0]
        a, b, c = "2026-12-01T10-00-00.000Z", "2026-12-01T11-00-00.000Z", "2026-12-01T12-00-00.000Z"
        key = lambda time: (x, time)  # noqa: E731
        empty = {"entries": []}
        rows = [consent_row(x, a), consent_row(x, b, sharing=0), consent_row(x, c)]
        self.assertEqual(set(dx.releasable_uploads(rows, empty)), {key(c)})  # yes(A), no(B), yes(C) -> only C
        same_time = [consent_row(x, a), {**consent_row(x, b, sharing=0), "recorded_at": time_ms(a)}]
        self.assertEqual(dx.releasable_uploads(same_time, empty), {})  # a no at the same time withdraws
        no_destination = [consent_row(x, a, destination=False), consent_row(x, b, sharing=0, destination=False)]
        self.assertEqual(dx.releasable_uploads(no_destination, empty), {})
        self.assertEqual(dx.releasable_uploads(no_destination[:1] + [consent_row(x, c)], empty).keys(), {key(c)})
        other = {**consent_row(x, a), "destination": f"/Anki Data/{upload_name(self.uuids[1], a, 'colpkg')}"}
        self.assertEqual(dx.releasable_uploads([other], empty), {})  # a path of another collection covers nothing
        renamed = {**consent_row(x, a), "destination": f"/Anki Data/anki-{x}-{a} (1).colpkg"}
        self.assertEqual(dx.releasable_uploads([renamed], empty), {})
        self.assertEqual(dx.releasable_uploads([consent_row(x.upper(), a)], empty).keys(), {key(a)})
        self.assertIsNone(dx.campaign_upload(f"anki-{x}-{a} (1).colpkg"))
        self.assertIsNone(dx.campaign_upload(f"share.zip::anki-{x}-{a}.colpkg"))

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

    def test_cross_client_per_upload(self):
        """fsrs4anki-helper#666: a Helper upload without the header, then a fork upload with yes, same collection."""
        tmp = Path(tempfile.mkdtemp(prefix="dx-cross-client-"))
        try:
            self.cross_client(tmp)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def cross_client(self, tmp):
        x = str(uuid.UUID(int=0x5EED << 64 | 9, version=4))
        ta, tb, tc = "2026-11-30T10-00-00.000Z", "2026-12-02T10-00-00.000Z", "2026-12-03T10-00-00.000Z"
        src = tmp / "campaign"
        src.mkdir()
        file_b = src / upload_name(x, tb)
        write_collection(file_b, np.random.default_rng(5), hour=9, n_cards=30, days=120,
                         card_base=1_650_000_000_000)
        with sqlite3.connect(file_b) as con:
            reviews_b = con.execute("select count(*) from revlog").fetchone()[0]
        file_a = src / upload_name(x, ta)  # the older Helper snapshot: B's history up to a cutoff
        shutil.copy(file_b, file_a)
        with sqlite3.connect(file_a) as con:
            con.execute("delete from revlog where id >= ?", (T0 + 60 * DAY,))
        con.close()
        full_map = convert(src, tmp / "build-full", tmp / "map-full.json")
        self.assertEqual(len(full_map["users"]), 1)  # the converter merges A and B into one user
        self.assertEqual(len(next(iter(full_map["users"].values()))), 2)

        yes_b = [consent_row(x, tb)]  # Helper 26.11.30 sent no header for A: no row
        consents = write_consents(tmp / "consents-b.json", yes_b)
        no_ledger = tmp / "no-ledger.json"
        manifest, report = dx.export(tmp / "build-full", tmp / "map-full.json", tmp / "export-full", no_ledger,
                                     k=1, seed=7, consents_path=consents)
        self.assertEqual(manifest["users"], 0)
        self.assertEqual(report["excluded_withdrawn_or_partial"], 1)  # A is not releasable: the user is partial

        staged = dx.stage([src], tmp / "stage-b", consents, no_ledger)
        self.assertEqual(sorted(p.name for p in (tmp / "stage-b").iterdir()), [file_b.name])
        self.assertEqual(staged, {"files_seen": 2, "staged": 1, "not_releasable": 1, "withdrawn_by_file_hash": 0})
        self.assertTrue(file_a.exists() and file_b.exists())  # copied, never moved
        convert(tmp / "stage-b", tmp / "build-b", tmp / "map-b.json")
        manifest, _ = dx.export(tmp / "build-b", tmp / "map-b.json", tmp / "export-b", no_ledger, k=1, seed=8,
                                consents_path=consents)
        self.assertEqual(manifest["users"], 1)
        self.assertEqual(manifest["reviews"], reviews_b)
        self.assertEqual(manifest["consent"]["ledger_entries_used"], 1)
        self.assertEqual(dx_scan.scan(tmp / "export-b", k=1, source_dataset=tmp / "build-b"), [])

        # a later Helper yes (v2) covers its own file C only, never A
        file_c = src / upload_name(x, tc)
        shutil.copy(file_b, file_c)
        yes_bc = yes_b + [consent_row(x, tc, text="dx-consent-v2")]
        dx.stage([src], tmp / "stage-bc", write_consents(tmp / "consents-bc.json", yes_bc), no_ledger)
        self.assertEqual(sorted(p.name for p in (tmp / "stage-bc").iterdir()), sorted([file_b.name, file_c.name]))

        # a no recorded after B and C withdraws both; so does a ledger withdrawal of the donor ID
        withdrawn = write_consents(tmp / "consents-no.json", yes_bc + [consent_row(x, "2026-12-04T10-00-00.000Z", 0)])
        ledger = tmp / "ledger.json"
        ledger.write_text(json.dumps({"schema": dx.LEDGER_SCHEMA, "entries": [
            {"entry_id": "w0001", "withdrawn_utc": "2026-12-05", "donor_uuids": [x]}]}), encoding="utf-8")
        for name, consents_path, ledger_path in (("no", withdrawn, no_ledger), ("ledger", consents, ledger)):
            with self.subTest(name):
                self.assertEqual(dx.stage([src], tmp / f"stage-{name}", consents_path, ledger_path)["staged"], 0)
                manifest, _ = dx.export(tmp / "build-b", tmp / "map-b.json", tmp / f"export-{name}", ledger_path,
                                        k=1, seed=9, consents_path=consents_path)
                self.assertEqual(manifest["users"], 0)

    def test_migration_0003_backfill(self):
        """0003 on the schema before it: each consents row gets its file, the answers the old deduplication skipped
        are added from uploads, the columns match schema.sql, and dx_export's rule applies to the result."""
        schema = (WORKER / "schema.sql").read_text(encoding="utf-8")
        destination_column = ("  text_version text,                -- X-Campaign-Consent-Text, null absent\n"
                              "  destination text                  -- requested Dropbox path; null for rows recorded "
                              "before 0003\n);")
        destination_index = "create index if not exists consents_destination on consents (destination);\n"
        self.assertEqual(schema.count(destination_column), 1)
        self.assertEqual(schema.count(destination_index), 1)
        # the schema before 0003: schema.sql without the column and its index (git HEAD moves once this commits)
        old_schema = schema.replace(destination_column, "  text_version text\n);").replace(destination_index, "")
        migration = (WORKER / "migrations" / "0003_consent_destination.sql").read_text(encoding="utf-8")
        x, y, z = (str(uuid.UUID(int=n << 64 | 3, version=4)) for n in (1, 2, 3))
        t = ["2026-12-01T00-00-01.000Z", "2026-12-01T00-00-02.000Z", "2026-12-01T00-00-03.000Z",
             "2026-12-01T00-00-04.000Z", "2026-12-01T00-00-05.000Z", "2026-12-01T00-00-06.000Z"]
        path = lambda u, i: f"/Anki Data/{upload_name(u, t[i], 'colpkg')}"  # noqa: E731
        uploads = [  # (created_at, collection_id, destination, public_sharing, text_version)
            (time_ms(t[0]), x, path(x, 0), 1, "dx-consent-v1"),   # logged in consents
            (time_ms(t[1]), x, path(x, 1), 1, "dx-consent-v1"),   # same answer: skipped by the old dedup
            (time_ms(t[2]), x, path(x, 2), 0, "dx-consent-v1"),   # logged
            (time_ms(t[3]), y, path(y, 3), None, None),           # no header: never a consents row
            (time_ms(t[4]), None, f"/Anki Data/anki-{uuid.UUID(int=7, version=4)}.colpkg", 1, None),  # no ID
            (time_ms(t[5]), x, path(x, 5), 1, "dx-consent-v2"),   # logged
        ]
        old_consents = [(x, 1, time_ms(t[0]), "dx-consent-v1"), (x, 0, time_ms(t[2]), "dx-consent-v1"),
                        (x, 1, time_ms(t[5]), "dx-consent-v2"),
                        (z, 1, time_ms("2026-08-01T00-00-00.000Z"), "dx-consent-v1")]  # its upload was pruned
        con = sqlite3.connect(":memory:")
        con.executescript(old_schema)
        con.executemany("insert into uploads (created_at, route, client, collection_id, destination, public_sharing, "
                        "text_version) values (?, 'link', 'anki-desktop', ?, ?, ?, ?)", uploads)
        con.executemany("insert into consents (collection_id, public_sharing, recorded_at, client, text_version) "
                        "values (?, ?, ?, 'anki-desktop', ?)", old_consents)
        con.executescript(migration)
        got = con.execute("select collection_id, public_sharing, recorded_at, text_version, destination from consents "
                          "order by recorded_at").fetchall()
        self.assertEqual(got, [
            (z, 1, time_ms("2026-08-01T00-00-00.000Z"), "dx-consent-v1", None),
            (x, 1, time_ms(t[0]), "dx-consent-v1", path(x, 0)),
            (x, 1, time_ms(t[1]), "dx-consent-v1", path(x, 1)),
            (x, 0, time_ms(t[2]), "dx-consent-v1", path(x, 2)),
            (x, 1, time_ms(t[5]), "dx-consent-v2", path(x, 5)),
        ])
        self.assertIn("consents_destination", {r[1] for r in con.execute("pragma index_list(consents)")})
        new = sqlite3.connect(":memory:")
        new.executescript(schema)
        self.assertEqual(con.execute("pragma table_info(consents)").fetchall(),
                         new.execute("pragma table_info(consents)").fetchall())
        rows = [dict(zip(dx.CONSENT_COLUMNS, r)) for r in got]
        # yes(t0), yes(t1), no(t2), yes(t5) for x: only the t5 upload; z's row has no file
        self.assertEqual(set(dx.releasable_uploads(rows, {"entries": []})), {(x, t[5])})
        con.close()
        new.close()

    def test_output_path_guards(self):
        with self.assertRaises(SystemExit):
            dx.check_output_path(dx.REPO / "docs" / "dx-test")
        with self.assertRaises(SystemExit):
            dx.check_output_path("D:/Dropbox/Anki Data/dx-test")


if __name__ == "__main__":
    unittest.main(verbosity=1)
