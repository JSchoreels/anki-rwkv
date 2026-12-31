"""MIT training dataset milestones of the campaign page, on synthetic collections and consents only (CPU, no real data).

  python scripts/check_donations_dataset_goals.py

Cases: per-file consent selection on the inventory (a yes with v1, v2 or v4 counts; a no, a v3 yes, no row at all, a
ledger withdrawal by donor ID or by file hash, a research share named like an upload, a collection inside a zip, a
conformed copy without a valid record or with other bytes than its record do not); a donor with a public and a private
file counts with the public file's reviews only; the figures equal the page's own inventory steps on the releasable
files; rounding (donors floored to a multiple of 5, reviews to 2 significant figures, none below 5 donors, figures
frozen until the floored donor count moves); the privacy check; a missing, stale or malformed consents file keeps the
last published figures or "not updated yet"; the dataset series of the progress chart (points only where the
floored donor count moves, frozen once published, a donor's reviews counted from the upload carrying the consent, the
privacy check); and publish_donations_page.py itself (a subprocess with its own
LOCALAPPDATA) writing the block at the last point when only the consents changed, leaving it as is when the consents
file is then removed, and passing --check.
"""

import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import donations_incremental as inc  # noqa: E402
import dx_consent as dc  # noqa: E402
import publish_donations_page as pub  # noqa: E402
from check_dx_export import consent_row, upload_name, write_collection, write_consents  # noqa: E402

TIMES = [f"2026-12-01T00-00-{i:02d}.000Z" for i in range(20)]


def dc_sha(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def revlog_count(path):
    with sqlite3.connect(path) as con:
        return con.execute("select count(*) from revlog").fetchone()[0]


class Rounding(unittest.TestCase):
    def test_floor_and_sig_figs(self):
        b = pub.dataset_goals_block(23, 1_234_567, "2026-12-10")
        self.assertEqual((b["donors"], b["reviews"]), (20, 1_200_000))
        self.assertEqual(pub.dataset_problems(b), [])
        self.assertEqual(b["goals"][0]["users_pct"], 2.0)  # 20 of 1,000
        b = pub.dataset_goals_block(4, 50_000, "2026-12-10")
        self.assertEqual((b["donors"], b["reviews"]), (0, None))  # below 5 donors: no review figure at all
        self.assertEqual(pub.dataset_problems(b), [])
        b = pub.dataset_goals_block(5, 98_765, "2026-12-10")
        self.assertEqual((b["donors"], b["reviews"]), (5, 99_000))

    def test_figures_move_only_with_a_donor_step(self):
        old = pub.dataset_goals_block(21, 1_234_567, "2026-12-09")
        same = pub.dataset_goals_block(24, 2_345_678, "2026-12-10", old)
        self.assertEqual((same["donors"], same["reviews"]), (20, 1_200_000))  # 3 more donors: nothing moves
        self.assertEqual(same["consents_as_of"], "2026-12-10")
        moved = pub.dataset_goals_block(25, 2_345_678, "2026-12-10", old)
        self.assertEqual((moved["donors"], moved["reviews"]), (25, 2_300_000))
        down = pub.dataset_goals_block(19, 900_000, "2026-12-10", old)  # a withdrawal below the step
        self.assertEqual((down["donors"], down["reviews"]), (15, 900_000))

    def test_privacy_check(self):
        good = pub.dataset_goals_block(30, 2_000_000, "2026-12-10")
        self.assertEqual(pub.dataset_problems(good), [])
        self.assertEqual(pub.dataset_problems(pub.dataset_goals_pending(None)), [])
        bad = [dict(good, donors=23), dict(good, reviews=1_234_567), dict(good, donors=0),
               dict(good, consents_as_of="2026-12-10T10:00"), dict(good, extra=1),
               dict(good, goals=pub.dataset_goal_rows(35, 2_000_000)),
               dict(pub.dataset_goals_pending(None), donors=5)]
        for b in bad:
            self.assertTrue(pub.dataset_problems(b), b)
        doc = pub.build({"donors_with_reviews": 10, "reviews_unique": 1_000, "collections": 12}, "fp",
                        "2026-12-10T00:00Z", good)
        self.assertEqual(pub.privacy_problems(doc, None), [])
        self.assertTrue(pub.privacy_problems(dict(doc, dataset_goals=dict(good, donors=7)), None))


class ColsSelection(unittest.TestCase):
    """releasable_cols on inventory-like collection rows (no arrays): conformed copies and zips."""

    def test_conformed_and_zip(self):
        tmp = Path(tempfile.mkdtemp(prefix="dsg-cols-"))
        try:
            folder = tmp / "Anki Data"
            folder.mkdir()
            u = [str(uuid.UUID(int=k << 64 | 9, version=4)) for k in range(1, 6)]
            names = [upload_name(x, TIMES[k], "colpkg") for k, x in enumerate(u)]
            for n in names:
                (folder / n).write_bytes(n.encode())
            out_sha = {n: dc_sha(folder / n) for n in names}
            index = {dc.norm_path(folder / n): {"input": f"D:/Collection Archive/Anki Data/{n}", "output": str(folder / n),
                                                "output_sha256": out_sha[n], "sha256": f"{k:064x}"}
                     for k, n in enumerate(names) if k != 3}  # file 3: no conform record
            releasable = {dc.campaign_upload(n): {"public_sharing": 1} for n in names}
            cols = [{"source": "campaign", "folder": folder.name, "name": n, "label": n, "sha": out_sha[n], "n": 1}
                    for n in names]
            cols[1] = dict(cols[1], sha="0" * 64)  # bytes differ from the record: never releasable
            cols[4] = dict(cols[4], label=names[4] + "::inner.colpkg")  # a collection inside an archive
            got = pub.releasable_cols(cols, [folder], releasable, set(), index)
            self.assertEqual([c["name"] for c in got], [names[0], names[2]])
            # a withdrawal by the SOURCE's hash (the conform record's sha256) removes the copy too
            got = pub.releasable_cols(cols, [folder], releasable, {f"{2:064x}"}, index)
            self.assertEqual([c["name"] for c in got], [names[0]])
            # a research share is never eligible, whatever its name and consents
            got = pub.releasable_cols([dict(cols[0], source="LMSherlock")], [folder], releasable, set(), index)
            self.assertEqual(got, [])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class Inventory(unittest.TestCase):
    """The real inventory cache on synthetic collections, then the page's dataset figures and the publisher."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="dsg-inv-"))
        rng = np.random.default_rng(5)
        cls.camp, cls.research = cls.tmp / "Anki Data", cls.tmp / "Jarrett User Collections"
        cls.camp.mkdir()
        cls.research.mkdir()
        roles = ["yes1", "yes2", "yes4", "yes1b", "yes4b", "no", "v3", "none", "wd_uuid", "wd_hash", "partial"]
        cls.u = {r: str(uuid.UUID(int=int(rng.integers(1, 2**62)) << 64 | 7, version=4)) for r in roles}
        cls.files = {}
        for i, r in enumerate(roles):
            path = cls.camp / upload_name(cls.u[r], TIMES[i])
            write_collection(path, rng, hour=(i * 2 + 1) % 24, n_cards=20, days=90,
                             card_base=1_600_000_000_000 + i * 10_000_000)
            cls.files[r] = path
        # the partial donor's second upload, without any consents row: the first file's reviews plus more
        second = cls.camp / upload_name(cls.u["partial"], TIMES[15])
        shutil.copyfile(cls.files["partial"], second)
        with sqlite3.connect(second) as con:
            top = con.execute("select max(id) from revlog").fetchone()[0]
            con.executemany("insert into revlog values (?,?,0,3,1,0,2500,5000,1)",
                            [(top + 86_400_000 * (k + 1), 1_600_000_000_000 + 10 * 10_000_000 + 1000) for k in range(40)])
        cls.files["partial2"] = second
        # a research share named like an upload, with a yes row: never eligible
        cls.research_file = cls.research / upload_name(cls.u["yes1"], TIMES[19])
        write_collection(cls.research_file, rng, hour=23, n_cards=20, days=90, card_base=1_700_000_000_000)
        rows = [consent_row(cls.u["yes1"], TIMES[0]), consent_row(cls.u["yes2"], TIMES[1], text="dx-consent-v2"),
                consent_row(cls.u["yes4"], TIMES[2], text="dx-consent-v4"), consent_row(cls.u["yes1b"], TIMES[3]),
                consent_row(cls.u["yes4b"], TIMES[4], text="dx-consent-v4"),
                consent_row(cls.u["no"], TIMES[5], sharing=0, text="dx-consent-v4"),
                consent_row(cls.u["v3"], TIMES[6], text="dx-consent-v3"),
                consent_row(cls.u["wd_uuid"], TIMES[8]), consent_row(cls.u["wd_hash"], TIMES[9], text="dx-consent-v2"),
                consent_row(cls.u["partial"], TIMES[10], text="dx-consent-v4"),
                consent_row(cls.u["yes1"], TIMES[19]),  # the research share's name
                consent_row(str(uuid.UUID(int=12345 << 64 | 3, version=4)), TIMES[12])]  # a file never received
        cls.consents = write_consents(cls.tmp / "consents.json", rows)
        cls.ledger = cls.tmp / "ledger.json"
        cls.ledger.write_text(json.dumps({"schema": dc.LEDGER_SCHEMA, "entries": [
            {"entry_id": "t1", "withdrawn_utc": "2026-12-05", "donor_uuids": [cls.u["wd_uuid"]]},
            {"entry_id": "t2", "withdrawn_utc": "2026-12-05", "file_sha256": [dc_sha(cls.files["wd_hash"])]}]}),
            encoding="utf-8")
        cls.folders = [cls.camp, cls.research]
        cls.cache = inc.Cache(cls.tmp / "cache")
        cls.cols, pending, _, _ = inc.refresh(cls.folders, cls.cache, labels=("campaign", "LMSherlock"), settle=0,
                                              workers=1)
        assert not pending, pending
        cls.pairs = inc.update_pairs(cls.cache, cls.cols)
        cls.public = ["yes1", "yes2", "yes4", "yes1b", "yes4b", "partial"]

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_selection_and_counts(self):
        donors, reviews = pub.dataset_figures(inc, self.cache, self.cols, self.folders, self.pairs, self.consents,
                                              self.ledger, None)
        self.assertEqual(donors, len(self.public))
        self.assertEqual(reviews, sum(revlog_count(self.files[r]) for r in self.public))
        # the full inventory groups the partial donor's two files into one donor holding the second file's extras
        # and the research share with the donor whose ID its name carries
        full = inc.compute(self.cache, self.cols, history=False, pairs=self.pairs)["agg"]
        self.assertEqual(full["donors_with_reviews"], len(self.files) + 1 - 2)  # 12 files + research - 2 merged
        self.assertGreater(full["reviews_unique"], reviews)
        # the subset's counts equal the page's own steps on exactly the expected files
        names = {self.files[r].name for r in self.public}
        expected = inc.compute(self.cache, [c for c in self.cols if c["name"] in names and c["source"] == "campaign"],
                               history=False, pairs=self.pairs, scope=pub.DATASET_SCOPE, gc=False)["agg"]
        self.assertEqual((donors, reviews), (expected["donors_with_reviews"], pub.milestone_reviews(expected)))
        # the full run's range edges are untouched by the subset (its own scope)
        self.assertIn("id_edges" + pub.DATASET_SCOPE, self.cache.index)
        block = pub.dataset_goals_block(donors, reviews, "2026-12-10")
        self.assertEqual(block["donors"], 5)
        self.assertEqual(block["reviews"], pub.round_sig(reviews))
        self.assertEqual(pub.dataset_problems(block), [])

    def test_no_consents_and_unreadable_consents(self):
        opts = SimpleNamespace(consents=self.tmp / "absent.json", ledger=self.ledger, conform_state=None,
                               consents_max_age_days=14)
        args = (inc, self.cache, self.cols, self.folders, self.pairs)
        self.assertEqual(pub.refresh_dataset_goals(None, *args, opts)["status"], "not_updated")
        old = pub.dataset_goals_block(12, 400_000, "2026-12-01")
        self.assertEqual(pub.refresh_dataset_goals(old, *args, opts), old)  # last figures, with their date
        broken = self.tmp / "broken.json"
        broken.write_text(json.dumps([{"results": [{"collection_id": "x"}], "success": True}]), encoding="utf-8")
        opts.consents = broken
        self.assertEqual(pub.refresh_dataset_goals(old, *args, opts), old)
        self.assertEqual(pub.refresh_dataset_goals(None, *args, opts)["status"], "not_updated")
        stale = self.tmp / "stale.json"
        shutil.copyfile(self.consents, stale)
        past = time.time() - 30 * 86400
        os.utime(stale, (past, past))
        opts.consents = stale
        self.assertEqual(pub.consents_status(stale)[0], "stale")
        self.assertEqual(pub.refresh_dataset_goals(old, *args, opts), old)
        opts.consents_max_age_days = 60
        fresh = pub.refresh_dataset_goals(old, *args, opts)
        self.assertEqual((fresh["status"], fresh["donors"]), ("ok", 5))

    def test_publisher_updates_the_block_at_the_last_point(self):
        local = self.tmp / "localappdata"
        out = self.tmp / "out"
        out.mkdir()
        hist = [{"t": "2030-01-01T00:00Z", "donors": 10, "reviews": 1_000, "collections": 12}]
        doc = pub.build({"donors_with_reviews": 10, "reviews_unique": 1_000, "collections": 12}, "fp",
                        "2030-01-01T00:00Z")
        del doc["dataset_goals"], doc["dataset_history"]  # a page written before the dataset milestones
        (out / "donations.json").write_text(json.dumps(doc), encoding="utf-8")
        (out / "donations-history.json").write_text(json.dumps(hist), encoding="utf-8")
        consents = self.tmp / "consents-pub.json"
        shutil.copyfile(self.consents, consents)
        env = dict(os.environ, LOCALAPPDATA=str(local), ANKI_RWKV_CONSENTS_MAX_AGE_DAYS="14")

        def run(*extra):
            cmd = [sys.executable, "-X", "utf8", str(HERE / "publish_donations_page.py"), "--folder", str(self.camp),
                   "--folder", str(self.research), "--cache", str(self.tmp / "cache-pub"), "--settle", "0",
                   "--workers", "1", "--out-dir", str(out), "--consents", str(consents), "--ledger", str(self.ledger),
                   "--conform-state", "none", *extra]
            done = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", env=env)
            self.assertEqual(done.returncode, 0, done.stderr[-2000:])
            return done.stdout.strip().splitlines()[-1]

        self.assertIn("dataset milestones ok", run())
        got = json.loads((out / "donations.json").read_text(encoding="utf-8"))
        block = got["dataset_goals"]
        self.assertEqual((block["status"], block["donors"]), ("ok", 5))
        self.assertEqual(block["reviews"], pub.round_sig(sum(revlog_count(self.files[r]) for r in self.public)))
        self.assertEqual({k: v for k, v in got.items() if k not in ("generated", "dataset_goals", "dataset_history")},
                         {k: v for k, v in doc.items() if k != "generated"})  # the totals are left as they were
        # the dataset series: the six public donors' files arrived on 12-01, floored to one point of 5 donors
        self.assertEqual(got["dataset_history"], [{"t": "2026-12-01T00:15Z", "donors": 5,
                                                   "reviews": got["dataset_history"][0]["reviews"]}])
        self.assertEqual(pub.dataset_history_problems(got["dataset_history"]), [])
        self.assertIn("no new point yet", run())  # nothing changed since
        consents.unlink()
        self.assertIn("no new point yet", run())  # no consents file: the last figures stay
        self.assertEqual(json.loads((out / "donations.json").read_text(encoding="utf-8"))["dataset_goals"], block)
        self.assertTrue((local / "anki-rwkv-donations" / "refresh-state.json").exists())  # never the real state
        self.assertEqual(pub.privacy_problems(got, self.folders) + pub.history_problems(hist, got), [])


class DatasetSeries(unittest.TestCase):
    """The dataset series of the progress chart (dataset_history): coarsening, frozen points, privacy check."""
    GRID = 15 * 60_000

    def ends(self, n, start="2026-12-01T00:00Z"):
        return [inc.parse_iso(start) + k * self.GRID for k in range(1, n + 1)]

    def test_points_only_when_the_floored_donor_count_moves(self):
        ends = self.ends(8)
        donors = dict(zip(ends, [3, 5, 7, 9, 10, 12, 14, 15]))
        reviews = dict(zip(ends, [9_000, 12_345, 20_000, 33_333, 41_234, 50_000, 60_000, 77_777]))
        pts = pub.dataset_points(reviews.get, donors.get, ends, [])
        self.assertEqual(pts, [{"t": "2026-12-01T00:30Z", "donors": 5, "reviews": 12_000},  # none below 5 donors
                               {"t": "2026-12-01T01:15Z", "donors": 10, "reviews": 41_000},  # 7 and 9 floor to 5
                               {"t": "2026-12-01T02:00Z", "donors": 15, "reviews": 78_000}])
        self.assertEqual(pub.dataset_history_problems(pts), [])

    def test_frozen_points_stay_and_a_withdrawal_steps_down(self):
        ends = self.ends(6)
        frozen = [{"t": "2026-12-01T00:30Z", "donors": 10, "reviews": 100_000}]
        donors = dict(zip(ends, [12, 13, 11, 9, 9, 16]))  # a late file before 00:30 counts in the next point
        reviews = dict(zip(ends, [120_000, 130_000, 110_000, 95_000, 95_000, 160_000]))
        pts = pub.dataset_points(reviews.get, donors.get, ends, frozen)
        self.assertEqual(pts, [{"t": "2026-12-01T01:00Z", "donors": 5, "reviews": 95_000},
                               {"t": "2026-12-01T01:30Z", "donors": 15, "reviews": 160_000}])
        self.assertEqual(pub.dataset_history_problems(frozen + pts), [])

    def test_privacy_check(self):
        good = [{"t": "2026-12-01T00:15Z", "donors": 5, "reviews": 12_000},
                {"t": "2026-12-01T01:00Z", "donors": 10, "reviews": 41_000}]
        self.assertEqual(pub.dataset_history_problems(good), [])
        self.assertEqual(pub.dataset_history_problems([]), [])
        bad = [[dict(good[0], donors=6)], [dict(good[0], donors=0, reviews=0)], [dict(good[0], reviews=12_345)],
               [dict(good[0], t="2026-12-01T00:07Z")], [dict(good[0], collections=3)], [good[1], good[0]],
               [good[0], dict(good[1], donors=5)], [dict(good[0], donors=True)], {"t": good}]
        for b in bad:
            self.assertTrue(pub.dataset_history_problems(b), b)
        doc = pub.build({"donors_with_reviews": 20, "reviews_unique": 50_000, "collections": 22}, "fp",
                        "2026-12-01T01:00Z", pub.dataset_goals_block(10, 41_000, "2026-12-01"), good)
        self.assertEqual(pub.privacy_problems(doc, None), [])
        self.assertTrue(pub.privacy_problems(dict(doc, inventory_run="2026-12-01T00:45Z"), None))  # after the totals
        self.assertTrue(pub.privacy_problems(dict(doc, dataset_history=[dict(good[0], donors=7)]), None))


class DatasetSeriesInventory(unittest.TestCase):
    """The series on the real inventory cache: synthetic donors, the reviews of a donor counted from the upload that
    carries the consent (an earlier private upload of the same reviews does not count)."""

    def test_reviews_count_from_the_consenting_upload(self):
        tmp = Path(tempfile.mkdtemp(prefix="dsg-series-"))
        try:
            rng = np.random.default_rng(11)
            camp = tmp / "Anki Data"
            camp.mkdir()
            day1 = [f"2026-12-01T00-00-{i:02d}.000Z" for i in range(10)]
            day2 = "2026-12-02T00-00-05.000Z"
            u = [str(uuid.UUID(int=int(rng.integers(1, 2**62)) << 64 | 5, version=4)) for _ in range(10)]
            files, rows = [], []
            for i in range(10):  # donors 0-8 say yes on day 1; donor 9 uploads privately on day 1
                path = camp / upload_name(u[i], day1[i])
                write_collection(path, rng, hour=i * 2 + 1, n_cards=15, days=60,
                                 card_base=1_600_000_000_000 + i * 10_000_000)
                files.append(path)
                rows.append(consent_row(u[i], day1[i], sharing=0 if i == 9 else 1, text="dx-consent-v4"))
            late = camp / upload_name(u[9], day2)  # donor 9 again on day 2, same reviews and more, with a yes
            shutil.copyfile(files[9], late)
            with sqlite3.connect(late) as con:
                top = con.execute("select max(id) from revlog").fetchone()[0]
                con.executemany("insert into revlog values (?,?,0,3,1,0,2500,5000,1)",
                                [(top + 86_400_000 * (k + 1), 1_600_000_000_000 + 9 * 10_000_000 + 1000)
                                 for k in range(25)])
            rows.append(consent_row(u[9], day2, text="dx-consent-v4"))
            consents = write_consents(tmp / "consents.json", rows)
            cache = inc.Cache(tmp / "cache")
            cols, pending, t_first, _ = inc.refresh([camp], cache, labels=("campaign",), settle=0, workers=1)
            self.assertEqual(pending, [])
            pairs = inc.update_pairs(cache, cols)
            opts = SimpleNamespace(consents=consents, ledger=tmp / "absent-ledger.json", conform_state=None,
                                   consents_max_age_days=10_000)
            until = inc.parse_iso("2026-12-03T00:00Z")
            block, pts = pub.refresh_dataset(None, [], inc, cache, cols, [camp], pairs, opts, t_first, until)
            first9 = sum(revlog_count(f) for f in files[:9])
            self.assertEqual(pts, [{"t": "2026-12-01T00:15Z", "donors": 5, "reviews": pub.round_sig(first9)},
                                   {"t": "2026-12-02T00:15Z", "donors": 10,
                                    "reviews": pub.round_sig(first9 + revlog_count(late))}])
            self.assertEqual(pub.dataset_history_problems(pts), [])
            self.assertEqual((block["donors"], block["reviews"]), (10, pts[-1]["reviews"]))
            # frozen: a second run adds nothing; consents missing: the series is not updated (None)
            self.assertEqual(pub.refresh_dataset(block, pts, inc, cache, cols, [camp], pairs, opts, t_first,
                                                 until)[1], pts)
            opts.consents = tmp / "absent.json"
            self.assertIsNone(pub.refresh_dataset(block, pts, inc, cache, cols, [camp], pairs, opts, t_first,
                                                  until)[1])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
