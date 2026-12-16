"""CPU checks for DQ08. Pass --local to verify both prepared public inputs as well."""
from contextlib import redirect_stdout
from io import StringIO
import os
from pathlib import Path
import sys
import tempfile
import tomllib
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import accuracy_loop, expertium_decay, run_full_training as full, training_exclusion as dq

LOCAL = "--local" in sys.argv
if LOCAL:
    sys.argv.remove("--local")


class ExclusionTests(unittest.TestCase):
    def test_december_16_interval_and_obsolete_inputs(self):
        self.assertEqual((dq.START, dq.STOP), (478_000, 2_834_738))
        self.assertEqual(2_334_738 - dq.START, 1_856_738)
        self.assertEqual(dq.STOP - dq.START, 2_356_738)
        old = dict(dataset_revision=f"{full.REVISION}+dq08-v1", dataset_path="old")
        with self.assertRaisesRegex(ValueError, "stale training revision"):
            dq.training_config(dict(old, train_users=[dq.USER]))
        with self.assertRaisesRegex(ValueError, "stale training revision"):
            dq.check_protocol(dict(old, rows=[{"user_id": dq.USER}]))

    def test_fixed_interval_and_later_additions(self):
        table = pa.table({"position": range(9)})
        with patch.multiple(dq, START=3, STOP=7):
            self.assertEqual(dq.retained(table)["position"].to_pylist(), [0, 1, 2, 7, 8])
            with self.assertRaises(ValueError):
                dq.retained(table.slice(0, 6))

    def test_untouched_inputs(self):
        other = dict(train_users=[dq.USER], dataset_path="unrelated", dataset_revision="other")
        self.assertIs(dq.training_config(other), other)
        heldout = dict(train_users=[1], validation_users=[dq.USER], dataset_revision=full.REVISION)
        self.assertIs(dq.training_config(heldout), heldout)
        self.assertFalse(dq.check_protocol({"rows": [{"user_id": 1}]}))
        with self.assertRaises(ValueError):
            dq.training_config(dict(other, dataset_path="anki-revlogs-10k", dataset_revision="new"))
        with self.assertRaises(ValueError):
            dq.training_config(dict(other, dataset_revision=full.REVISION, validation_users=[dq.USER]))

    def test_training_cache_config(self):
        def settings(name):
            return tomllib.loads((ROOT / "configs" / f"{name}.toml").read_text())

        labels, train, test = map(settings, ("labels-train", "preprocess-train", "preprocess-test"))
        self.assertEqual(Path(train["DATA_PATH"]).parent, Path("artifacts/training-data") / dq.RULE)
        self.assertIn(Path(train["DATA_PATH"]).name, dq.EXPORTS)
        self.assertEqual(train["LMDB_PATH"], f"artifacts/train_db-{dq.RULE}")
        self.assertEqual(labels["LABEL_FILTER_LMDB_PATH"], f"artifacts/train_labels-{dq.RULE}")
        self.assertEqual(labels["DATA_PATH"], train["DATA_PATH"])
        self.assertNotEqual(train["DATA_PATH"], test["DATA_PATH"])
        self.assertEqual(train["LABEL_FILTER_LMDB_PATH"], labels["LABEL_FILTER_LMDB_PATH"])
        self.assertNotEqual(train["LABEL_FILTER_LMDB_PATH"], test["LABEL_FILTER_LMDB_PATH"])
        for recipe in ("train-ws", "train-decay"):
            self.assertEqual(settings(recipe)["TRAIN_DATASET_LMDB_PATH"], train["LMDB_PATH"])
            self.assertEqual(settings(recipe)["VALIDATE_DATASET_LMDB_PATH"], test["LMDB_PATH"])

    def test_tiny_schedule_preserves_other_trims(self):
        rows = full.rows_for([dq.USER, 1], {str(dq.USER): dq.STOP, "1": 60})
        rows[1]["train_range"][1] -= 14
        before, after = dq.STOP + 46, dq.START + 46
        schedule = {"total_reviews": 2 * before, "reviews_offset": 0, "segment": True}
        protocol = dict(rows=rows, full_run={"lr_resume": schedule}, dataset_path=full.DATASET,
                        dataset_revision=full.REVISION)
        decay = dict(training_reviews=before + 14, training_reviews_after_trims=before, sm130={})
        view = ROOT / "artifacts" / "example"
        with patch.object(dq, "training_view", return_value=(view, f"{full.REVISION}+{dq.RULE}")), \
                patch.object(dq, "verify_view"), patch.dict(os.environ, GPU_R01_SHARED_DATA_PATH=""):
            updated, metadata = dq.prepare_two_pass(protocol, decay)
            self.assertEqual(updated["full_run"]["lr_resume"]["total_reviews"], 2 * after)
            self.assertEqual(metadata["sm130"]["reviews_per_pass"], after)
            self.assertEqual(metadata["training_reviews"], after + 14)
            self.assertEqual(metadata["training_reviews_after_trims"], after)
            self.assertEqual(updated["rows"][1], rows[1])
            self.assertEqual(dq.exposure(protocol["rows"]), before)
            with self.assertRaises(ValueError):
                dq.check_protocol(dict(updated, full_run=protocol["full_run"]))
            with self.assertRaises(ValueError):
                dq.prepare_two_pass(updated, metadata)

    def test_drop_before_next_review_labels(self):
        from rwkv.data_processing import get_rwkv_data

        reviews = pa.table(dict(card_id=[1, 2, 1, 2, 1], rating=[1, 2, 3, 4, 4], day_offset=range(5),
                                state=[1] * 5, duration=[500] * 5, elapsed_days=[-1, -1, 2, 2, 2],
                                elapsed_seconds=[0, 0, 172800, 172800, 172800]))
        with tempfile.TemporaryDirectory() as temp, patch.multiple(dq, START=3, STOP=5):
            base = Path(temp)
            for kind, table in [("cards", pa.table(dict(card_id=[1, 2], note_id=[1, 2], deck_id=[1, 1]))),
                                ("decks", pa.table(dict(deck_id=[1], parent_id=[0], preset_id=[1]))),
                                ("revlogs", dq.retained(reviews))]:
                part = base / kind / f"user_id={dq.USER}"
                part.mkdir(parents=True)
                pq.write_table(table, part / "data.parquet")
            frame = get_rwkv_data(base, dq.USER)
            self.assertEqual(frame["has_label"].tolist(), [1, 0, 0])
            self.assertEqual(frame["label_review_th"].dropna().tolist(), [3])
            self.assertEqual(frame["label_rating"].iloc[0], 3)

    @unittest.skipUnless(LOCAL, "requires local public exports")
    def test_both_views(self):
        for name in (full.DATASET, "data/anki-revlogs-10k"):
            source = ROOT / name
            manifest = dq.read_json(source / "download_manifest.json")
            revision = manifest["revision"]
            view = ROOT / "artifacts/training-data" / dq.RULE / revision
            dq.verify_view(view, f"{revision}+{dq.RULE}")
            dq.check_partition(source, dq.EXPORTS[revision][1])
            original = pq.ParquetFile(source / dq.FILE).read(use_threads=False)
            filtered = pq.ParquetFile(view / dq.FILE).read(use_threads=False)
            self.assertEqual(len(original) - len(filtered), 2_356_738)
            self.assertTrue(filtered.equals(original.slice(0, 478_000), check_metadata=True))
            self.assertFalse((source / dq.FILE).samefile(view / dq.FILE))
            for path in manifest["files"]:
                if path.endswith(".parquet") and path != dq.FILE:
                    self.assertTrue((source / path).samefile(view / path))

    @unittest.skipUnless(LOCAL, "requires local public split")
    def test_new_run_and_frozen_protocol(self):
        tiers = dq.read_json(accuracy_loop.TIERS)
        raw = dq.read_json(Path(tiers["split"]))
        new = dq.training_config(raw)
        self.assertEqual(new["training_reviews_per_epoch"], raw["training_reviews_per_epoch"] - 2_356_738)
        self.assertEqual(raw["review_counts"][str(dq.USER)], dq.STOP)
        self.assertIs(dq.training_config(new), new)
        with tempfile.TemporaryDirectory(dir=ROOT / "artifacts") as temp, redirect_stdout(StringIO()):
            run = Path(temp) / "run"
            folder = full.write_protocol(run, 1, new)
            protocol = dq.read_json(folder / "protocol.json")
            self.assertTrue(dq.check_protocol(protocol))
            self.assertEqual(sum(r["train_range"][1] for r in protocol["rows"]), 579_586_000)
            with self.assertRaises(ValueError):
                dq.check_protocol(dict(protocol, dataset_revision=full.REVISION, dataset_path=full.DATASET))
            with patch.dict(os.environ, GPU_R01_SHARED_DATA_PATH=full.DATASET), self.assertRaises(ValueError):
                dq.check_protocol(protocol)
            with self.assertRaises(ValueError):
                dq.check_protocol(dict(protocol, rows=full.rows_for([dq.USER], raw["review_counts"])))
            # A new cool-down may start from a historical checkpoint. Rebuild its input schedule.
            full.atomic_json(run / "run.json", raw)
            out = Path(temp) / "decay"
            with patch.object(expertium_decay, "source_case", return_value=(run, {"update_offset_end": 10})):
                expertium_decay.prepare(run, 1, out, 1, "one_minus_sin", "none", 7, {}, 0)
            self.assertTrue(dq.check_protocol(dq.read_json(out / "protocol.json")))
            self.assertEqual(dq.read_json(out / "decay.json")["training_reviews"], 579_586_000)
            with patch.object(accuracy_loop, "BASE", Path(temp)), patch.object(accuracy_loop, "ensure_runtime_caches"), \
                    patch.object(sys, "argv", ["accuracy_loop", "prepare", "check", "--tier", "gate"]):
                accuracy_loop.main()
                folder = accuracy_loop.exp_dir("check")
                experiment = dq.read_json(folder / "experiment.json")
                gate = dq.read_json(folder / "run/run.json")
            self.assertEqual(gate["training_reviews_per_epoch"], tiers["tiers"]["gate"]["train_reviews"] - 2_356_738)
            self.assertEqual(experiment["dataset_path"], tiers["dataset_path"])
            self.assertEqual(experiment["training_dataset_path"], new["dataset_path"])


if __name__ == "__main__":
    unittest.main()
