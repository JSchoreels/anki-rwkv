"""Synthetic checks of the local hourly campaign audit. No uploads or network calls."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import donations_activity as audit

NOW = datetime(2026, 12, 17, 16, tzinfo=timezone.utc)


def events(end, n):
    return [(int(end.timestamp()*1000) - 1, i) for i in range(n)]


UUID = "aaaaaaaa-0000-4000-8000-000000000001"


class CampaignAudit(unittest.TestCase):
    def test_completed_campaign_groups(self):
        # A and B are copies (95% in common). C and D carry one donor ID. D and E share only 90%.
        files = {}
        for i, key in enumerate("abcdefg"):
            label = f"anki-{UUID}-{key}.revlog" if key in "cd" else key
            sub = dict(label=label, kind="revlog", sha=key, row={}, n=100 if key != "g" else 0)
            files[key] = dict(source="Fushi" if key == "f" else "campaign", arrival=i, subs=[sub])
        index = dict(version=audit.inc.CACHE_VERSION, files=files)
        with TemporaryDirectory() as temp:
            path = Path(temp)/"pairs.npz"
            np.savez(path, universe=[f"{k}:0" for k in files], ia=[0, 3], ib=[1, 4],
                     sh=[95, 90], cards_checked=True)
            rows = dict(audit.donor_events(index, path))
            self.assertEqual(set(rows), set(range(5)))
            self.assertEqual(rows[0], rows[1])
            self.assertEqual(rows[2], rows[3])
            self.assertEqual(len(set(rows.values())), 3)
            files["new"] = files["a"]
            with self.assertRaises(ValueError):
                audit.donor_events(index, path)

    def test_drop_boundary_returns_and_daily_baseline(self):
        history = sum((events(NOW - i*audit.DAY, 20) for i in range(1, 13)), [])
        row = audit.measure(history + events(NOW, 6)*2 + events(NOW-audit.WINDOW, 12), NOW)
        self.assertEqual((row["uploaders"], row["previous"], row["baseline"]), (6, 12, 20))
        self.assertEqual(row["status"], "drop")
        self.assertEqual(audit.measure(history + events(NOW, 7), NOW)["status"], "normal")
        self.assertEqual(audit.measure(history + events(NOW, 20), NOW)["status"], "normal")

    def test_quiet_hours_and_unexpected_stop(self):
        history = sum((events(NOW - i*audit.DAY, 4) for i in range(1, 13)), [])
        self.assertEqual(audit.measure(history, NOW)["status"], "normal")
        self.assertEqual(audit.measure(history + events(NOW-audit.WINDOW, 5), NOW)["status"], "drop")
        boundary = int(NOW.timestamp()*1000)
        self.assertEqual(audit.measure([(boundary, 1), (boundary-14_400_000, 2)], NOW)["uploaders"], 1)

    def test_exclude_known_outage_and_partial_recovery(self):
        end = audit.OUTAGE[1] + audit.WINDOW
        history = sum((events(end - i*audit.DAY, 10) for i in range(4, 12)), [])
        self.assertEqual(audit.measure(history, end - timedelta(seconds=1))["status"], "warming")
        row = audit.measure(history, end)
        self.assertEqual((row["status"], row["baseline"], row["sample_days"]), ("drop", 10, 7))

    def test_stale_data_is_never_zero(self):
        with TemporaryDirectory() as temp:
            home = Path(temp)
            state = {"horizon": (NOW-timedelta(hours=1)).isoformat(), "result": "waiting"}
            (home/"refresh-state.json").write_text(json.dumps(state))
            with self.assertRaisesRegex(ValueError, "horizon"):
                audit.snapshot(home, NOW)

    def test_one_notification_per_incident(self):
        with TemporaryDirectory() as temp:
            log = Path(temp)/"audit.jsonl"
            low = dict(status="drop", uploaders=2, baseline=20)
            first = audit.record(log, low, NOW)
            self.assertEqual(first[0], "ALERT")
            later = NOW + timedelta(hours=1)
            self.assertEqual(audit.record(log, low, later), first)
            with self.assertRaises(ValueError):
                audit.acknowledge(log, "wrong")
            audit.acknowledge(log, first[1])
            self.assertEqual(audit.record(log, {"status": "unavailable"}, later)[0], "UNAVAILABLE")
            self.assertEqual(audit.record(log, low, later)[0], "OK")
            audit.record(log, dict(status="normal", uploaders=8, baseline=20), later)
            self.assertEqual(audit.record(log, low, later)[0], "OK")
            audit.record(log, dict(status="normal", uploaders=10, baseline=20), later)
            again = audit.record(log, low, later + audit.WINDOW)
            self.assertEqual(again[0], "ALERT")
            self.assertNotEqual(first[1], again[1])


if __name__ == "__main__":
    unittest.main()
