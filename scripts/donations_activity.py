"""Private four-hour campaign audit. Read the watcher's completed inventory, never raw uploads."""
import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from statistics import median
import sys
from zipfile import BadZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import donations_incremental as inc  # noqa: E402

LOG = ROOT / "artifacts/factory-page/codex/campaign-uploads.jsonl"
WINDOW = timedelta(hours=4)
DAY = timedelta(days=1)
# The React migration hid the campaign from clients until the static link was restored.
OUTAGE = (datetime.fromisoformat("2026-12-13T15:22:05+00:00"),
          datetime.fromisoformat("2026-12-16T16:32:30+00:00"))


def donor_events(index, pairs_path):
    """Same campaign-only donor groups as the session audit, counting returning donors too."""
    if index["version"] != inc.CACHE_VERSION:
        raise ValueError("inventory version")
    cols = []
    for key, file in index["files"].items():
        if file["source"] != "campaign":
            continue
        for k, row in enumerate(file["subs"]):
            if row["n"]:
                cols.append(dict(row, ckey=f"{key}:{k}", source="campaign", arrival=file["arrival"]))
    sizes = {c["ckey"]: c["n"] for c in cols}
    if not sizes:
        raise ValueError("no campaign inventory")
    # Keep only candidate donor links. Materializing millions of incidental shared
    # timestamps in Python every hour would compete with the training process.
    with np.load(pairs_path, allow_pickle=False) as data:
        keys = data["universe"].tolist()
        if not sizes.keys() <= set(keys):
            raise ValueError("pair cache is updating")
        if "cards_checked" not in data.files:
            raise ValueError("pair cache is updating")
        a, b, shared = (data[key] for key in ("ia", "ib", "sh"))
    counts = np.array([sizes.get(key, 0) for key in keys], dtype=np.int64)
    pairs = {}
    for start in range(0, len(a), 100_000):
        span = slice(start, start + 100_000)
        small = np.minimum(counts[a[span]], counts[b[span]])
        keep = (small > 0) & (shared[span] >= inc.inv.SAME_SHARE * small)
        for i in np.flatnonzero(keep) + start:
            pairs[keys[a[i]], keys[b[i]]] = int(shared[i])
    groups = inc.group_cols(cols, pairs)[0]
    return [(cols[i]["arrival"], group) for group, members in enumerate(groups) for i in members]


def measure(events, end):
    """Compare equal UTC hours. Each donor contributes at most once to each window."""
    def count(stop):
        first = int((stop - WINDOW).timestamp() * 1000)
        last = int(stop.timestamp() * 1000)
        return len({group for at, group in events if first <= at < last})

    def affected(stop):
        return stop > OUTAGE[0] and stop - WINDOW < OUTAGE[1]

    min_time = min(at for at, _ in events)
    reference = []
    for days in range(1, 15):
        stop = end - days * DAY
        if not affected(stop) and (stop - WINDOW).timestamp() * 1000 >= min_time:
            reference.append(count(stop))
            if len(reference) == 7:
                break
    expected = median(reference) if len(reference) >= 3 else None
    current = count(end)
    previous = None if affected(end - WINDOW) else count(end - WINDOW)
    sharp = expected is not None and expected >= 5 and 10 * current <= 3 * expected
    stopped = current == 0 and previous is not None and previous >= 5
    return dict(start=(end - WINDOW).isoformat(), end=end.isoformat(), uploaders=current,
                previous=previous, baseline=expected, sample_days=len(reference),
                status="warming" if affected(end) else "drop" if sharp or stopped else "normal")


def snapshot(home, now):
    state = json.loads((home / "refresh-state.json").read_text(encoding="utf-8"))
    end = datetime.fromisoformat(state["horizon"])
    if (state["result"] not in {"waiting", "written", "dataset milestones written", "regrouped"}
            or not timedelta(0) <= now - end <= timedelta(minutes=45)):
        raise ValueError("inventory horizon")
    cache = home / "inventory-cache"
    index = json.loads((cache / "index.json").read_text(encoding="utf-8"))
    return measure(donor_events(index, cache / "pairs.npz"), end)


def record(log, row, now):
    """An incident stays open until a rebound. Retry undelivered alerts on the next wake."""
    last = json.loads(log.read_text(encoding="utf-8").splitlines()[-1]) if log.exists() else {}
    incident = last.get("event_id")
    if row["status"] == "drop" and not incident:
        incident = now.strftime("drop-%Y%m%dT%H%M%SZ")
    elif row["status"] == "normal" and row["uploaders"] >= max(1, (row["baseline"] or 0) / 2):
        incident = None
    row = dict(row, checked=now.isoformat(), event_id=incident)
    ack = log.with_suffix(".ack")
    if row["status"] == "unavailable":
        action = "UNAVAILABLE"
    elif incident and row["status"] == "drop" and (not ack.exists() or ack.read_text().strip() != incident):
        action = "ALERT"
    else:
        action = "OK"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row) + "\n")
    return action, incident


def acknowledge(log, event_id):
    last = json.loads(log.read_text(encoding="utf-8").splitlines()[-1])
    if not event_id or last.get("event_id") != event_id:
        raise ValueError("No matching active campaign incident")
    log.with_suffix(".ack").write_text(event_id + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--record", action="store_true", help="Append an aggregate check in Factory Log")
    mode.add_argument("--ack", metavar="EVENT_ID", help="Mark a delivered drop notification")
    args = parser.parse_args()
    if args.ack:
        acknowledge(LOG, args.ack)
        return
    home = inc.HOME
    if sys.platform == "win32" and not (home / "refresh-state.json").is_file():
        home = Path.home() / "AppData/Local/anki-rwkv-donations"
    now = datetime.now(timezone.utc)
    try:
        row = snapshot(home, now)
    except (OSError, ValueError, KeyError, TypeError, IndexError, BadZipFile):
        # A stale or incomplete cache is never evidence of zero uploads.
        row = {"status": "unavailable"}
    if args.record:
        action, incident = record(LOG, row, now)
        if action == "ALERT":
            print(action, incident, json.dumps(row))
        else:
            print(action, row["status"], row.get("uploaders", "unknown"))
    else:
        print(json.dumps(row))


if __name__ == "__main__":
    main()
